"""Package the actual Leolani recorder output alongside the course day and turn files."""
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZipFile

import requests

from .session import read_json, safe_id, save_json


def _recover_indices(folder, sid, data, captures):
    """Rebuild missing index entries using actual wire signals and recorded files."""
    meta = json.loads((folder / f"{sid}.json").read_text(encoding="utf-8"))
    recovered = []
    for modality in ("text", "audio", "image"):
        path = (folder / meta["signals"][modality]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Invalid signal path in scenario metadata")
        signals = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        by_id = {s["id"]: s for s in signals}
        originals = [json.loads(p.read_bytes()) for p in (captures / modality).glob("*.json")]
        if modality == "text":
            originals.extend(row["outgoing"]["payload"]["signal"] for row in data["inputs"]
                             if "outgoing" in row)
        changed = False
        for signal in originals:
            existing = by_id.get(signal["id"])
            if existing and (modality == "text" or existing.get("files")):
                continue
            if signal["time"]["container_id"] != sid:
                raise ValueError("Cross-scenario signal")
            if modality != "text":
                ext = "wav" if modality == "audio" else "png"
                signal["files"] = [f"{modality}/{safe_id(signal['id'])}.{ext}"]
            if existing is None:
                signals.append(signal)
            else:
                signals[signals.index(existing)] = signal
            by_id[signal["id"]] = signal
            recovered.append({"modality": modality, "signal_id": signal["id"]})
            changed = True
        if changed:
            signals.sort(key=lambda s: s["time"]["start"])
            save_json(path, signals)
    return recovered


def _check_emissor(root, sid, data):
    from emissor.persistence.persistence import ScenarioStorage
    from emissor.representation.scenario import Modality

    folder = root / sid
    storage = ScenarioStorage(str(root))
    scenario = storage.load_scenario(sid)
    if scenario.id != sid:
        raise ValueError("EMISSOR scenario ID does not match the run")
    ids = {}
    for modality in (Modality.IMAGE, Modality.TEXT, Modality.AUDIO):
        signals = storage.load_modality(sid, modality) or []
        ids[modality] = {s.id for s in signals}
        for signal in signals:
            if modality != Modality.TEXT and signal.time.end and not signal.files:
                raise ValueError(f"No recorded media for {signal.id}")
            for ref in signal.files:
                path = (folder / ref).resolve()
                if not path.is_relative_to(folder.resolve()) or not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Missing recorded {modality.name} media for {signal.id}")
    for row in data["inputs"]:
        kind = Modality.IMAGE if row["kind"] == "photo" else Modality.TEXT
        if row["signal_id"] not in ids[kind]:
            raise ValueError(f"Recorder has not saved {kind.name} signal {row['signal_id']}")
        if "outgoing" in row and row["outgoing"]["payload"]["signal"]["id"] not in ids[Modality.TEXT]:
            raise ValueError("Missing robot utterance")
        for segment in row.get("audio_segments", []):
            if segment["container_id"] not in ids[Modality.AUDIO]:
                raise ValueError("Missing audio signal referenced by the user's ASR turn")
    if any(row["input"].get("source") in {"local_whisper", "platform_fallback"}
           for row in data["inputs"]) and not ids[Modality.AUDIO]:
        raise ValueError("Missing EMISSOR audio; wait for recorder flush and export again")
    return {m.name.lower(): len(v) for m, v in ids.items()}


def _download(url, sid, root):
    archive = root / "download.zip"
    with requests.get(url.rstrip("/") + f"/scenarios/{sid}/download", stream=True, timeout=90) as r:
        r.raise_for_status()
        with archive.open("wb") as target:
            for block in r.iter_content(1024 * 1024):
                target.write(block)
    with ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            parts = PurePosixPath(member.filename.replace("\\", "/")).parts
            if not parts or parts[0] != sid or any(part in {"..", "."} or ":" in part for part in parts):
                raise ValueError("Unexpected path in EMISSOR archive")
            if not member.is_dir():
                dest = root.joinpath(*parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(member) as source, dest.open("wb") as target:
                    shutil.copyfileobj(source, target)


def export_run(runs, sid, recorder=None, url=None):
    sid = safe_id(sid)
    directory = Path(runs) / sid
    data = read_json(directory / "session.json")
    if any(not row["published"] for row in data["inputs"]):
        raise ValueError("A robot reply is still pending")
    for row in data["inputs"]:
        if row["kind"] == "photo" and data["photo_events"].get(row["signal_id"]) not in data["day"]:
            raise ValueError("The agent snapshot does not link every photo to a day event")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        if recorder:
            shutil.copytree(Path(recorder) / sid, stage / sid)
        else:
            _download(url or os.environ["CLTL_EMISSOR_URL"], sid, stage)
        recovered = _recover_indices(stage / sid, sid, data, directory / "captures")
        counts = _check_emissor(stage, sid, data)
        # Mark the bundle as complete only after every artifact has been replaced.
        (directory / "manifest.json").unlink(missing_ok=True)
        dest = directory / "emissor" / sid
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            os.replace(dest, stage / "old-export")
        try:
            os.replace(stage / sid, dest)
        except OSError:
            if (stage / "old-export").exists():
                os.replace(stage / "old-export", dest)
            raise
    save_json(directory / "day.json", data["day"])
    save_json(directory / "turns.json", [{"signal_id": r["signal_id"], "turn": r["input"], "reply": r["reply"]}
                                          for r in data["inputs"] if r["kind"] == "turn"])
    photos = []
    entities = data.get("person_entities", {})
    for row in data["inputs"]:
        if row["kind"] == "photo":
            seed = row["input"]
            links = {p["person_id"]: entities[p["person_id"]] for p in seed["people"]
                     if p["person_id"] in entities}
            photos.append({"seed": seed, "event": data["photo_events"][seed["photo_id"]],
                           "person_entities": links})
    save_json(directory / "photos.json", photos)
    manifest = {"scenario_id": sid, "mode": data["mode"], "agent": data["agent"],
                "emissor": f"emissor/{sid}", "signals": counts,
                "inputs": len(data["inputs"]), "dialogue_finished": data["reply"]["finished"],
                "signals_restored_from_bus": recovered}
    save_json(directory / "manifest.json", manifest)
    return manifest
