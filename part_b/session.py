"""Ordered per-session inputs; one atomic checkpoint before publishing each reply."""
from dataclasses import asdict
import importlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

from .contracts import Person, PhotoSeed, Reply, Turn


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("Invalid scenario or signal identifier")
    return value


def _with_file_retry(operation):
    # Windows readers, antivirus and atomic rename can briefly deny each other access.
    for delay in (0.02, 0.05, 0.1, 0.2, 0.4):
        try:
            return operation()
        except PermissionError:
            time.sleep(delay)
    return operation()


def read_json(path):
    return json.loads(_with_file_retry(Path(path).read_bytes))


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        try:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        except BaseException:
            f.close()
            Path(f.name).unlink(missing_ok=True)
            raise
    try:
        _with_file_retry(lambda: os.replace(f.name, path))
    finally:
        Path(f.name).unlink(missing_ok=True)


def load_agent(spec):
    module, name = spec.split(":", 1)
    return getattr(importlib.import_module(module), name)


def unpack_seed(data):
    return PhotoSeed(**{**data, "people": [Person(**p) for p in data["people"]]})


def recorded_tenant(data):
    if "tenant" in data:
        return data["tenant"]
    # Older checkpoints only stored the tenant on prepared outgoing events.
    return next((row["outgoing"]["metadata"]["tenant"] for row in data["inputs"]
                 if "outgoing" in row), None)


class Session:
    """One writer for one scenario. Journal entries can rebuild a fresh agent instance."""
    def __init__(self, root, sid, factory, mode, agent_spec, tenant=None):
        self.sid = safe_id(sid)
        self.directory = Path(root) / sid
        self.checkpoint = self.directory / "session.json"
        self.agent = factory()
        self.stateful = callable(getattr(self.agent, "dump_state", None))
        if self.stateful != callable(getattr(self.agent, "restore_state", None)):
            raise TypeError("An agent must define both dump_state and restore_state when using snapshots")
        self.data = {"scenario_id": sid, "mode": mode, "agent": agent_spec, "inputs": [],
                     "reply": asdict(Reply()), "day": {"coreference_chains": []}, "photo_events": {}}
        if self.checkpoint.exists():
            self.data = read_json(self.checkpoint)
            if (self.data["mode"], self.data["agent"]) != (mode, agent_spec):
                raise ValueError("Scenario already belongs to a different run mode or agent")
            if tenant and recorded_tenant(self.data) not in (None, tenant):
                raise ValueError("Scenario already belongs to a different tenant")
            if self.stateful:
                self.agent.restore_state(sid, self.data["agent_state"])
            else:
                for row in self.data["inputs"]:
                    self._apply(row["kind"], row["input"])
        if tenant:
            self.data["tenant"] = tenant
        self.seen = {row["signal_id"]: row for row in self.data["inputs"]}
        self.turn_count = sum(row["kind"] == "turn" for row in self.data["inputs"])

    def _apply(self, kind, value):
        if kind == "photo":
            return self.agent.on_photo(self.sid, unpack_seed(value))
        return self.agent.on_turn(self.sid, Turn(**value))

    def record(self, signal_id, kind, value, *, audio_segments=None):
        if signal_id in self.seen:
            return self.seen[signal_id]
        if self.data["reply"]["finished"]:
            return None
        previous = self.data["reply"]
        reply = self._apply(kind, value)
        # Later uploads are delivered to A immediately, but never interrupt a pending question.
        if kind == "photo" and self.data["inputs"] and previous["text"]:
            reply = Reply()
        snap = self.agent.finalize(self.sid)
        row = {"signal_id": signal_id, "kind": kind, "input": value,
               "reply": asdict(reply), "published": False}
        if audio_segments:
            row["audio_segments"] = audio_segments
        self.data["inputs"].append(row)
        if reply.text or reply.finished:
            self.data["reply"] = asdict(reply)
        self.data.update(day=snap.day, photo_events=snap.photo_events, person_entities=snap.person_entities)
        if self.stateful:
            self.data["agent_state"] = self.agent.dump_state(self.sid)
        (self.directory / "manifest.json").unlink(missing_ok=True)
        save_json(self.checkpoint, self.data)
        self.seen[signal_id] = row
        if kind == "turn":
            self.turn_count += 1
        return row

    def turn(self, signal_id, speech, audio_segments=None):
        focus = self.data["reply"]
        turn = Turn(self.turn_count + 1, focus["photo_id"], focus["person_id"],
                    **asdict(speech), question=focus["text"])
        return self.record(signal_id, "turn", asdict(turn), audio_segments=audio_segments)
