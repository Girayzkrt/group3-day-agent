"""Exercise an already-running local rehearsal bridge with two selected photos and a WAV."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import time

from PIL import Image
import requests

from part_b.vision import jpeg
from part_b.session import read_json
from .send_audio import send


def wait_for(check, seconds=100):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.25)
    raise RuntimeError("Timed out waiting for the local bridge checkpoint")


def run(photos, wav, runs, corrected_name, second_name):
    ui = os.environ.get("CLTL_CHATUI_URL", "http://localhost:8003/chatui").rstrip("/")
    if not ui.startswith(("http://localhost:", "http://127.0.0.1:")):
        raise ValueError("This fixture operates on a local rehearsal chat")
    client = requests.Session()
    current = client.get(ui + "/chat/current", timeout=5).json()
    sid = current["scenario_id"]
    checkpoint = runs / sid / "session.json"
    if checkpoint.exists():
        raise ValueError("Start a fresh local rehearsal scenario")
    chat = f"{ui}/chat/{current['id']}"
    def rows():
        if not checkpoint.is_file():
            return []
        return read_json(checkpoint)["inputs"]

    photo_ids = []
    for path in photos:
        with Image.open(path) as image:
            picture = jpeg(image)
        with Image.open(BytesIO(picture)) as image:
            width, height = image.size
        response = client.post(chat + "/image", data=picture, params={"width": width, "height": height},
                               headers={"Content-Type": "image/jpeg"}, timeout=15)
        response.raise_for_status()
        pid = response.json()["id"]
        response = client.post(f"{chat}/image/{pid}/annotations", json={"regions": []}, timeout=15)
        response.raise_for_status()
        photo_ids.append(pid)
    wait_for(lambda: len(rows()) >= 2 and rows()[1]["published"])
    assert [r["signal_id"] for r in rows()[:2]] == photo_ids
    assert rows()[0]["reply"]["text"] and not rows()[1]["reply"]["text"]
    send(wav, sid)
    wait_for(lambda: any(r["input"].get("source") == "local_whisper" and r["published"] for r in rows()))
    for text in (f"Actually, her name is {corrected_name}.", f"His name is {second_name}.", "That's all."):
        response = client.post(chat, data=text.encode(), headers={"Content-Type": "text/plain"}, timeout=5)
        response.raise_for_status()
        wait_for(lambda: any(r["input"].get("original_text") == text and r["published"] for r in rows()))
    print(sid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, nargs=2)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--corrected-name", default="Alice")
    parser.add_argument("--second-name", default="Jonas")
    args = parser.parse_args()
    run(args.photo, args.wav, args.runs, args.corrected_name, args.second_name)
