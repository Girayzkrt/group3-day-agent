"""Regression for a recorder that wrote the PNG but failed to flush image.json."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from cltl.combot.event.emissor import ImageSignalEvent
from emissor.persistence.persistence import ScenarioStorage
from emissor.representation.scenario import ImageSignal, ScenarioContext
from PIL import Image

from part_b.export import export_run
from part_b.robot import Bridge, Event, IMAGE, marshal
from part_b.speech import WhisperScorer
from tests.test_part_b import make_seed


class ExportTests(unittest.TestCase):
    def test_recover_only_recorded_media_and_preserve_original(self):
        runs_dir = tempfile.TemporaryDirectory()
        self.addCleanup(runs_dir.cleanup)
        runs = Path(runs_dir.name)
        bridge = Bridge(runs, "group3", "part_b.example_agent:PhotoAgent", "simulated",
                        Mock(), WhisperScorer(), make_seed)
        sid, pid = "sample-session", "photo-1"
        signal = ImageSignal.for_scenario(sid, 1, 2, "cltl-storage:image/photo-1",
                                          (0, 0, 4, 4), signal_id=pid)
        event = Event.with_tenant(Event.for_scenario_payload(sid, ImageSignalEvent.create(signal)), "group3")
        body = json.loads(marshal(event, cls=Event))
        bridge.handle(IMAGE, body, Mock())
        with tempfile.TemporaryDirectory() as tmp:
            recorder = Path(tmp)
            ScenarioStorage(tmp).create_scenario(sid, 1, 10, ScenarioContext("robot"))
            self.assertRaisesRegex(ValueError, "Missing recorded IMAGE", export_run,
                                   runs, sid, recorder)
            folder = recorder / sid / "image"
            folder.mkdir(exist_ok=True)
            Image.new("RGB", (4, 4)).save(folder / "photo-1.png")
            manifest = export_run(runs, sid, recorder)
            self.assertEqual(manifest["signals"], {"image": 1, "text": 1, "audio": 0})
            self.assertFalse((recorder / sid / "image.json").exists())
            bundle = runs / sid
            self.assertTrue((bundle / "emissor" / sid / "image" / "photo-1.png").is_file())
            self.assertEqual(json.loads((bundle / "photos.json").read_text())[0]["event"], "event1")
            self.assertEqual(export_run(runs, sid, recorder), manifest)
