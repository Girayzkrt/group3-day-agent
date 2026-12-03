import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from part_b.contracts import Person, PhotoSeed
from part_b.robot import Bridge, IMAGE, TEXT, utterance
from part_b.speech import Speech, WhisperScorer, level
from part_b.session import read_json, save_json


def make_seed(pid, _pixels):
    person = Person(pid + ":p1", "the person in the red coat")
    return PhotoSeed(pid, "sharing a meal", ["meal"], ["dining room"], [person],
                     "Who is the person in the red coat?", person.person_id)


def image_event(sid, pid, tenant="group3"):
    return {"metadata": {"scenario_id": sid, "tenant": tenant},
            "payload": {"type": "ImageSignalEvent", "signal": {"id": pid, "time": {"container_id": sid}}}}


class PartBTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.media = Mock()
        self.media.photo.side_effect = lambda sid, pid: None if pid == "camera" else b"fixture"
        self.analyze = Mock(side_effect=make_seed)
        self.bridge = self.new_bridge()
        self.replies = []

    def new_bridge(self):
        return Bridge(self.root, "group3", "part_b.example_agent:PhotoAgent",
                      "simulated", self.media, WhisperScorer(), self.analyze)

    def send(self, topic, event):
        self.bridge.handle(topic, event, self.replies.append)

    def test_three_personas_photos_correction_and_replay(self):
        for i, name in enumerate(("Alice", "Rita", "Sam")):
            sid = f"persona-{i}"
            for pid in ("one", "two", "two"):
                self.send(IMAGE, image_event(sid, pid))
            self.send(TEXT, utterance(sid, "group3", "Her name is Anna.", "s1", agent=False))
            self.bridge = self.new_bridge()  # simulates a clean process restart
            correction = utterance(sid, "group3", f"Actually, her name is {name}.", "s2", agent=False)
            self.send(TEXT, correction)
            self.send(TEXT, correction)
            self.send(TEXT, utterance(sid, "group3", "His name is Jonas.", "s3", agent=False))
            self.send(TEXT, utterance(sid, "group3", "Finish.", "s4", agent=False))
            self.send(TEXT, utterance(sid, "group3", "This is after the end.", "s5", agent=False))
            result = json.loads((self.root / sid / "session.json").read_text())
            self.assertEqual(result["day"]["event1"]["with_whom"], [name])
            self.assertEqual(result["day"]["event2"]["with_whom"], ["Jonas"])
            self.assertEqual(result["photo_events"], {"one": "event1", "two": "event2"})
            self.assertEqual(result["person_entities"], {"one:p1": name.casefold(), "two:p1": "jonas"})
            self.assertTrue(result["reply"]["finished"])
            self.assertEqual(len(result["inputs"]), 6)
            self.assertEqual(result["inputs"][0]["input"]["when"], [])
            self.assertEqual(result["inputs"][2]["input"]["person_id"], "one:p1")
            self.assertEqual(result["inputs"][2]["input"]["level"], "unknown")
        self.assertEqual(self.analyze.call_count, 6)
        self.assertEqual(len(self.replies), 15)
        self.assertEqual({e["metadata"]["tenant"] for e in self.replies}, {"group3"})

    def test_recover_after_reply_publish_failure(self):
        event = image_event("one-session", "photo")
        with self.assertRaises(OSError):
            self.bridge.handle(IMAGE, event, Mock(side_effect=OSError("broker disconnected")))
        self.bridge = self.new_bridge()
        self.send(IMAGE, event)
        self.send(IMAGE, event)
        self.assertEqual(len(self.replies), 1)
        self.assertEqual(self.analyze.call_count, 1)
        self.assertEqual(self.replies[0]["metadata"]["scenario_id"], "one-session")

    def test_camera_other_tenant_and_setup_turns_are_ignored(self):
        self.send(IMAGE, image_event("scenario", "camera"))
        self.send(IMAGE, image_event("scenario", "photo", "another-group"))
        self.send(TEXT, utterance("scenario", "group3", "yes", "consent", agent=False))
        self.assertFalse(self.replies)
        self.assertFalse(self.analyze.called)
        self.assertFalse(list(self.root.glob("*/session.json")))

    def test_checkpoint_survives_a_brief_windows_sharing_violation(self):
        target = self.root / "sample.json"
        import os
        replace = os.replace
        tries = []
        def sometimes_locked(source, dest):
            tries.append(dest)
            if len(tries) == 1:
                raise PermissionError("temporarily busy")
            return replace(source, dest)
        with patch("part_b.session.os.replace", side_effect=sometimes_locked):
            save_json(target, {"turn": 1})
        self.assertEqual(read_json(target), {"turn": 1})
        self.assertEqual(len(list(self.root.iterdir())), 1)

    def test_scores_and_missing_audio(self):
        edges = (0.50, 0.75, 0.90)
        scores = [None, .49, .50, .74, .75, .89, .90, 1]
        self.assertEqual([level(n, edges) for n in scores],
                         ["unknown", "low", "medium", "medium", "high", "high", "very_high", "very_high"])
        payload = {"type": "AsrTextSignalEvent", "signal": {"text": "platform text"},
                   "confidence": 1.0, "audio_segment": []}
        scorer = WhisperScorer()
        failure = scorer.from_event(payload, Mock(side_effect=OSError()))
        self.assertEqual(failure, Speech("platform text", "platform text", None, "unknown", "platform_fallback"))
        scorer.model = Mock()
        word = Mock(word="Alice", probability=0.8)
        scorer.model.transcribe.return_value = ([Mock(text="Alice", words=[word])], None)
        scored = scorer.from_event(payload, Mock(return_value=b"reader"))
        self.assertEqual(scored, Speech("platform text", "Alice", .8, "high", "local_whisper"))


if __name__ == "__main__":
    unittest.main()
