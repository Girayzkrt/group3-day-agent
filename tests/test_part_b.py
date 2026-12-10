from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from kombu import Exchange

from part_b import vision
from part_b.contracts import Person, PhotoSeed
from part_b.robot import Bridge, IMAGE, TEXT, input_queue, utterance
from part_b.speech import Speech, WhisperScorer, is_silence, level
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

    def test_queue_is_broker_named_and_bound_to_the_tenant(self):
        exchange = Exchange("cltl.combot", type="topic")
        for tenant in ("group3", "another-group"):
            queue = input_queue(exchange, tenant)
            self.assertEqual(queue.name, "")
            self.assertTrue(queue.exclusive)
            self.assertTrue(queue.auto_delete)
            self.assertFalse(queue.durable)
            self.assertEqual({(b.exchange, b.routing_key) for b in queue.bindings},
                             {(exchange, f"cltl.topic.{topic}.{tenant}")
                              for topic in ("text_in", "image", "text_out", "microphone")})

    def test_photo_without_qwen_opens_once_and_accepts_answer(self):
        self.bridge = Bridge(self.root, "group3", "part_b.example_agent:PhotoAgent",
                             "rehearsal", self.media, WhisperScorer())
        event = image_event("scenario", "photo")
        with patch.dict(os.environ, {}, clear=True), patch.object(vision, "urlopen") as request:
            with self.assertLogs("part_b.vision", "WARNING") as logs:
                self.send(IMAGE, event)
                self.send(IMAGE, event)
            request.assert_not_called()
        self.assertIn("Qwen is not configured", logs.output[0])
        self.assertEqual([r["payload"]["signal"]["text"] for r in self.replies],
                         ["What was happening in this photo?"])
        self.send(TEXT, utterance("scenario", "group3", "Lunch at 12:30.", "answer", agent=False))
        data = read_json(self.root / "scenario" / "session.json")
        seed, turn = [row["input"] for row in data["inputs"]]
        self.assertEqual(seed["photo_id"], "photo")
        for field in ("what", "where", "people", "when"):
            self.assertEqual(seed[field], [])
        self.assertIsNone(seed["target_person_id"])
        self.assertEqual(turn["photo_id"], "photo")
        self.assertEqual(data["day"]["event1"]["when"], ["12:30"])
        self.assertEqual(len(self.replies), 2)

    def test_configured_qwen_returns_observations_and_propagates_service_errors(self):
        endpoint = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        settings = {"DASHSCOPE_API_KEY": "test-key", "QWEN_BASE_URL": endpoint}
        observation = {"event_label": "sharing lunch", "what": ["sandwich"], "where": ["park"],
                       "people": [], "target_person": None, "question": "What did you eat?"}
        choice = {"finish_reason": "stop", "message": {"content": json.dumps(observation)}}
        response = BytesIO(json.dumps({"choices": [choice]}).encode())
        with patch.dict(os.environ, settings, clear=True), patch.object(vision, "urlopen") as request:
            request.return_value = response
            seed = vision.analyze("pic", b"fixture")
            self.assertEqual(seed, PhotoSeed("pic", "sharing lunch", ["sandwich"], ["park"],
                                             [], "What did you eat?", None))
            self.assertEqual(request.call_args.args[0].full_url, endpoint + "/chat/completions")
            request.side_effect = TimeoutError("service timeout")
            with self.assertRaises(TimeoutError):
                vision.analyze("pic", b"fixture")

    def test_incomplete_or_invalid_qwen_settings_raise(self):
        for settings in ({"DASHSCOPE_API_KEY": "test-key"},
                         {"QWEN_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1"},
                         {"PARTB_CONFIG_DIR": str(self.root)},
                         {"DASHSCOPE_API_KEY": "test-key", "QWEN_BASE_URL": "http://localhost"}):
            with self.subTest(settings=list(settings)), patch.dict(os.environ, settings, clear=True):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    vision.analyze("pic", b"fixture")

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

    def test_restart_sends_pending_opening_without_redelivery(self):
        event = image_event("one-session", "photo")
        with self.assertRaises(OSError):
            self.bridge.handle(IMAGE, event, Mock(side_effect=OSError("publish failed")))
        checkpoint = self.root / "one-session" / "session.json"
        original = read_json(checkpoint)["inputs"][0]["outgoing"]
        other_bridge = self.new_bridge()
        other_bridge.tenant = "another-group"
        other_bridge.recover_pending(self.replies.append)
        self.assertEqual(self.replies, [])
        self.bridge = self.new_bridge()
        self.bridge.recover_pending(self.replies.append)
        self.bridge.recover_pending(self.replies.append)
        self.send(TEXT, utterance("one-session", "group3", "Lunch at 12:30.", "answer", agent=False))
        self.assertEqual(self.replies[0], original)
        self.assertEqual(len(self.replies), 2)
        self.assertTrue(all(r["published"] for r in read_json(checkpoint)["inputs"]))
        self.assertEqual(self.analyze.call_count, 1)

    def test_pending_photo_before_outgoing_is_prepared(self):
        checkpoint = self.root / "one-session" / "session.json"
        with self.assertRaises(OSError):
            self.bridge.handle(IMAGE, image_event("one-session", "photo"), Mock(side_effect=OSError()))
        data = read_json(checkpoint)
        original_id = data["inputs"][0].pop("outgoing")["payload"]["signal"]["id"]
        for legacy in (False, True):
            if legacy:
                del data["tenant"]
            save_json(checkpoint, data)
            self.replies.clear()
            self.bridge = self.new_bridge()
            self.bridge.recover_pending(self.replies.append)
            self.assertEqual(len(self.replies), 0 if legacy else 1)
            self.send(TEXT, utterance("one-session", "group3", "Lunch.", "answer", agent=False))
            self.assertEqual(self.replies[0]["payload"]["signal"]["id"], original_id)
            self.assertEqual(len(self.replies), 2)
            self.assertTrue(all(r["published"] for r in read_json(checkpoint)["inputs"]))

    def test_camera_other_tenant_and_setup_turns_are_ignored(self):
        self.send(IMAGE, image_event("scenario", "camera"))
        self.send(IMAGE, image_event("scenario", "photo", "another-group"))
        self.send(TEXT, utterance("scenario", "group3", "yes", "consent", agent=False))
        self.assertFalse(self.replies)
        self.assertFalse(self.analyze.called)
        self.assertFalse(list(self.root.glob("*/session.json")))

    def test_checkpoint_survives_a_brief_windows_sharing_violation(self):
        target = self.root / "sample.json"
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

    def test_spoken_silence_is_not_an_answer(self):
        for text in (".", "Thank you.", "You", "... ... ...", "Thanks for watching!"):
            self.assertTrue(is_silence(Speech(text, text, .6, "medium", "local_whisper")), text)
            self.assertTrue(is_silence(Speech(text, text, None, "unknown", "platform_fallback")), text)
        self.assertFalse(is_silence(Speech("Thank you.", "Thank you.", None, "unknown", "keyboard")))
        self.assertFalse(is_silence(Speech("No.", "No.", .6, "medium", "local_whisper")))
        self.assertFalse(is_silence(Speech("Thank you, I had toast.", "Thank you, I had toast.", .9, "high",
                                           "local_whisper")))


if __name__ == "__main__":
    unittest.main()
