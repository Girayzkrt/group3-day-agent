"""Score the same local transcript that Part A receives."""
from dataclasses import dataclass
import logging
import math
import os

from .contracts import Level

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Speech:
    original_text: str
    text: str
    score: float | None
    level: Level
    source: str


def thresholds():
    values = tuple(float(n) for n in os.getenv("PARTB_THRESHOLDS", "0.50,0.75,0.90").split(","))
    if len(values) != 3 or not 0 < values[0] < values[1] < values[2] <= 1:
        raise ValueError("PARTB_THRESHOLDS needs three ascending values between 0 and 1")
    return values


def level(score, limits):
    if score is None:
        return "unknown"
    low, medium, high = limits
    if score < low:
        return "low"
    if score < medium:
        return "medium"
    return "high" if score < high else "very_high"


class WhisperScorer:
    def __init__(self):
        self.model = None
        self.limits = thresholds()

    def transcribe(self, audio, original_text):
        from faster_whisper import WhisperModel

        if self.model is None:
            self.model = WhisperModel(os.getenv("PARTB_WHISPER_MODEL", "base.en"),
                                      device="cpu", compute_type="int8")
        segments, _ = self.model.transcribe(audio, language="en", word_timestamps=True,
                                            condition_on_previous_text=False)
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
        probs = [word.probability for s in segments for word in (s.words or [])
                 if word.word.strip() and math.isfinite(word.probability)]
        score = sum(probs) / len(probs) if probs and text else None
        return Speech(original_text, text or original_text, score, level(score, self.limits),
                      "local_whisper" if text else "platform_fallback")

    def from_event(self, payload, load_audio):
        original = payload["signal"]["text"]
        if payload["type"] != "AsrTextSignalEvent":
            return Speech(original, original, None, "unknown", "keyboard")
        try:
            return self.transcribe(load_audio(payload["audio_segment"]), original)
        except Exception as error:
            LOG.warning("Using platform transcript; local audio scoring failed (%s)", type(error).__name__)
            return Speech(original, original, None, "unknown", "platform_fallback")
