"""Confirming what the agent heard (A4).

After an answer, the agent can repeat the TIME and PLACE it noted, so a misheard value can be corrected without an
extra question. How it confirms depends on the ASR confidence of the answer (B5):

- low:             explicit, its own question ("Did I get that right: breakfast at 8 o'clock in the kitchen?")
- medium:          implicit, in front of the next question ("Breakfast at 8 o'clock in the kitchen. What did you eat?")
- high, very_high: no echo, to keep the robot short

Text input without a confidence (the simulated user) counts as DEFAULT_CONFIDENCE. A correction ("No, it was 9")
overwrites the echoed time or place: the one exception to A1's rule that a filled value is never overwritten.
"""

import re
from typing import Optional

from cltl.day_agent.timeline import Event, get_words

CONFIRMATION_BY_CONFIDENCE = {"low": "explicit", "medium": "implicit", "high": "none", "very_high": "none"}
DEFAULT_CONFIDENCE = "high"
# The roles that are echoed and may be corrected (Giray: time and place only)
ECHO_ROLES = ("when", "where")
# Echo at most this many events of one answer, so the robot does not read out a list
MAX_ECHO_EVENTS = 2
# An answer that starts with one of these words, or says "it was", corrects the echo
CORRECTION_CUES = {"no", "nope", "not", "actually", "wrong", "wait", "sorry", "instead", "correction"}
CORRECTION_PATTERN = re.compile(r"\b(it was|it wasn't|it was not|i meant|i said)\b", re.IGNORECASE)


def confirmation_style(confidence: Optional[str]) -> str:
    return CONFIRMATION_BY_CONFIDENCE.get(confidence or DEFAULT_CONFIDENCE, "none")


def say_time(event: Event) -> Optional[str]:
    """The time as the robot says it: the spoken form from make_when ('half past seven', "8 o'clock"), or the part
    of the day ('in the afternoon')."""
    if not event.when:
        return None
    if event.time_exact:
        return "at " + (event.when[1] if len(event.when) > 1 else event.when[0])
    return f"in the {event.when[0]}"


def describe(event: Event, roles) -> str:
    parts = [event.event_label or "that"]
    if "when" in roles and say_time(event):
        parts.append(say_time(event))
    if "where" in roles and event.where:
        parts.append(f"in {event.where[0]}" if not event.where[0].lower().startswith(("in ", "at ", "on ")) else event.where[0])
    return " ".join(parts)


def echo_text(items: list, style: str) -> str:
    """items: (event, roles) pairs. '' when there is nothing to echo or the style is 'none'."""
    items = [(event, roles) for event, roles in items if roles][:MAX_ECHO_EVENTS]
    if style == "none" or not items:
        return ""
    described = [describe(event, roles) for event, roles in items]
    text = described[0] if len(described) == 1 else ", ".join(described[:-1]) + " and " + described[-1]
    if style == "explicit":
        return f"Did I get that right: {text}?"
    return text[0].upper() + text[1:] + "."


def is_correction(utterance: str) -> bool:
    words = re.findall(r"[a-z']+", utterance.lower())
    return bool(words and words[0] in CORRECTION_CUES) or bool(CORRECTION_PATTERN.search(utterance))


def match_echoed(candidate: Event, echoed: list) -> Optional[str]:
    """The id of the echoed event a correction is about: the one whose label shares the most words with the
    candidate's, or the only echoed event if there is one. echoed: (event_id, event) pairs."""
    if len(echoed) == 1:
        return echoed[0][0]
    words = get_words(candidate.event_label)
    best = max(echoed, key=lambda item: len(words & get_words(item[1].event_label)), default=None)
    if best and words & get_words(best[1].event_label):
        return best[0]
    return None
