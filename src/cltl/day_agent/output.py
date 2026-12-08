"""The collected day in the course format (C1): what the course scorer and the example days expect.

    to_course_day(day, narrator, home)  ->  {"event1": {...}, ..., "coreference_chains": [...]}

- Every event has the 9 course fields (event_type, event_label, who, what, where, when, how_long, with_what,
  with_whom) plus description and human_turn, in the order of the example days. Extra keys the robot adds (source,
  photo) are kept after them, so nothing is lost.
- List fields are lists of non-empty strings without duplicates.
- how_long is an integer number of minutes or None ("1.5 hours" -> 90, "45 min" -> 45, 30.0 -> 30).
- when is ordered from the most specific to the most general value: '09:15', 'quarter past nine', "9 o'clock",
  'in the morning', 'morning'. Values we do not recognise keep their place among the clock-time phrases.
- where is ordered from the most specific to the most general: the user's home town and country and the continents
  move to the end, in that order ('kitchen', 'her flat', 'Amsterdam', 'Netherlands', 'Europe').
- Events are numbered event1, event2, ... in time order; events without a clock time are placed by their part of the
  day, and events without any time go last.
- coreference_chains come from coref.build_chains (C2).
- A day from the robot (B's export) uses null for an unknown how_long; that stays null.

validate_day(day) lists what does not follow the format, so a test or the eval loop can check any day file (ours,
the baselines', a hand-written GOLD day).

Run it on a saved day, e.g. the day.json of a robot run, to add the chains and fix the order:

    python -m cltl.day_agent.output runs/<session>/day.json --home "Amsterdam, Netherlands" -o day_course.json
"""

import argparse
import json
import os
import re
from typing import Optional

from cltl.day_agent.coref import build_chains

# ---------------------------------------------------------------------------------------------------------------------
# The format
# ---------------------------------------------------------------------------------------------------------------------

COURSE_FIELDS = ["event_type", "event_label", "who", "what", "description", "human_turn", "where", "when",
                 "how_long", "with_what", "with_whom"]
ROLE_FIELDS = ["event_type", "event_label", "who", "what", "where", "when", "how_long", "with_what", "with_whom"]
LIST_FIELDS = ["who", "what", "where", "when", "with_what", "with_whom"]
PARTS_OF_DAY = ["night", "morning", "midday", "afternoon", "evening"]
# From the course scorer (day_evaluation.py), do not change
PART_OF_DAY_HOURS = {"night": (0, 5), "morning": (5, 12), "midday": (12, 13), "afternoon": (12, 18),
                     "evening": (18, 24)}
PART_PHRASES = {"in the middle of the night", "early in the morning", "in the morning", "late in the morning",
                "around noon", "at noon", "early in the afternoon", "in the afternoon", "late in the afternoon",
                "early in the evening", "in the evening", "late in the evening", "at night", "late at night"}
PHOTO_PLACEHOLDER = "<PHOTO>"  # as in the course's day_statistics.py
CONTINENTS = ["Europe", "Asia", "Africa", "North America", "South America", "Oceania", "Australia", "Antarctica"]
# Specificity of a when value: lower comes first
WHEN_CLOCK, WHEN_SPOKEN, WHEN_OTHER, WHEN_HOUR, WHEN_PHRASE, WHEN_PART = range(6)
# A number of hours or minutes in a how_long text
DURATION = re.compile(r"(\d+(?:[.,]\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes)?\b", re.IGNORECASE)
CLOCK = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


# ---------------------------------------------------------------------------------------------------------------------
# Single fields
# ---------------------------------------------------------------------------------------------------------------------

def clean_list(values) -> list:
    """A list of non-empty, stripped strings in their first order, without duplicates (case ignored)."""
    if values is None:
        return []
    if not isinstance(values, list):
        values = [values]
    seen, result = set(), []
    for value in values:
        text = re.sub(r"\s+", " ", str(value)).strip()
        if text and text.lower() not in seen and text.lower() not in {"none", "null", "n/a", "unknown"}:
            seen.add(text.lower())
            result.append(text)
    return result


def to_minutes(value) -> Optional[int]:
    """how_long as whole minutes: 45 -> 45, 30.0 -> 30, "1.5 hours" -> 90, "1 hour 15 min" -> 75, "" -> None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(round(value)) if value > 0 else None
    total, found = 0.0, False
    for number, unit in DURATION.findall(str(value)):
        amount = float(number.replace(",", "."))
        total += amount * 60 if unit and unit.lower().startswith("h") else amount
        found = True
    return int(round(total)) if found and total > 0 else None


def when_rank(value: str) -> int:
    text = value.strip().lower()
    if CLOCK.match(text):
        return WHEN_CLOCK
    if text in PARTS_OF_DAY:
        return WHEN_PART
    if text in PART_PHRASES or re.match(r"^(early|late)?\s*(in|at|around)\s+(the\s+)?(morning|afternoon|evening|night|"
                                        r"noon|midday)", text):
        return WHEN_PHRASE
    if re.search(r"o'clock$", text):
        return WHEN_HOUR
    if re.search(r"\b(past|to)\b", text):
        return WHEN_SPOKEN
    return WHEN_OTHER


def order_when(values: list) -> list:
    """Most specific first (stable: values of the same kind keep their order). A clock time with one hour digit gets
    its leading zero, as in the example days ('7:30' -> '07:30')."""
    values = [f"{int(m.group(1)):02d}:{m.group(2)}" if (m := CLOCK.match(v.strip())) else v for v in values]
    return sorted(clean_list(values), key=when_rank)


def home_parts(home: str) -> list:
    """'Amsterdam, the Netherlands' -> ['Amsterdam', 'Netherlands']."""
    parts = [re.sub(r"^the\s+", "", part.strip(), flags=re.IGNORECASE) for part in str(home or "").split(",")]
    return [part for part in parts if part]


def order_where(values: list, home: str = "") -> list:
    """Most specific first: the home town and country and the continents go to the end, in that order. A value
    that is a home part with different case ('amsterdam') counts as that part."""
    general = [part.lower() for part in home_parts(home)] + [continent.lower() for continent in CONTINENTS]
    values = clean_list(values)

    def rank(value):
        text = re.sub(r"^the\s+", "", value.strip().lower())
        return general.index(text) + 1 if text in general else 0

    return sorted(values, key=rank)


def start_minutes(event: dict) -> Optional[int]:
    for value in event.get("when") or []:
        match = CLOCK.match(str(value).strip())
        if match:
            return int(match.group(1)) * 60 + int(match.group(2))
    return None


def sort_key(event: dict) -> tuple:
    """Clock time first; an event with only a part of the day sits at the start of that part, after timed events
    at the same minute; events without a time go last (in their old order, sorted() is stable)."""
    start = start_minutes(event)
    if start is not None:
        return 0, start, 0
    parts = [str(value).lower() for value in event.get("when") or [] if str(value).lower() in PART_OF_DAY_HOURS]
    if parts:
        return 0, PART_OF_DAY_HOURS[parts[0]][0] * 60, 1
    return 1, 0, 0


# ---------------------------------------------------------------------------------------------------------------------
# A whole day
# ---------------------------------------------------------------------------------------------------------------------

def get_events(day: dict) -> list:
    """The events of a day dict, in the order of their keys (event1, event2, ..., event10)."""
    keys = [key for key in day if key.startswith("event") and isinstance(day[key], dict)]
    return [day[key] for key in sorted(keys, key=lambda key: int(re.sub(r"\D", "", key) or 0))]


def normalize_event(event: dict, home: str = "", narrator: str = "") -> dict:
    result = {}
    for field in COURSE_FIELDS:
        value = event.get(field)
        if field in LIST_FIELDS:
            value = clean_list(value)
        elif field == "how_long":
            value = to_minutes(value)
        elif field == "human_turn":
            value = list(value or [])
        else:
            value = str(value or "").strip()
        result[field] = value
    result["when"] = order_when(result["when"])
    result["where"] = order_where(result["where"], home)
    if not result["who"] and narrator:
        result["who"] = [narrator]
    for key, value in event.items():  # keep what the robot adds (source, photo, agent_turn)
        if key not in result:
            result[key] = value
    return result


def to_course_day(day: dict, narrator: str = "", home: str = "", with_chains: bool = True,
                  renumber: bool = True) -> dict:
    """The day in the course format: normalised events, renumbered in time order, with coreference chains.
    narrator: the user's name (default: the most frequent who); home: "town, country" for the order of where.
    renumber=False keeps the event keys as they are, for a day whose keys are already referred to elsewhere (the
    robot bridge maps each photo to its eventN key)."""
    if not renumber:
        result = {key: normalize_event(day[key], home, narrator) for key in day
                  if key.startswith("event") and isinstance(day[key], dict)}
    else:
        events = [normalize_event(event, home, narrator) for event in get_events(day)]
        events.sort(key=sort_key)
        result = {f"event{n}": event for n, event in enumerate(events, start=1)}
    if with_chains:
        result["coreference_chains"] = build_chains(result, narrator or None)
    return result


def validate_day(day: dict) -> list:
    """Problems with the format of a day, as readable strings; [] when the day is fine."""
    problems = []
    events = {key: value for key, value in day.items() if key.startswith("event")}
    if not events:
        problems.append("no events")
    for key, event in events.items():
        if not isinstance(event, dict):
            problems.append(f"{key}: not an object")
            continue
        for field in ROLE_FIELDS:
            if field not in event:
                problems.append(f"{key}: no {field}")
        for field in LIST_FIELDS:
            # the example days write "<PHOTO>" (a string) for a role whose values are on the photo
            if field in event and not isinstance(event[field], list) and event[field] != PHOTO_PLACEHOLDER:
                problems.append(f"{key}: {field} is not a list")
        how_long = event.get("how_long")
        if how_long is not None and (not isinstance(how_long, int) or isinstance(how_long, bool) or how_long <= 0):
            problems.append(f"{key}: how_long {how_long!r} is not a positive whole number of minutes")
        when = event.get("when") or []
        if isinstance(when, list) and when != sorted(when, key=lambda value: when_rank(str(value))):
            problems.append(f"{key}: when is not ordered from specific to general: {when}")
        if not event.get("event_label"):
            problems.append(f"{key}: empty event_label")
    for chain in day.get("coreference_chains", []):
        for mention in chain.get("mentions", []):
            role = mention.get("field", "").split(".")[-1]
            event = events.get(mention.get("event"))
            if event is None:
                problems.append(f"chain {chain.get('entity_id')}: unknown event {mention.get('event')}")
            elif "." not in mention.get("field", "") and mention.get("mention") not in (event.get(role) or []):
                problems.append(f"chain {chain.get('entity_id')}: '{mention.get('mention')}' is not in "
                                f"{mention.get('event')}.{role}")
    return problems


def save_day(day: dict, path: str) -> str:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(day, file, indent=2, ensure_ascii=False)
    return path


def main():
    parser = argparse.ArgumentParser(description="Put a collected day in the course format, with coreference chains")
    parser.add_argument("day", help="JSON file with the collected day")
    parser.add_argument("-o", "--output", help="Output file, by default <day>_course.json")
    parser.add_argument("--narrator", default="", help="The user's name, by default the most frequent who")
    parser.add_argument("--home", default="", help="'town, country' of the user, for the order of where")
    args = parser.parse_args()
    with open(args.day, encoding="utf-8") as file:
        day = to_course_day(json.load(file), args.narrator, args.home)
    for problem in validate_day(day):
        print("Format:", problem)
    print("Saved", save_day(day, args.output or os.path.splitext(args.day)[0] + "_course.json"))


if __name__ == "__main__":
    main()
