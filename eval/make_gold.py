"""C5: the ground truth (GOLD) of the live-test personas, written before the robot session.

Each person has a folder in eval/live/ with two files made from their description of the day:

    eval/live/<name>/persona.json   name, job, home, region, a short "about"
    eval/live/<name>/day.csv        one row per event (easy to edit in a spreadsheet)

This script writes next to them:

    eval/live/<name>/gold.json      GOLD day in the course format, like data/example_days of the course repo
    eval/live/<name>/sheet.md       the sheet the tester reads, with the photos to make
    eval/live/<name>/photos/        put the photos here

Run it after every change to a CSV (and after the photos are made, so the photo gold says what is on them):

    python eval/make_gold.py

CSV columns (lists use "|" between values):
    start        clock time, a multiple of 5 minutes ("07:30"); when is made from it as in the example days:
                 ["07:30", "half past seven", "7 o'clock", "early in the morning", "morning"]
    how_long     minutes
    event_type   one of EVENT_TYPES (the types of the example days)
    event_label, description
    what, where, with_what, with_whom
                 where from specific to general, ending with the town; the persona's region (country, continent)
                 is added unless the last value is already a continent
    photo        name of the photo of this event (empty: no photo), e.g. "breakfast" -> photos/breakfast.jpg
    photo_fills  the roles shown on the photo ("what|with_whom"); in the GOLD they become "<PHOTO>" and their
                 values move to photo.gold, as in the example days, so the scorer compares with those
    photo_note   what the photo shows, for the sheet and the GOLD

The coreference chains come from coref.build_chains on the persona's own names, so check them in the JSON.
"""

import csv
import json
import os
import re
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(EVAL_DIR), "src"))

from cltl.day_agent.coref import build_chains  # noqa: E402
from cltl.day_agent.output import CONTINENTS, PHOTO_PLACEHOLDER, save_day, validate_day  # noqa: E402

LIVE_DIR = os.path.join(EVAL_DIR, "live")
PERSONA_FILE = "persona.json"
DAY_FILE = "day.csv"
GOLD_FILE = "gold.json"
SHEET_FILE = "sheet.md"

# The event types of the course example days
EVENT_TYPES = ["communication", "family", "health", "hobby", "household", "leisure", "meal", "personal_care",
               "pet_care", "shopping", "social", "special", "sport", "study", "travel", "work"]
LIST_SEPARATOR = "|"
ROLE_ORDER = ["event_type", "event_label", "who", "what", "description", "human_turn", "where", "when", "how_long",
              "with_what", "with_whom"]
PHOTO_ROLES = ["what", "where", "with_what", "with_whom"]

HOUR_WORDS = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]
MINUTE_WORDS = {5: "five", 10: "ten", 15: "quarter", 20: "twenty", 25: "twenty-five", 30: "half"}
# (first hour, last hour, phrase, part of the day), as in the example days of the course
DAY_PARTS = [(0, 4, "in the middle of the night", "night"), (5, 8, "early in the morning", "morning"),
             (9, 10, "in the morning", "morning"), (11, 11, "late in the morning", "morning"),
             (12, 12, "around noon", "midday"), (13, 14, "early in the afternoon", "afternoon"),
             (15, 16, "late in the afternoon", "afternoon"), (17, 18, "early in the evening", "evening"),
             (19, 20, "in the evening", "evening"), (21, 23, "late in the evening", "evening")]


# ---------------------------------------------------------------------------------------------------------------------
# when and where
# ---------------------------------------------------------------------------------------------------------------------

def parse_clock(text: str) -> tuple:
    match = re.match(r"^\s*([01]?\d|2[0-3]):([0-5]\d)\s*$", str(text))
    if not match:
        raise ValueError(f"start must be a clock time like 07:30, not {text!r}")
    hour, minute = int(match.group(1)), int(match.group(2))
    if minute % 5:
        raise ValueError(f"start must be a multiple of 5 minutes, not {text!r}")
    return hour, minute


def spoken_time(hour: int, minute: int):
    """'half past seven', 'twenty-five to one'; None on the hour."""
    if minute == 0:
        return None
    if minute <= 30:
        return f"{MINUTE_WORDS[minute]} past {HOUR_WORDS[hour % 12]}"
    return f"{MINUTE_WORDS[60 - minute]} to {HOUR_WORDS[(hour + 1) % 12]}"


def nearest_hour(hour: int, minute: int) -> str:
    """The nearest hour on a 12-hour clock; half past rounds down ('07:30' -> "7 o'clock")."""
    hour = hour if minute <= 30 else hour + 1
    return f"{hour % 12 or 12} o'clock"


def day_part(hour: int) -> tuple:
    for first, last, phrase, part in DAY_PARTS:
        if first <= hour <= last:
            return phrase, part
    raise ValueError(hour)


def when_values(start: str) -> list:
    """All when values of a start time, most specific first, as in the example days."""
    hour, minute = parse_clock(start)
    phrase, part = day_part(hour)
    values = [f"{hour:02d}:{minute:02d}", spoken_time(hour, minute), nearest_hour(hour, minute), phrase, part]
    return [value for value in values if value]


def split(cell) -> list:
    return [value.strip() for value in str(cell or "").split(LIST_SEPARATOR) if value.strip()]


def where_values(cell, region: list) -> list:
    values = split(cell)
    if values and values[-1] not in CONTINENTS:
        values += [part for part in region if part not in values]
    return values


# ---------------------------------------------------------------------------------------------------------------------
# A persona -> GOLD day
# ---------------------------------------------------------------------------------------------------------------------

def read_rows(path: str) -> list:
    with open(path, newline="", encoding="utf-8") as file:
        return [row for row in csv.DictReader(file) if any((value or "").strip() for value in row.values())]


def make_event(row: dict, persona: dict) -> dict:
    event_type = row["event_type"].strip()
    if event_type not in EVENT_TYPES:
        raise ValueError(f"{persona['id']}: unknown event_type {event_type!r} ({row['event_label']})")
    event = {"event_type": event_type, "event_label": row["event_label"].strip(), "who": [persona["name"]],
             "what": split(row["what"]), "description": row["description"].strip(), "human_turn": [],
             "where": where_values(row["where"], persona["region"]), "when": when_values(row["start"]),
             "how_long": int(row["how_long"]), "with_what": split(row["with_what"]),
             "with_whom": split(row["with_whom"])}
    photo = (row.get("photo") or "").strip()
    if photo:
        fills = split(row.get("photo_fills"))
        unknown = [role for role in fills if role not in PHOTO_ROLES]
        if unknown:
            raise ValueError(f"{persona['id']}: photo_fills {unknown} not in {PHOTO_ROLES}")
        event["photo"] = {"file": f"photos/{photo}.jpg", "note": (row.get("photo_note") or "").strip(),
                          "fills": fills, "gold": {role: event[role] for role in fills}}
        for role in fills:
            event[role] = PHOTO_PLACEHOLDER
    return {key: event[key] for key in ROLE_ORDER + [key for key in event if key not in ROLE_ORDER]}


def gold_chains(day: dict, narrator: str) -> list:
    """Chains over the event roles and the photo gold: a with_whom on a photo is a mention in photo.gold.with_whom,
    as in the example days."""
    filled = {}
    for key, event in day.items():
        filled[key] = dict(event)
        for role, values in event.get("photo", {}).get("gold", {}).items():
            filled[key][role] = values
    chains = build_chains(filled, narrator)
    for chain in chains:
        for mention in chain["mentions"]:
            event = day[mention["event"]]
            if event.get(mention["field"]) == PHOTO_PLACEHOLDER:
                mention["field"] = f"photo.gold.{mention['field']}"
    return chains


def make_gold(persona: dict, rows: list) -> dict:
    rows = sorted(rows, key=lambda row: parse_clock(row["start"]))
    day = {f"event{n}": make_event(row, persona) for n, row in enumerate(rows, start=1)}
    day["coreference_chains"] = gold_chains(day, persona["name"])
    return day


# ---------------------------------------------------------------------------------------------------------------------
# Sheets for the testers and the shot list
# ---------------------------------------------------------------------------------------------------------------------

def values_of(event: dict, role: str) -> list:
    value = event.get(role)
    return event["photo"]["gold"][role] if value == PHOTO_PLACEHOLDER else value


def tester_sheet(persona: dict, day: dict) -> str:
    full_name = persona.get("full_name", persona["name"])
    title = persona["name"] if full_name == persona["name"] else f"{persona['name']} — {full_name}"
    who = f"{persona['age']}, {persona['job']}" if persona.get("age") else persona["job"][0].upper() + persona["job"][1:]
    lines = [f"# You are {title}", "",
             f"**{who}.** Lives in {persona['home']}. {persona['about']}", "",
             "Read this sheet for 10 minutes before the session. During the conversation, keep it in front of you,",
             "but tell the day in your own words, as if it were yesterday. Answer what the robot asks; add at most one",
             "extra detail per answer. If the robot gets something wrong, correct it once. Say \"that's all\" when",
             "the robot asks if there is anything else and you have told the whole day.", "",
             "| Time | How long | What you did | Where | With whom | With what |", "|---|---|---|---|---|---|"]
    for key, event in day.items():
        if not key.startswith("event"):
            continue
        place = values_of(event, "where")
        place = ", ".join(value for value in place[:2]) if place else ""
        photo = " 📷" if "photo" in event else ""
        lines.append(f"| {event['when'][0]} | {event['how_long']} min | {event['description']}{photo} | {place} | "
                     f"{', '.join(values_of(event, 'with_whom')) or '—'} | "
                     f"{', '.join(values_of(event, 'with_what')) or '—'} |")
    photos = [(key, event) for key, event in day.items() if key.startswith("event") and "photo" in event]
    if photos:
        lines += ["", "## Your photos (📷)", "",
                  "The operator uploads these at the start. When the robot asks about a photo, answer from the row",
                  "above: the people on it, what you were doing, where and when.", "",
                  "| File | Event | Shows | Must be clearly visible |", "|---|---|---|---|"]
        for key, event in photos:
            gold = "; ".join(f"{role}: {', '.join(values)}" for role, values in event["photo"]["gold"].items())
            lines.append(f"| `{event['photo']['file']}` | {event['when'][0]} {event['event_label']} | "
                         f"{event['photo']['note']} | {gold} |")
    lines += ["", "## People in your day", ""]
    for chain in day["coreference_chains"]:
        if chain["name"] != persona["name"]:
            lines.append(f"- **{chain['name']}** ({chain['type']}): {chain['description'] or '—'}")
    return "\n".join(lines) + "\n"


def write(path: str, text: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def persona_dirs() -> list:
    """The folders in eval/live/ with a persona.json, sorted by name."""
    return sorted(os.path.join(LIVE_DIR, name) for name in os.listdir(LIVE_DIR)
                  if os.path.isfile(os.path.join(LIVE_DIR, name, PERSONA_FILE)))


def load_persona(folder: str) -> dict:
    with open(os.path.join(folder, PERSONA_FILE), encoding="utf-8") as file:
        persona = json.load(file)
    persona["id"] = os.path.basename(folder)
    return persona


def gold_of(folder: str) -> dict:
    return make_gold(load_persona(folder), read_rows(os.path.join(folder, DAY_FILE)))


def main():
    problems = 0
    for folder in persona_dirs():
        persona = load_persona(folder)
        day = make_gold(persona, read_rows(os.path.join(folder, DAY_FILE)))
        for problem in validate_day(day):
            print(f"{persona['id']}: {problem}")
            problems += 1
        save_day(day, os.path.join(folder, GOLD_FILE))
        write(os.path.join(folder, SHEET_FILE), tester_sheet(persona, day))
        os.makedirs(os.path.join(folder, "photos"), exist_ok=True)
        events = sum(key.startswith("event") for key in day)
        print(f"{persona['id']}: {events} events, {len(day['coreference_chains'])} chains, "
              f"{sum('photo' in e for k, e in day.items() if k.startswith('event'))} photos "
              f"-> {os.path.relpath(folder)}/{GOLD_FILE}, {SHEET_FILE}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
