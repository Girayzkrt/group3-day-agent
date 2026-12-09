"""DayAgent: rebuilds one day through conversation, using the timeline (A1) and the gap ranking (A2).

It has the interface of the course's simulated user loop (run_interview): start(), respond(utterance), finish(),
done and day. respond() writes no files and uses no event bus, so the robot service (B) can call it directly; the only
outside call it makes is the extractor, which by default asks the LLM for the events in the answer.

The conversation (our idea: photos first, a timeline with gaps, questions that fit, check what was heard):
1. Ask the name (and the home town, for the most general values of `where`). The home answer may fix the name.
2. Photos first (PHOTOS_FIRST): one question per photo that has no time yet, in upload order.
3. A rough day (ROUGH_DAY): morning, afternoon, evening. Every answer goes through the extractor; each extracted
   event goes through Timeline.add_or_merge, so a later answer fills an event instead of adding it twice. A later
   answer that merges into a photo event gets one follow-up about that photo (PHOTO_FOLLOW_UP).
4. Ask about the top gap (rank_gaps -> group_top_question -> question_for), one question for up to 3 events: no
   time, empty stretches, walking on to the end of the day, then the details per type of activity.
5. Stop: MAX_EVENTS events, MAX_ANSWERS answers, or no gaps left after one last "anything else?". finish() saves
   the day as course JSON. Each answer leaves an entry in `trace` (what it added or filled).

Placeholders for later tasks: question wording (A3, gaps.question_for), confirmation with the ASR confidence (A4, the
`confidence` argument is stored but not used yet), the stopping rule (A5), photos opening the talk (B4).
"""

import dataclasses
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

from cltl.day_agent.confirmation import (ECHO_ROLES, OWN_NAME_PATTERN, confirmation_style, echo_text, is_correction,
                                         match_echoed, parse_name_correction, replace_name)
from cltl.day_agent.gaps import (DEFAULT_DURATION_MIN, TYPE_GROUPS, group_top_question, question_for, rank_gaps,
                                 role_question)
from cltl.day_agent.timeline import MERGE_THRESHOLD, Event, Timeline, get_words, merge_into, parse_clock

# ---------------------------------------------------------------------------------------------------------------------
# Limits and the stopping rule (A5, first version)
# ---------------------------------------------------------------------------------------------------------------------

MAX_EVENTS = 20
MAX_ANSWERS = 25
# How often the agent may ask about the same gap; after that it moves on (e.g. the user does not remember)
MAX_ASKS_PER_GAP = 1
# Walk the day forward: "What did you do after <last activity>?" until the day is over. These gap kinds are asked
# BEFORE walking on (they fix the timeline we have); the other kinds (details) only after the day is complete.
CONTINUE_AFTER_KINDS = {"no_when", "empty_stretch"}
# The day counts as over when an event ends at or after this time, or when an event is about going to bed
END_OF_DAY_MIN = 22 * 60
BEDTIME_WORDS = {"bed", "sleep", "sleeping", "asleep", "bedtime"}
# Stop walking forward after this many "after ...?" answers in a row that bring no new event
MAX_EMPTY_CONTINUES = 2
# A3: put one detail question about an event from the last answer in front of "what did you do after ...?", so details
# are asked while the event is fresh, without an extra turn ("Who did you have lunch with? And what did you do after
# lunch, around 13:00?"). Without it, details are only asked after the walk, and the event cap is often reached first.
# Off: in the 5-day runs it lowered event F1 (0.72 -> 0.48), because detail answers use up the answer budget.
ASK_DETAIL_WHILE_WALKING = False
# Say the time we expect in "what did you do after X, around 07:50?". It helps a person place the next activity, but
# the simulated user tends to take our time over its own; without it, the answer keeps its own time (or none)
OFFER_CONTINUE_TIME = True
# A6: offer a time only when X's duration is known. The simulated user copies an offered time, and the default
# duration (30 min) made it place the rest of the day too early (Emma, Daan)
ASK_END_WHEN_UNKNOWN = True
# An answer to "what did you do after X?" without a clock time starts where X ended. Off for now: it fixed a stalled
# walk on one day but did not raise the 5-day mean; needed when OFFER_CONTINUE_TIME is off
ASSUME_CONTINUE_TIME = False
# Ask "anything else?" once when no gaps are left, so the user can add what the agent missed
ASK_ANYTHING_ELSE = True
# Ask where the user lives: the example days end every `where` with the town, country and continent
ASK_HOME = True
DEFAULT_OUTPUT_FOLDER = "output"

# One extraction call: a cap on the output and on the wait. A runaway JSON generation once held the LLM server for
# over 15 minutes; on the robot the agent must answer, so it goes on without the events of that answer instead
EXTRACT_MAX_TOKENS = 1500
EXTRACT_TIMEOUT_S = 60
# The event types of the example days (the LLM must pick one of these)
EVENT_TYPES = sorted(TYPE_GROUPS)
FALLBACK_TYPE = "special"

# From the course's DayInterviewer (cltl/ma-communicative-robots, src/cltl/demo_chatbot/day_interviewer.py)
STOP_WORDS = {"stop", "quit", "exit", "bye", "goodbye", "done", "end", "finish", "finished", "the end",
              "that's all", "that is all", "enough", "stop please", "please stop", "i want to stop"}
NOT_OTHERS = {"alone", "nobody", "no one", "none", "myself", "herself", "himself", "themselves", "themself", "self"}
LIST_SLOTS = ["what", "with_what", "with_whom", "where"]
PARTS = ["night", "morning", "midday", "afternoon", "evening"]
NAME_PATTERN = re.compile(r"\b(?i:my name is|i am|i'm|this is|call me|it's|it is)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)?)")
# After an explicit "my name is" or "call me", a name typed in lower case is still a name ("i am tired" is not)
EXPLICIT_NAME_PATTERN = re.compile(r"\b(?:my\s+name\s+is|my\s+name's|call\s+me)\s+([a-z][\w'-]*)", re.IGNORECASE)

OPENING = "Hi! I would like to hear about your day. You can say 'stop' at any time. What is your name?"
HOME_QUESTION = "Nice to meet you, {name}. Where do you live? The town and the country are enough."
DAY_QUESTION = "Thank you{name_part}. Tell me about your day: when did you wake up, and what did you do after that?"
CONTINUE_QUESTION = "And what did you do after {label}, around {time}?"
CONTINUE_QUESTION_NO_TIME = "And what did you do after {label}?"
# A6: when we do not know how long X took, ask when it ended instead of guessing "+30 minutes" out loud
CONTINUE_QUESTION_ASK_END = "When did {label} end, and what did you do after that?"
# A name correction without a name to replace looks for the person in the previous answer, then this many earlier ones
NAME_LOOKBACK = 2
PHOTO_WORDS = {"photo", "photos", "picture", "pictures", "pic"}
# The answer to the photo question only renames the photo event when it refers back to it: a photo word, one of
# these phrases ("that was dinner"), or a word shared with the photo's label, objects or place. "I made lunch at 12"
# after a sandcastle photo is a new activity, and the photo is asked about again later
PHOTO_REFERENCE_PHRASES = ("that was", "this was", "it was", "that is", "this is", "it is", "there", "we were")
# A photo event (B3) without a time: ask about the photo itself, its time and the people in it
PHOTO_QUESTION = "Tell me about your photo of {label}: when was that, and who was with you?"
# The same for a photo without a VLM description (B's placeholder when Qwen is not configured): no label to name
PHOTO_QUESTION_NO_DETAILS = "Tell me about the photo you showed me: what were you doing, when was that, and who was with you?"
# The label B's bridge gives a photo when the VLM is not configured: then there is nothing to name the photo by
PHOTO_PLACEHOLDER_LABEL = "an activity in your photo"
NAME_ACK = "Thank you, {name} it is."
ANYTHING_ELSE = "Is there anything else you did today that we have not talked about yet?"

# Our idea, aspect 1 (photos first): after the name and home, one question per photo that has no time yet, before the
# rest of the day. The photos the user showed give the timeline its first anchors.
PHOTOS_FIRST = True
PHOTOS_INTRO = "You showed me {n} photo{s}, let's start with {them}."
# Aspect 2 (a timeline with gaps): then a rough day, one question per part of the day, and only then the gap
# questions (no time, empty stretches, missing details)
ROUGH_DAY = True
ROUGH_DAY_INTRO = "Thank you! Now the rest of your day, briefly."
PART_QUESTIONS = [("morning", "Tell me about your morning: when did you get up, and what did you do until lunch?"),
                  ("afternoon", "And your afternoon: what did you do, and at what times?"),
                  ("evening", "And your evening, until you went to bed?")]
# A later answer about an activity on a photo (it merges into the photo event): say so, and ask one thing that is
# still missing for it, e.g. the VLM's question about a person in the photo, or a missing role of its type
PHOTO_FOLLOW_UP = True
PHOTO_RECOGNISED = "That matches your photo of {label}!"
# The answer to a photo question can name several activities: the photo goes to the one that shares the most words
# with it, plus this bonus for an activity with people when the photo shows a person (the VLM asked about one)
PHOTO_PERSON_BONUS = 2
# An answer that is only a greeting or a filler is not a name: ask the name again
NOT_A_NAME = {"hi", "hello", "hey", "hallo", "yes", "yeah", "yep", "ok", "okay", "sure", "good", "morning",
              "afternoon", "evening", "thanks", "thank", "you", "fine"}
NAME_AGAIN = "Sorry, I did not get that. What is your name?"
# Ways of going somewhere that are not objects
NOT_OBJECTS = {"foot", "on foot", "by foot", "walking", "a walk"}
# An object that starts like a place is a place
PLACE_PHRASE = re.compile(r"^(?:at|in|inside|near) (?:the )?", re.IGNORECASE)
# An "event" whose label only names people is not an activity: it is dropped, so no questions are asked about it
PERSON_WORDS = {"my", "her", "his", "their", "our", "the", "a", "and", "with", "sister", "brother", "mother", "mom",
                "mum", "father", "dad", "parents", "friend", "friends", "girlfriend", "boyfriend", "partner",
                "husband", "wife", "colleague", "colleagues", "roommate", "cousin", "aunt", "uncle", "grandma",
                "grandpa", "son", "daughter", "family", "best"}
# The home answer corrects the name the agent repeated ("Nice to meet you, Domlo" - "My name is Damla")
NAME_FIX_HOME_QUESTION = "Sorry, {name}! Where do you live? The town and the country are enough."
HOME_IN_ANSWER = re.compile(r"\b(?:i\s+live|living|i'm\s+from|i\s+am\s+from|from)\s+(?:in\s+)?(.+)", re.IGNORECASE)


# ---------------------------------------------------------------------------------------------------------------------
# Time phrases as in the example days (copied from DayInterviewer.make_when and its helpers)
# ---------------------------------------------------------------------------------------------------------------------

NUMBER_WORDS = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]
MINUTE_WORDS = {5: "five", 10: "ten", 15: "quarter", 20: "twenty", 25: "twenty-five", 30: "half"}
PARTS_OF_DAY = [(5, "in the middle of the night", "night"), (9, "early in the morning", "morning"),
                (11, "in the morning", "morning"), (12, "late in the morning", "morning"),
                (13, "around noon", "midday"), (15, "early in the afternoon", "afternoon"),
                (17, "late in the afternoon", "afternoon"), (19, "early in the evening", "evening"),
                (21, "in the evening", "evening"), (24, "late in the evening", "evening")]


def spoken_time(hour, minute):
    if minute == 0:
        return None
    if minute <= 30:
        words = MINUTE_WORDS.get(minute, f"{minute} minute{'s' if minute > 1 else ''}")
        return f"{words} past {NUMBER_WORDS[hour % 12]}"
    words = MINUTE_WORDS.get(60 - minute, f"{60 - minute} minute{'s' if 60 - minute > 1 else ''}")
    return f"{words} to {NUMBER_WORDS[(hour + 1) % 12]}"


def nearest_hour(hour, minute):
    return (hour + (1 if minute > 30 else 0)) % 12 or 12


def make_when(start_time):
    """e.g. '05:45' -> ['05:45', 'quarter to six', "6 o'clock", 'early in the morning', 'morning']."""
    hour, minute = [int(part) for part in start_time.split(":")]
    when = [start_time]
    if spoken_time(hour, minute):
        when.append(spoken_time(hour, minute))
    when.append(f"{nearest_hour(hour, minute)} o'clock")
    for before, phrase, part in PARTS_OF_DAY:
        if hour < before:
            when.extend([phrase, part])
            break
    return when


def capitalize(name: str) -> str:
    return name[:1].upper() + name[1:]


def parse_name(text):
    match = NAME_PATTERN.search(text)
    if match:
        return match.group(1)
    match = EXPLICIT_NAME_PATTERN.search(text)
    if match:
        return capitalize(match.group(1))
    return " ".join(re.findall(r"[\w'-]+", text)[:3]) or "the user"


def format_minutes(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# ---------------------------------------------------------------------------------------------------------------------
# Extraction: answer -> event slots
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class ExtractionContext:
    """What the extractor gets for one answer."""
    name: str
    home: str
    question: str
    answer: str
    known_events: list = field(default_factory=list)  # one line per event already on the timeline


def get_event_schema(event_types):
    string_list = {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]}
    properties = {"event_type": {"type": "string", "enum": event_types},
                  "event_label": {"type": "string"},
                  "description": {"type": "string"},
                  "what": string_list, "with_what": string_list, "with_whom": string_list, "where": string_list,
                  "start_time": {"anyOf": [{"type": "string", "pattern": "^[0-2][0-9]:[0-5][0-9]$"}, {"type": "null"}]},
                  "part_of_day": {"anyOf": [{"type": "string", "enum": PARTS}, {"type": "null"}]},
                  "how_long": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                  "end_time": {"anyOf": [{"type": "string", "pattern": "^[0-2][0-9]:[0-5][0-9]$"}, {"type": "null"}]}}
    event = {"type": "object", "properties": properties, "required": list(properties)}
    return {"type": "object", "required": ["events"], "properties": {"events": {"type": "array", "items": event}}}


def parse_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(match.group(0)) if match else {}


class LLMExtractor:
    """Asks an OpenAI-compatible server (llama.cpp) for the events in one answer. The client and model are given by
    the caller: this module does not know the server URL."""

    def __init__(self, client, model, event_types=EVENT_TYPES, examples=()):
        self.client = client
        self.model = model
        self.event_types = list(event_types)
        self.examples = list(examples)
        self.schema = get_event_schema(self.event_types)

    def instruction(self, context: ExtractionContext) -> str:
        home = context.home or "an unknown town"
        text = f"""
            You extract the activities of {context.name} from one answer in an interview about {context.name}'s day.
            {context.name} lives in {home}. Write about {context.name} in the third person.

            Return a JSON object with a list of events, one per activity in the answer, in the order they happened.
            Waking up, getting up and going to bed are activities too: include them. Include an activity that is
            only half described at the end of the answer, with what is known.
            Each event has the slots:
            - event_type: one of {", ".join(self.event_types)}
            - event_label: a short noun phrase for the activity, e.g. "waking up", "breakfast", "lecture",
              "cycling to work", "lunch with a friend". Not a past-tense sentence: "lunch", not "had lunch";
              "lecture", not "attended a lecture"
            - description: one short sentence about the activity without the subject
            - what: the things the activity was about: food, objects, topics
            - with_what: the tools, devices or vehicles that were used
            - with_whom: the people or animals that took part, with their relation if known, e.g. ["his colleague Tom"]
            - where: the place from the most specific to the most general, ending with the town, country and continent.
              For travel, where is the destination
            - start_time: the clock time it started as "HH:MM" in 24 hours, null if not said
            - part_of_day: night, morning, midday, afternoon or evening if said without a clock time, else null
            - how_long: the duration in minutes, null if not said
            - end_time: the clock time it ended as "HH:MM" in 24 hours, null if not said

            Going somewhere by bike, on foot, by car, bus, tram, metro or train is a travel event, not sport, unless
            it was exercise for its own sake (a run, a bike tour). Its event_label says where to, e.g. "cycling to the
            gym", and its with_what holds the vehicle.
            The answer can be about an activity that was already noted (see the list below). Then use the SAME
            event_label and only fill what the answer adds, e.g. a time or a duration. If the user says yes to a
            question such as "Did the lecture go on until 11:10?", give the lecture with its start_time and the
            how_long that makes it end then.
            Only use what the user said: an empty list for a slot that was not mentioned, never ["alone"] or
            ["herself"]. Do not make things up. If the answer is about no activity, return an empty list.
            If the user talks about a photo, the activity is the one marked "from a photo": use its event_label.
            If the user corrects a time or a place the agent repeated ("No, it was at 9"), give that activity with
            the SAME event_label and the corrected value.
            """
        if context.known_events:
            text += "\nActivities already noted:\n" + "\n".join(f"- {line}" for line in context.known_events)
        if self.examples:
            text += "\n\nExamples of events from other people:\n\n" + "\n\n".join(self.examples)
        return text

    def __call__(self, context: ExtractionContext) -> list:
        messages = [{"role": "system", "content": self.instruction(context)},
                    {"role": "user", "content": f"Agent: {context.question}\nUser: {context.answer}\n\nJSON:"}]
        try:
            response = self.client.chat.completions.create(
                model=self.model, temperature=0, messages=messages, max_tokens=EXTRACT_MAX_TOKENS,
                timeout=EXTRACT_TIMEOUT_S,
                response_format={"type": "json_schema", "json_schema": {"name": "events", "schema": self.schema}})
            return parse_json(response.choices[0].message.content).get("events", [])
        except Exception as error:  # the conversation goes on without the events of this answer
            print("Could not extract the events:", error)
            return []


def event_from_slots(slots: dict, name: str, turn: dict, event_types=EVENT_TYPES, agent_turn: dict = None) -> Event:
    """An Event from the extractor's slots, with `when` written as in the example days."""
    start_time = slots.get("start_time")
    if start_time and re.fullmatch(r"([01][0-9]|2[0-3]):[0-5][0-9]", start_time):
        when = make_when(start_time)
    else:
        when = [slots["part_of_day"]] if slots.get("part_of_day") in PARTS else []
    how_long = slots.get("how_long")
    lists = {slot: [str(value) for value in (slots.get(slot) or [])] for slot in LIST_SLOTS}
    not_others = NOT_OTHERS | {name.lower()}
    lists["with_whom"] = [person for person in lists["with_whom"] if person.lower() not in not_others]
    # a place the LLM put among the objects ("at <place>") belongs in where
    places = [item for item in lists["with_what"] if PLACE_PHRASE.match(item)]
    lists["with_what"] = [item for item in lists["with_what"] if item not in places and item.lower() not in NOT_OBJECTS]
    moved = [PLACE_PHRASE.sub("", item) for item in places]
    lists["where"] = [place for place in moved if place not in lists["where"]] + lists["where"]  # most specific first
    event_type = slots.get("event_type")
    return Event(event_type=event_type if event_type in event_types else FALLBACK_TYPE,
                 event_label=slots.get("event_label") or "", who=[name], description=slots.get("description") or "",
                 when=when, how_long=how_long if isinstance(how_long, int) and how_long > 0 else None,
                 human_turn=[turn], agent_turn=[agent_turn] if agent_turn else [], **lists)


# ---------------------------------------------------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------------------------------------------------

def stems(label: str) -> set:
    """Label words with a plain -ing/-s ending cut off, so "showering" ~ "shower" (only for matching detail answers)."""
    return {re.sub(r"(ing|s)$", "", word) if len(word) > 5 else word for word in get_words(label)}


def names_only_people(slots: dict) -> bool:
    """Whether the label is only people: words of with_whom, PERSON_WORDS and capitalised names, at least one of
    them not just capitalised."""
    people = {word.lower() for person in slots.get("with_whom") or [] for word in re.findall(r"[\w'-]+", person)}
    words = re.findall(r"[\w'-]+", slots["event_label"])
    known = [w.lower() in people or w.lower() in PERSON_WORDS for w in words]
    return any(known) and all(k or w[0].isupper() for k, w in zip(known, words))


def refers_to_photo(utterance: str, event: Event, photo: Event) -> bool:
    """Is this answer (and the event extracted from it) about the photo? See PHOTO_REFERENCE_PHRASES.
    A photo without visual details (no VLM description, e.g. no Qwen key) has nothing to compare: the answer to its
    question is taken to be about it."""
    if not photo.what and not photo.where:
        return True
    text = " " + " ".join(re.findall(r"[a-z']+", utterance.lower())) + " "
    if get_words(utterance) & PHOTO_WORDS or any(f" {phrase} " in text for phrase in PHOTO_REFERENCE_PHRASES):
        return True
    words = lambda e: stems(" ".join([e.event_label] + list(e.what) + list(e.where)))
    return bool(words(event) & words(photo))


NOT_STATE = {"extractor", "max_answers", "max_events", "output_folder", "ask_home", "timeline"}


def _encode(value):
    """JSON-compatible form of a DayAgent attribute: sets, tuples and dicts (gap_key has tuple keys) are tagged."""
    if isinstance(value, (set, frozenset)):
        return {"set": [_encode(item) for item in value]}
    if isinstance(value, tuple):
        return {"tuple": [_encode(item) for item in value]}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {"pairs": [[_encode(key), _encode(item)] for key, item in value.items()]}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot save a {type(value).__name__} in the agent state")


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if isinstance(value, dict):
        if "set" in value:
            return {_decode(item) for item in value["set"]}
        if "tuple" in value:
            return tuple(_decode(item) for item in value["tuple"])
        return {_decode(key): _decode(item) for key, item in value["pairs"]}
    return value


def gap_key(gap):
    """Identifies a gap across turns, to count how often it was asked."""
    if gap.kind == "empty_stretch":
        return gap.kind, gap.start_min, gap.end_min
    return gap.kind, gap.role, tuple(gap.event_ids)


class DayAgent:
    def __init__(self, extractor: Callable[[ExtractionContext], list], output_folder: Optional[str] = DEFAULT_OUTPUT_FOLDER,
                 ask_home: bool = ASK_HOME, max_answers: int = MAX_ANSWERS, max_events: int = MAX_EVENTS):
        self.extractor = extractor
        self.max_answers = max_answers  # the robot uses a lower cap (robot_agent.LIVE_MAX_ANSWERS)
        self.max_events = max_events
        self.output_folder = output_folder
        self.ask_home = ask_home
        self.timeline = Timeline()
        self.state = "name"
        self.name = "the user"
        self.home = ""
        self.question = ""
        self.turn_id = 0
        self.answers = 0
        self.asked = {}
        self.asked_anything_else = False
        self.last_was_continue = False
        self.empty_continues = 0
        # A3: events the last answer added or filled in
        self.recent_ids = []
        self.detailed_ids = set()  # events that already had their one detail question while walking
        self.detail_targets = []  # events the last question asked a detail about
        self.last_utterance = self.previous_utterance = ""  # A name correction looks back one answer
        self.earlier_utterances = []  # and, if that answer named nobody, a few answers further (NAME_LOOKBACK)
        self.photo_target = None  # the photo event the last question was about
        self.reasked_photos = set()  # photos whose question came back once because the answer was about else
        self.asked_end = set()  # events we asked "when did X end?" about
        self.continue_time = None  # the time offered in the last "what did you do after ...?" question
        # A4: events whose time/place the last question echoed, as (event_id, roles)
        self.echoed = []
        self.carried_added = 0
        self.last_confidence = None
        self.path = None
        # photos first and the rough day (aspects 1 and 2)
        self.photos_pending = False
        self.parts_left = [part for part, _ in PART_QUESTIONS] if ROUGH_DAY else []
        self.photo_questions = {}  # photo event id -> the VLM's question about a person in it (set by the robot)
        self.photo_followed = set()  # photo events that got their one follow-up after a later answer matched them
        self.photo_matches = []  # photo events the last answer merged into (not as the answer to the photo question)
        # what the last question was about, and one entry per answer: what it added or filled (see trace_entry)
        self.question_kind = ""
        self.question_about = []
        self.trace = []

    # ---- saving and restoring (the robot bridge restarts without calling the LLM again)

    def to_state(self) -> dict:
        """The conversation state as a JSON-compatible value: the timeline plus every dialogue attribute.
        The extractor and the settings given to __init__ are not part of it."""
        fields = {name: _encode(value) for name, value in vars(self).items() if name not in NOT_STATE}
        return {"fields": fields, "next_id": self.timeline._next_id,
                "events": {event_id: dataclasses.asdict(event) for event_id, event in self.timeline.events.items()}}

    def load_state(self, state: dict):
        """Undo to_state on a fresh agent (made with the same settings)."""
        for name, value in state["fields"].items():
            setattr(self, name, _decode(value))
        self.timeline.events = {event_id: Event(**data) for event_id, data in state["events"].items()}
        self.timeline._next_id = state["next_id"]

    # ---- the simulated-user interface

    @property
    def done(self) -> bool:
        return self.state == "done"

    @property
    def day(self) -> dict:
        return self.timeline.to_course_json()

    def start(self) -> str:
        self.turn_id = 1
        return self.ask(OPENING, "name")

    def respond(self, utterance: str, confidence: Optional[str] = None) -> str:
        """The answer of the user -> the next question, or the closing line. No file or bus I/O."""
        utterance = utterance.strip()
        self.turn_id += 1
        self.answers += 1
        self.last_confidence = confidence  # A4 will use it
        before = {event_id: dataclasses.asdict(event) for event_id, event in self.timeline.events.items()}
        asked = (self.question, self.question_kind, self.question_about)
        if utterance.lower().strip(".! ") in STOP_WORDS:
            reply = self.finish()
        else:
            reply = getattr(self, f"_on_{self.state}")(utterance)
        self.trace.append(self.trace_entry(utterance, asked, before))
        self.turn_id += 1
        return reply

    def trace_entry(self, utterance: str, asked: tuple, before: dict) -> dict:
        """One answer in the trace: the question and what it was about, the answer, and the events it added
        (id -> label) or filled (id -> the roles that changed). Shows whether an answer landed in the event the
        question was about, or made a second one."""
        added, filled = {}, {}
        for event_id, event in self.timeline.events.items():
            if event_id not in before:
                added[event_id] = event.event_label
                continue
            now = dataclasses.asdict(event)
            roles = [role for role in ("event_type", "event_label", "what", "where", "when", "how_long", "with_what",
                                       "with_whom") if now[role] != before[event_id][role]]
            if roles:
                filled[event_id] = roles
        question, kind, about = asked
        return {"turn_id": self.turn_id, "question": question, "kind": kind, "about": list(about),
                "answer": utterance, "added": added, "filled": filled}

    def finish(self) -> str:
        self.state = "done"
        if not self.timeline.events:
            return "Thank you! You did not tell me about any activities, so there is nothing to save."
        if self.output_folder:
            self.save()
        return f"Thank you for telling me about your day, {self.name}! {self.summary()}"

    def add_photo_events(self, events: list) -> list:
        """Seed events from photos (B3): each one is merged into the timeline with source='photo'."""
        ids = []
        for data in events:
            event = data if isinstance(data, Event) else Event.from_dict(data, source="photo")
            event.source = "photo"
            ids.append(self.timeline.add_or_merge(event)[0])
        return ids

    # ---- states

    def _on_name(self, utterance):
        words = re.findall(r"[a-z']+", utterance.lower())
        if not NAME_PATTERN.search(utterance) and not EXPLICIT_NAME_PATTERN.search(utterance) \
                and all(word in NOT_A_NAME for word in words):
            return self.ask(NAME_AGAIN, "name")
        self.name = parse_name(utterance)
        if self.ask_home:
            self.state = "home"
            return self.ask(HOME_QUESTION.format(name=self.name), "home")
        return self.begin_day(f", {self.name}")

    def _on_home(self, utterance):
        fix = parse_name_correction(utterance)
        own = OWN_NAME_PATTERN.search(utterance)
        new_name = capitalize(own.group(1)) if own else (fix[1] if fix else None)
        if new_name and new_name.lower() != self.name.lower():
            # "My name is Damla" after "Nice to meet you, Domlo": fix the name; keep a home said in the same answer
            self.name = new_name
            home = HOME_IN_ANSWER.search(utterance)
            if not home:
                return self.ask(NAME_FIX_HOME_QUESTION.format(name=new_name), "home")
            utterance = home.group(1)
        self.home = utterance.strip(" .")
        return self.begin_day("")

    def begin_day(self, name_part: str) -> str:
        """After the name and home: the photo round (aspect 1), else the rough day (aspect 2), else the day question."""
        self.state = "events"
        photos = [i for i, e in self.timeline.events.items() if e.source == "photo" and not e.has_time]
        if PHOTOS_FIRST and photos:
            self.photos_pending = True
            n = len(photos)
            intro = PHOTOS_INTRO.format(n=n, s="" if n == 1 else "s", them="it" if n == 1 else "those")
            question = self.ask_gaps(self.photo_gaps())
            return self.ask(f"Thank you{name_part}. {intro} {question}")
        if self.parts_left:
            question = self.part_question()
            return self.ask(f"Thank you{name_part}. {question}")
        return self.ask(DAY_QUESTION.format(name_part=name_part), "day")

    def photo_gaps(self) -> list:
        """The open no-time gaps of photo events, in the order the photos came in."""
        return [gap for gap in self.open_gaps()
                if gap.kind == "no_when" and self.timeline.events[gap.event_ids[0]].source == "photo"]

    def part_question(self) -> str:
        part = self.parts_left.pop(0)
        return self.ask(dict(PART_QUESTIONS)[part], f"rough_day:{part}")

    def _on_events(self, utterance):
        name_fix = parse_name_correction(utterance)
        previous_ids = list(self.recent_ids)
        if self.previous_utterance:
            self.earlier_utterances = (self.earlier_utterances + [self.previous_utterance])[-NAME_LOOKBACK:]
        self.previous_utterance, self.last_utterance = self.last_utterance, utterance
        correcting = bool(self.echoed) and is_correction(utterance) and not name_fix
        # before extracting: the extractor may add the new name to the same event, which must not look like the
        # name to replace
        ack = self.correct_name(*name_fix, previous_ids) if name_fix else ""
        added, touched = self.extract(utterance, correcting)
        if name_fix:
            self.drop_repeated_name(name_fix[1])
            if ack:
                return self.ask(f"{ack} {self.next_question(added)}" if not self.done else ack)
        added += self.carried_added
        self.carried_added = 0
        style = confirmation_style(self.last_confidence)
        echo = echo_text([(self.timeline.events[i], roles) for i, roles in touched], style)
        if echo and style == "explicit" and self.answers < self.max_answers:
            # its own question; the next question waits, and the new events still count for the walk forward
            self.echoed, self.carried_added = touched, added
            return self.ask(echo, "confirm", [i for i, _ in touched])
        follow_up = self.photo_follow_up()
        if follow_up:
            # the walk forward still counts the new events of this answer at the next question
            self.carried_added = added
            if echo:
                self.echoed = touched
                return self.ask(f"{echo} {follow_up}")
            return follow_up
        question = self.next_question(added)
        if echo and not self.done:
            self.echoed = touched
            return self.ask(f"{echo} {question}")
        return question

    def pick_photo_answer(self, events: list, utterance: str, photo_id: str) -> Optional[int]:
        """The index of the activity in this answer to the photo question that is the photo: of those that are new
        (no merge with another event) and refer to the photo, the one sharing the most words with the photo's label,
        objects and place, plus PHOTO_PERSON_BONUS if it has people and the photo shows a person. Ties: the first.
        None if no activity refers to the photo."""
        photo = self.timeline.events[photo_id]
        photo_words = stems(" ".join([photo.event_label] + list(photo.what) + list(photo.where)))
        best = None
        for n, event in enumerate(events):
            _, score = self.timeline.best_match(event)
            if score >= MERGE_THRESHOLD or not refers_to_photo(utterance, event, photo):
                continue
            value = len(stems(" ".join([event.event_label] + list(event.what) + list(event.where))) & photo_words)
            if photo_id in self.photo_questions and event.with_whom:
                value += PHOTO_PERSON_BONUS
            if best is None or value > best[0]:
                best = (value, n)
        return best[1] if best else None

    def mentions(self, utterance: str, event_id: str) -> bool:
        """Whether the answer itself names the event (a word of its label or objects): an LLM that repeats a known
        event for an answer without content is no reason to talk about that photo."""
        event = self.timeline.events[event_id]
        return bool(stems(utterance) & stems(" ".join([event.event_label] + list(event.what))))

    def photo_follow_up(self) -> str:
        """'That matches your photo of X!' + one question about what is still missing for that photo event, when
        the last answer merged into a photo event (once per photo). The VLM's question about a person in the photo
        comes first while nobody is named for it; else the top missing role of the event's type. '' when there is
        nothing to ask, or when the answer cap or event cap is reached (the next question then ends the talk)."""
        if (not PHOTO_FOLLOW_UP or self.answers >= self.max_answers
                or len(self.timeline) >= self.max_events):
            return ""
        for event_id in self.photo_matches:
            if event_id in self.photo_followed or event_id not in self.timeline.events:
                continue
            self.photo_followed.add(event_id)
            event = self.timeline.events[event_id]
            recognised = PHOTO_RECOGNISED.format(label=event.event_label or "that")
            person_question = self.photo_questions.pop(event_id, None)
            if person_question and not event.with_whom:
                self.detail_targets = [event_id]
                return self.ask(f"{recognised} {person_question}", "photo_follow_up", [event_id])
            for gap in self.open_gaps():
                if gap.kind == "missing_role" and gap.event_ids == [event_id]:
                    self.asked[gap_key(gap)] = self.asked.get(gap_key(gap), 0) + 1
                    self.detail_targets = [event_id]
                    question = role_question(gap.role, gap.group, event.event_label or "that")
                    return self.ask(f"{recognised} {question}", "photo_follow_up", [event_id])
        return ""

    # ---- helpers

    def drop_repeated_name(self, name: str) -> None:
        """After a name correction: 'Alice' next to 'her friend Alice' in one event is the same person once."""
        for event in self.timeline.events.values():
            people = [p for n, p in enumerate(event.with_whom) if p not in event.with_whom[:n]]
            if any(p != name and name in p.split() for p in people):
                people = [p for p in people if p != name]
            event.with_whom = people

    def correct_name(self, old, new, about_user, previous_ids) -> str:
        """Apply "Actually, her name is Alice": replace the person named last (or `old`) in the events of the
        previous answer, else in the newest event with people. Returns the acknowledgement, '' if nothing changed."""
        if about_user:
            self.name = new
            for event in self.timeline.events.values():
                event.who = [new]
            return NAME_ACK.format(name=new)
        if old:
            changed = False
            for event in self.timeline.events.values():
                fixed = [replace_name(person, old, new) for person in event.with_whom]
                changed |= fixed != event.with_whom
                event.with_whom = fixed
            return NAME_ACK.format(name=new) if changed else ""
        # the person to rename: one the user named in the previous answer (the extractor may also have touched
        # older events in that answer, e.g. "breakfast with Lotte"), else the last person of the newest event
        ids = [i for i in previous_ids if i in self.timeline.events]
        ids += [i for i in reversed(list(self.timeline.events)) if i not in ids]
        # newest answer first: "Actually, his name is Murat" may come one or two answers after "with my cousin Mehmet"
        for utterance in [self.previous_utterance] + self.earlier_utterances[::-1]:
            said = set(re.findall(r"[A-Z][\w'-]*", utterance))
            for event_id in ids:
                event = self.timeline.events[event_id]
                for n in reversed(range(len(event.with_whom))):
                    if set(re.findall(r"[A-Z][\w'-]*", event.with_whom[n])) & said:
                        event.with_whom[n] = replace_name(event.with_whom[n], None, new)
                        return NAME_ACK.format(name=new)
        for event_id in ids:
            event = self.timeline.events[event_id]
            if event.with_whom:
                event.with_whom[-1] = replace_name(event.with_whom[-1], None, new)
                return NAME_ACK.format(name=new)
        return ""

    def ask(self, question: str, kind: str = None, about=None) -> str:
        """Remember the question (for the extractor and the trace) and return it. kind/about say what it asks about,
        e.g. ("empty_stretch", [the events around it]); None keeps the kind already set for this reply."""
        self.question = question
        if kind is not None:
            self.question_kind, self.question_about = kind, list(about or [])
        return question

    def known_events(self) -> list:
        lines = []
        for _, event in self.timeline.sorted_events():
            time = format_minutes(event.start_min) if event.time_exact else (event.when[0] if event.when else "time unknown")
            length = f", {event.how_long} min" if event.how_long else ""
            photo = ", from a photo" if event.source == "photo" else ""
            lines.append(f"{event.event_label} ({event.event_type}), {time}{length}{photo}")
        return lines

    def extract(self, utterance: str, correcting: bool = False) -> tuple:
        """Extract the events in the answer and merge them into the timeline. When the answer corrects the echo (A4),
        an event about an echoed event overwrites its time/place instead. Returns (number of NEW events, touched)
        where touched lists (event_id, roles) whose time or place this answer set or changed."""
        context = ExtractionContext(self.name, self.home, self.question, utterance, self.known_events())
        turn = {"turn_id": self.turn_id, "utterance": utterance}
        agent_turn = {"turn_id": self.turn_id - 1, "utterance": self.question}
        self.photo_matches = []
        before = {i: (list(e.when), list(e.where)) for i, e in self.timeline.events.items()}
        echoed = [(i, self.timeline.events[i]) for i, _ in self.echoed if i in self.timeline.events]
        self.echoed = []
        self.recent_ids = []
        detail_targets, self.detail_targets = self.detail_targets, []
        continue_time = self.continue_time
        photo_target, self.photo_target = self.photo_target, None
        asked_photo = photo_target  # the photo this answer is about: merging into it is no "later match"
        if photo_target is None and get_words(utterance) & PHOTO_WORDS:
            # "the dinner in the photo was at seven": the one photo we have no time for yet
            untimed = [i for i, e in self.timeline.events.items() if e.source == "photo" and not e.has_time]
            photo_target = untimed[0] if len(untimed) == 1 else None
        added = 0
        extracted = [(slots, event_from_slots(slots, self.name, turn, agent_turn=agent_turn))
                     for slots in self.extractor(context)
                     if slots.get("event_label") and not names_only_people(slots)]
        photo_pick = (self.pick_photo_answer([event for _, event in extracted], utterance, photo_target)
                      if photo_target in self.timeline.events else None)
        for n, (slots, event) in enumerate(extracted):
            detail_target = self.match_detail_target(event, detail_targets)
            if detail_target is not None:
                # A3: the answer to a detail question restates the event ("we used a towel for showering"); without
                # a clock time it would not merge by A1's score and would become a second "showering"
                merge_into(self.timeline.events[detail_target], event)
                self.recent_ids.append(detail_target)
                continue
            if ASSUME_CONTINUE_TIME and self.last_was_continue and continue_time and not event.time_exact:
                # the answer to "what did you do after X (, around 07:50)?" without its own clock time: the first new
                # activity is taken to start where X ended (else it stays vague and the walk stalls on X)
                event.when = make_when(continue_time) + [w for w in event.when if w not in PARTS]
                event.refresh_time()
                continue_time = None
            if photo_target is not None and photo_target in self.timeline.events:
                if n == photo_pick:
                    # the answer about the photo: the user's words name it better than the VLM's label
                    photo = self.timeline.events[photo_target]
                    photo.event_label = event.event_label or photo.event_label
                    merge_into(photo, event)
                    self.recent_ids.append(photo_target)
                    self.apply_end_time(photo_target, slots.get("end_time"))
                    photo_target = None  # only one activity of the answer is the photo
                    continue
                if photo_pick is None:
                    _, score = self.timeline.best_match(event)
                    if score < MERGE_THRESHOLD:
                        self.unask_photo(photo_target)  # the user moved on: ask about the photo again later
                    photo_target = None
            target = match_echoed(event, echoed) if correcting else None
            if target:
                self.timeline.correct(target, event, ECHO_ROLES)
                merge_into(self.timeline.events[target], event)  # other roles: only fill, as in A1
                self.recent_ids.append(target)
                continue
            event_id, merged = self.timeline.add_or_merge(event)
            added += not merged
            self.recent_ids.append(event_id)
            if (merged and event_id != asked_photo and self.timeline.events[event_id].source == "photo"
                    and event_id not in self.photo_matches and self.mentions(utterance, event_id)):
                self.photo_matches.append(event_id)
            self.apply_end_time(event_id, slots.get("end_time"))
        touched = []
        for event_id, event in self.timeline.events.items():
            old_when, old_where = before.get(event_id, ([], []))
            roles = [role for role, old in (("when", old_when), ("where", old_where))
                     if getattr(event, role) and getattr(event, role) != old]
            if roles:
                touched.append((event_id, roles))
        return added, touched

    def open_gaps(self) -> list:
        """The gaps that may still be asked. Details of a photo that never got a time are not asked: its label is the
        VLM's description ("two hands holding popcorn"), and the told activity it shows is usually a separate event."""
        return [gap for gap in rank_gaps(self.timeline) if self.asked.get(gap_key(gap), 0) < MAX_ASKS_PER_GAP
                and not (gap.kind == "missing_role" and self.is_untimed_photo(gap.event_ids[0]))]

    def is_untimed_photo(self, event_id: str) -> bool:
        event = self.timeline.events.get(event_id)
        return event is not None and event.source == "photo" and not event.has_time

    def next_question(self, added: int) -> str:
        """Order: fix the timeline we have (no time, empty stretches) -> walk the day forward -> details -> one
        'anything else?' -> stop. Stop early at max_events events or max_answers answers (default MAX_EVENTS, MAX_ANSWERS)."""
        if self.last_was_continue:
            self.empty_continues = 0 if added else self.empty_continues + 1
        self.last_was_continue = False
        if len(self.timeline) >= self.max_events or self.answers >= self.max_answers:
            return self.finish()
        if self.photos_pending:
            # aspect 1: the photo round, one photo after the other, then the rough day
            photo_gaps = self.photo_gaps()
            if photo_gaps:
                return self.ask_gaps(photo_gaps)
            self.photos_pending = False
            if self.parts_left:
                return self.ask(f"{ROUGH_DAY_INTRO} {self.part_question()}")
        if self.parts_left:
            # aspect 2: a rough day, morning, afternoon and evening, before the gap questions
            return self.part_question()
        gaps = self.open_gaps()
        if gaps and gaps[0].kind in CONTINUE_AFTER_KINDS:
            return self.ask_gaps(gaps)
        if self.day_is_open():
            self.last_was_continue = True
            detail = self.detail_question(gaps) if ASK_DETAIL_WHILE_WALKING else ""
            _, last = self.last_event()
            last_id = next((i for i, e in self.timeline.events.items() if e is last), None)
            question = f"{detail} {self.continue_question()}" if detail else self.continue_question()
            return self.ask(question, "walk", [last_id] if last_id else [])
        if gaps:
            return self.ask_gaps(gaps)
        # one "anything else?" when the gaps run out; ask again only if it brought something new
        if ASK_ANYTHING_ELSE and (not self.asked_anything_else or added):
            self.asked_anything_else = True
            return self.ask(ANYTHING_ELSE, "anything_else")
        return self.finish()

    def ask_gaps(self, gaps: list) -> str:
        group = group_top_question(gaps)
        first = self.timeline.events[group[0].event_ids[0]] if group and group[0].event_ids else None
        if group[0].kind == "no_when" and first.source == "photo":
            # the photo question names one photo: only its gap counts as asked, the other untimed photos stay open
            self.asked[gap_key(group[0])] = self.asked.get(gap_key(group[0]), 0) + 1
            self.photo_target = group[0].event_ids[0]
            if not first.what and not first.where and first.event_label in ("", PHOTO_PLACEHOLDER_LABEL):
                return self.ask(PHOTO_QUESTION_NO_DETAILS, "photo", [self.photo_target])
            return self.ask(PHOTO_QUESTION.format(label=first.event_label or "that"), "photo", [self.photo_target])
        for gap in group:
            self.asked[gap_key(gap)] = self.asked.get(gap_key(gap), 0) + 1
        if group and group[0].kind == "missing_role":
            self.detail_targets = [gap.event_ids[0] for gap in group]
        return self.ask(question_for(group, self.timeline), group[0].kind,
                        [event_id for gap in group for event_id in gap.event_ids])

    def unask_photo(self, event_id: str) -> None:
        """The answer to the photo question was about something else: its no_when gap may be asked again, once."""
        if event_id in self.reasked_photos:
            return
        self.reasked_photos.add(event_id)
        for key in [k for k in self.asked if k[0] == "no_when" and k[-1] == (event_id,)]:
            del self.asked[key]

    def apply_end_time(self, event_id: str, end_time) -> None:
        """A6: "the lecture ended at 10:45" -> how_long of the lecture, if its start is known and how_long is not."""
        event = self.timeline.events[event_id]
        end = parse_clock(end_time) if isinstance(end_time, str) else None
        if end is not None and event.how_long is None and event.time_exact and end > event.start_min:
            event.how_long = end - event.start_min
            event.refresh_time()

    def match_detail_target(self, event: Event, targets: list):
        """The event a detail question asked about, if this extracted event (without a clock time) is about it:
        a shared word in the label ("shower" ~ "my shower"). Same type alone is not enough: a baker's day has many
        work events."""
        if event.time_exact:
            return None
        for target in targets:
            known = self.timeline.events.get(target)
            if known and stems(known.event_label) & stems(event.event_label):
                return target
        return None

    def detail_question(self, gaps: list) -> str:
        """The top missing-role gap of an event from the last answer, as a question; '' when there is none.
        One detail per event while walking; its other roles wait for the detail phase after the walk."""
        for gap in gaps:
            event_id = gap.event_ids[0]
            if gap.kind == "missing_role" and event_id in self.recent_ids and event_id not in self.detailed_ids:
                self.detailed_ids.add(event_id)
                self.detail_targets = [event_id]
                self.asked[gap_key(gap)] = self.asked.get(gap_key(gap), 0) + 1
                label = self.timeline.events[gap.event_ids[0]].event_label or "that"
                return role_question(gap.role, gap.group, label)
        return ""

    def last_event(self):
        """The exactly timed event that ends last (an event without how_long ends DEFAULT_DURATION_MIN later)."""
        timed = [e for e in self.timeline.events.values() if e.time_exact]
        if not timed:
            return None, None
        # ties: the event that started last, then the one added last ("shift" after "cycling", both at 06:45)
        ends = [(e.end_min if e.end_min is not None else e.start_min + DEFAULT_DURATION_MIN, e.start_min, n, e)
                for n, e in enumerate(timed)]
        end, _, _, event = max(ends, key=lambda item: item[:3])
        return end, event

    def day_is_open(self) -> bool:
        """Whether to ask 'what did you do after ...?': the day is not over yet and walking on still brings events."""
        if self.empty_continues >= MAX_EMPTY_CONTINUES:
            return False
        if any(get_words(e.event_label) & BEDTIME_WORDS for e in self.timeline.events.values()):
            return False
        end, event = self.last_event()
        return event is not None and end < END_OF_DAY_MIN

    def continue_question(self) -> str:
        end, event = self.last_event()
        label = event.event_label or "that"
        # kept even when not said: an answer without a clock time starts here (see extract)
        self.continue_time = format_minutes(end)
        if not OFFER_CONTINUE_TIME:
            return CONTINUE_QUESTION_NO_TIME.format(label=label)
        if ASK_END_WHEN_UNKNOWN and event.how_long is None and id(event) not in self.asked_end:
            self.asked_end.add(id(event))  # once per event: if the end stays unknown, fall back to the guess
            return CONTINUE_QUESTION_ASK_END.format(label=label)
        return CONTINUE_QUESTION.format(label=label, time=self.continue_time)

    def summary(self) -> str:
        n = len(self.timeline)
        timed = [e for e in self.timeline.events.values() if e.time_exact]
        if not timed:
            return f"I noted {n} activit{'y' if n == 1 else 'ies'}."
        first = min(e.start_min for e in timed)
        last = max(e.end_min if e.end_min is not None else e.start_min for e in timed)
        return (f"I noted {n} activit{'y' if n == 1 else 'ies'}, "
                f"from {format_minutes(first)} to {format_minutes(last % (24 * 60))}.")

    def save(self) -> str:
        """Write the day as course JSON to output_folder. Coreference chains are added by C (coref.py)."""
        os.makedirs(self.output_folder, exist_ok=True)
        if not self.path:
            slug = re.sub(r"[^a-z0-9]+", "_", self.name.lower()).strip("_")[:40] or "user"
            self.path = os.path.join(self.output_folder, f"day_{slug}_day_agent_{datetime.now():%Y%m%d_%H%M%S}.json")
        with open(self.path, "w", encoding="utf-8") as file:
            json.dump(self.day, file, indent=2, ensure_ascii=False)
        return self.path
