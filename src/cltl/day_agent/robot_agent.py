"""The DayAgent behind B's robot bridge (part_b): B calls on_photo / on_turn / finalize (part_b/contracts.py) for
one session; this class keeps one DayAgent per session and translates.

Start it from B's bridge with src on the path, e.g.
    $env:PYTHONPATH = "src"; python -m part_b robot --agent cltl.day_agent.robot_agent:RobotDayAgent --mode live

- A photo seed becomes a timeline event with source="photo" (agent.add_photo_events). It has no time yet, so the
  agent's top gap asks when it was. The first input of a session (photo or speech) gets the agent's opening.
- A speech turn goes to agent.respond(text, confidence) with B's confidence level (A4).
- finalize() returns the day as it is now, without ending the conversation or writing files.
- dump_state / restore_state let B resume a session after a restart without calling the LLM again.
"""

import os
import re
from dataclasses import dataclass, field

from cltl.day_agent.agent import DayAgent, LLMExtractor
from cltl.day_agent.output import to_course_day
from cltl.day_agent.timeline import Event

# The course's llama.cpp server (README of cltl/ma-communicative-robots); override with this environment variable
LLM_URL_ENV = "DAY_AGENT_LLM_URL"
DEFAULT_LLM_URL = "http://localhost:8080/v1"
# A shared server (e.g. the course's) may need a key and serve several models: set these to use it
LLM_KEY_ENV = "DAY_AGENT_LLM_API_KEY"
LLM_MODEL_ENV = "DAY_AGENT_LLM_MODEL"
# A live run ends when the agent has nothing left to ask or when the tester or operator says stop; these caps are only a
# safety net against a loop. The agent's own caps (MAX_ANSWERS 25, MAX_EVENTS 20) are for the simulated runs, where
# the simulated user never stops by itself; 20 events could end a 16-event persona day early after a few duplicates
LIVE_MAX_ANSWERS = 50
LIVE_MAX_EVENTS = 40
# The agent's name for the user until they say their name; not a narrator for the coreference chains
UNKNOWN_NAME = "the user"
# B's levels -> the confidence the agent understands; "unknown" means B could not score the transcript
CONFIDENCE_LEVELS = {"low", "medium", "high", "very_high"}
# What the VLM sees but is not part of the activity: furniture and the room itself. Dropped from a photo's what/where
VLM_CLUTTER = {"table", "tables", "chair", "chairs", "window", "windows", "cabinet", "cabinets", "wall", "walls", "floor",
               "ceiling", "shelf", "shelves", "curtain", "curtains", "lamp", "lamps", "light", "lights", "door",
               "doors", "counter", "countertop", "seat", "seats", "bench", "background"}
# A photo's where keeps at most this many settings, most specific first; the user's answer adds town and country
MAX_PHOTO_WHERE = 2

try:  # B's reply types, when the bridge is installed next to us
    from part_b.contracts import DaySnapshot, Reply
except ImportError:  # same fields, so this module and its tests also run without part_b
    @dataclass(frozen=True)
    class Reply:
        text: str = ""
        photo_id: str = None
        person_id: str = None
        finished: bool = False

    @dataclass(frozen=True)
    class DaySnapshot:
        day: dict
        photo_events: dict
        person_entities: dict = field(default_factory=dict)


def llm_extractor():
    from openai import OpenAI
    client = OpenAI(base_url=os.environ.get(LLM_URL_ENV, DEFAULT_LLM_URL),
                    api_key=os.environ.get(LLM_KEY_ENV) or "none")
    model = os.environ.get(LLM_MODEL_ENV) or client.models.list().data[0].id
    return LLMExtractor(client, model)


def with_article(question: str) -> str:
    """Adds "the" after "Who is" when no article follows: the bridge builds the question from the VLM's description
    of the person, which may lack one."""
    match = re.match(r"(Who is )(\w+)", question)
    if match and match.group(2).lower() not in ("the", "a", "an", "this", "that", "he", "she", "they"):
        return question[:match.end(1)] + "the " + question[match.end(1):]
    return question


def is_clutter(item: str) -> bool:
    words = item.lower().replace("-", " ").split()
    return bool(words) and words[-1] in VLM_CLUTTER


def event_from_seed(seed) -> Event:
    """A PhotoSeed (label, what, where, when from the VLM) as a timeline event, without furniture (VLM_CLUTTER). The
    people in the photo are only descriptions ("the person on the left"), so with_whom stays empty until the user
    names them; the VLM's question about one of them is kept for later (DayAgent.photo_questions)."""
    what = [item for item in seed.what if not is_clutter(item)]
    where = [item for item in seed.where if not is_clutter(item)][:MAX_PHOTO_WHERE]
    return Event(event_type="special", event_label=seed.event_label, what=what, where=where,
                 when=list(seed.when), source="photo")


class RobotDayAgent:
    def __init__(self, make_extractor=llm_extractor, output_folder=None, max_answers=LIVE_MAX_ANSWERS,
                 max_events=LIVE_MAX_EVENTS):
        self.make_extractor = make_extractor
        self.max_answers = max_answers
        self.max_events = max_events
        self.output_folder = output_folder
        self.agents = {}
        self.photo_ids = {}  # session -> {photo_id: timeline event id}

    def session(self, session_id) -> DayAgent:
        if session_id not in self.agents:
            self.agents[session_id] = DayAgent(self.make_extractor(), output_folder=self.output_folder,
                                                max_answers=self.max_answers, max_events=self.max_events)
            self.photo_ids[session_id] = {}
        return self.agents[session_id]

    def on_photo(self, session_id, seed):
        agent = self.session(session_id)
        photos = self.photo_ids[session_id]
        if seed.photo_id in photos:
            return Reply()
        event_id = photos[seed.photo_id] = agent.add_photo_events([event_from_seed(seed)])[0]
        if getattr(seed, "target_person_id", None) and getattr(seed, "question", ""):
            agent.photo_questions[event_id] = with_article(seed.question)
        if agent.turn_id == 0:  # the first input opens the conversation
            return Reply(agent.start())
        return Reply()

    def on_turn(self, session_id, turn):
        agent = self.session(session_id)
        if agent.done:
            return Reply(finished=True)
        if agent.turn_id == 0:
            return Reply(agent.start())
        confidence = turn.level if turn.level in CONFIDENCE_LEVELS else None
        text = agent.respond(turn.text, confidence=confidence)
        return Reply(text, finished=agent.done)

    # B's snapshot hooks: on a bridge restart B restores this state instead of replaying the inputs, which would
    # call the LLM again and could rebuild a different (or, if the LLM is down, empty) timeline
    def dump_state(self, session_id):
        agent = self.session(session_id)
        return {"agent": agent.to_state(), "photo_ids": dict(self.photo_ids[session_id])}

    def restore_state(self, session_id, value):
        self.agents.pop(session_id, None)
        agent = self.session(session_id)
        if value:
            agent.load_state(value["agent"])
            self.photo_ids[session_id] = dict(value["photo_ids"])

    def finalize(self, session_id):
        agent = self.session(session_id)
        order = {event_id: f"event{n}" for n, (event_id, _) in enumerate(agent.timeline.sorted_events(), start=1)}
        # C's course format with coreference_chains (output.py, coref.py). renumber=False: the keys stay in the
        # timeline order of `order`, which photo_events refers to
        narrator = "" if agent.name == UNKNOWN_NAME else agent.name
        day = to_course_day(agent.day, narrator=narrator, home=agent.home, renumber=False)
        photo_events = {photo_id: order[event_id] for photo_id, event_id in self.photo_ids[session_id].items()
                        if event_id in order}
        return DaySnapshot(day, photo_events, {})
