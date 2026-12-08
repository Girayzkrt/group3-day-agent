"""Runnable rehearsal agent for photos. Part A supplies the full day interviewer."""
import re
from dataclasses import dataclass, field

from .contracts import DaySnapshot, PhotoSeed, Reply, Turn


@dataclass
class Session:
    seeds: dict[str, PhotoSeed] = field(default_factory=dict)
    events: dict[str, dict] = field(default_factory=dict)
    asked: set[str] = field(default_factory=set)
    active: str | None = None
    last_answered: str | None = None


class PhotoAgent:
    def __init__(self):
        self.sessions = {}

    def on_photo(self, session_id, seed):
        state = self.sessions.setdefault(session_id, Session())
        if seed.photo_id in state.seeds:
            return Reply()
        state.seeds[seed.photo_id] = seed
        state.events[seed.photo_id] = {
            "event_type": "activity", "event_label": seed.event_label, "who": [],
            "what": list(seed.what), "where": list(seed.where), "when": [],
            "how_long": None, "with_what": [], "with_whom": [], "agent_turn": [], "human_turn": []}
        if state.active is None:
            return self._ask(state, seed)
        return Reply()

    @staticmethod
    def _ask(state, seed):
        state.asked.add(seed.photo_id)
        state.active = seed.photo_id
        return Reply(seed.question, seed.photo_id, seed.target_person_id)

    def on_turn(self, session_id, turn: Turn):
        state = self.sessions.setdefault(session_id, Session())
        if not state.seeds:
            return Reply("Which photo from your day would you like to start with?")
        seed = state.seeds.get(turn.photo_id)
        if seed is None:
            return Reply("Which photo are you thinking of?")
        correction = re.match(r"(actually\b|sorry\b|i meant\b|not\b)", turn.text, re.I)
        target = state.last_answered if correction and state.last_answered else seed.photo_id
        event = state.events[target]
        event["agent_turn"].append({"turn_id": 2 * turn.turn_id - 1, "utterance": turn.question})
        event["human_turn"].append({"turn_id": 2 * turn.turn_id, "utterance": turn.text})
        if turn.level == "low":
            return Reply("Could you repeat that last part?", seed.photo_id, seed.target_person_id)
        if turn.text.strip().lower().rstrip(".!") in {"finish", "that's all", "that is all"}:
            return Reply("Thanks for telling me about your day.", finished=True)
        # Deliberately narrow demonstration grammar, documented for hand-off to A.
        name = re.search(r"(?:name is|that(?:'s| is)|(?:she|he) is|i meant|it's|it was)\s+([A-Z][\w'-]*)", turn.text, re.I)
        if name and state.seeds[target].target_person_id:
            event["with_whom"] = [name.group(1).capitalize()]
        time = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", turn.text)
        if time:
            event["when"] = [time.group()]
        state.last_answered = target
        if correction and target != seed.photo_id:
            return Reply(seed.question, seed.photo_id, seed.target_person_id)
        for other in state.seeds.values():
            if other.photo_id not in state.asked:
                return self._ask(state, other)
        return Reply("When was that, or what else happened that day?", seed.photo_id, seed.target_person_id)

    def finalize(self, session_id):
        state = self.sessions.get(session_id, Session())
        mapping = {pid: f"event{i}" for i, pid in enumerate(state.seeds, 1)}
        day = {mapping[pid]: event for pid, event in state.events.items()}
        chains = {}
        people = {}
        for pid, event in state.events.items():
            for person in event["with_whom"]:
                seed = state.seeds[pid]
                people[seed.target_person_id] = person.casefold()
                description = next(p.description for p in seed.people if p.person_id == seed.target_person_id)
                entity = chains.setdefault(person.casefold(), {"entity_id": person.casefold(),
                    "name": person, "type": "person", "description": description,
                    "mentions": []})
                entity["mentions"].append({"event": mapping[pid], "field": "with_whom", "mention": person})
        day["coreference_chains"] = list(chains.values())
        return DaySnapshot(day, mapping, people)
