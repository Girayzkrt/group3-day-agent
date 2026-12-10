"""The timeline of one day: events in time order, with merging of new information into events we already have (A1).

Pure Python: no event bus, no LLM. The agent extracts candidate events from an answer and sends each one through
Timeline.add_or_merge. A candidate that matches an existing event (similar label, close in time, same type) only fills
the roles that are still empty. A candidate without a match becomes a new event.

The time logic follows the course scorer (cltl/ma-communicative-robots, src/cltl/task_evaluation/day_evaluation.py):
the same STOPWORDS and PART_OF_DAY_HOURS, copied here because we may not import or change the scorer.
"""

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

# ---------------------------------------------------------------------------------------------------------------------
# Thresholds and weights (tune these, do not inline numbers below)
# ---------------------------------------------------------------------------------------------------------------------

# Merge a candidate into the best matching event if score >= MERGE_THRESHOLD (same value as the scorer's EVENT_THRESHOLD)
MERGE_THRESHOLD = 0.55
LABEL_WEIGHT = 0.6
TIME_WEIGHT = 0.4
# Two exact times this far apart (minutes between the intervals) have time similarity 0
TIME_FALLOFF_MIN = 60
# Time similarity of an exact time inside a part of the day, or of two overlapping parts of the day
PART_OF_DAY_SIMILARITY = 0.5
# Time similarity when one of the two events has no time at all
UNKNOWN_TIME_SIMILARITY = 0.5
# If both events have a time and their time similarity is at or below this value, never merge, however similar the
# labels are. Without this veto, an identical label alone (0.6 x 1.0) passes the threshold: "coffee" at 09:00 and
# "coffee" at 15:00 would become one event.
TIME_VETO = 0.0
# Two events with DIFFERENT labels and exact start times further apart than this are different events, however much
# the labels overlap: "shift" at 06:45 and "shift handover" at 07:15 (found in a simulated run, see design notes).
# A follow-up about the same event either reuses its label (the extractor is told to) or has the same start.
SAME_START_TOLERANCE_MIN = 10
# A photo event and a told event that both have an exact time and start at most this far apart are the same activity,
# even when their labels share no word: the photo of "drinking coffee" at 08:45 and the told "breakfast" at 08:45
PHOTO_SAME_TIME_MIN = 15
# Event types that count as "not sure yet" when they come from a photo: such a seed may merge with any type
UNCERTAIN_TYPES = {"", "special", "other", "unknown"}

# From the course scorer (day_evaluation.py), do not change
STOPWORDS = {"a", "an", "the", "of", "in", "at", "on", "to", "from", "with", "and", "for", "by",
             "his", "her", "their", "my", "its", "our", "your", "o'clock"}
PART_OF_DAY_HOURS = {"night": (0, 5), "morning": (5, 12), "midday": (12, 13), "afternoon": (12, 18),
                     "evening": (18, 24)}

LIST_ROLES = ["who", "what", "with_what", "with_whom", "where", "when"]
SCALAR_ROLES = ["event_type", "event_label", "description", "how_long"]
SOURCES = ("conversation", "photo")


# ---------------------------------------------------------------------------------------------------------------------
# Parsing times
# ---------------------------------------------------------------------------------------------------------------------

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20, "twenty five": 25}
_NUM = r"(\d{1,2}|" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")"


def _number(text):
    return int(text) if text.isdigit() else NUMBER_WORDS[text]


def _apply_meridiem(hour, meridiem):
    if meridiem and meridiem.startswith("p") and hour < 12:
        return hour + 12
    if meridiem and meridiem.startswith("a") and hour == 12:
        return 0
    return hour


def parse_clock(value: str) -> Optional[int]:
    """Minutes since midnight for an exact time such as '07:30', '7.30 pm', '7 pm', 'half past seven',
    'quarter to eight', 'ten past nine', "seven o'clock", 'noon'. None if the value is not an exact time."""
    text = re.sub(r"\s+", " ", str(value).lower()).strip(" .,;:!?")
    text = text.replace("a.m.", "am").replace("p.m.", "pm")
    if text in ("noon", "twelve noon"):
        return 12 * 60
    if text == "midnight":
        return 0
    match = re.fullmatch(r"(\d{1,2})[:.](\d{2})\s*(am|pm)?", text)
    if match:
        hour, minute = _apply_meridiem(int(match.group(1)), match.group(3)), int(match.group(2))
        return hour * 60 + minute if hour < 24 and minute < 60 else None
    match = re.fullmatch(_NUM + r"(?: o'clock)?\s*(am|pm)?", text)
    if match and (match.group(2) or "o'clock" in text or not match.group(1).isdigit()):
        hour = _apply_meridiem(_number(match.group(1)), match.group(2))
        return hour * 60 if hour < 24 else None
    match = re.fullmatch(r"(half|quarter|" + _NUM[1:-1] + r") (past|to) " + _NUM + r"\s*(am|pm)?", text)
    if match:
        minutes = {"half": 30, "quarter": 15}.get(match.group(1)) or _number(match.group(1))
        hour = _apply_meridiem(_number(match.group(3)), match.group(4))
        total = hour * 60 + (minutes if match.group(2) == "past" else -minutes)
        return total % (24 * 60)
    return None


def part_of_day(value: str) -> Optional[str]:
    """The part of the day named in a value such as 'morning' or 'early in the morning', or None."""
    words = set(re.findall(r"[a-z]+", str(value).lower()))
    for part in PART_OF_DAY_HOURS:
        if part in words:
            return part
    return None


def when_specificity(value: str) -> int:
    """Lower is more specific: 0 HH:MM, 1 another exact time, 2 a phrase, 3 a bare part of the day."""
    text = str(value).strip().lower()
    if re.fullmatch(r"\d{1,2}[:.]\d{2}", text):
        return 0
    if parse_clock(text) is not None:
        return 1
    if text in PART_OF_DAY_HOURS:
        return 3
    return 2


def parse_when(when: list) -> tuple[Optional[int], Optional[int], bool]:
    """(start, end, exact) in minutes since midnight. The first exact time in `when` gives an exact start (end unknown
    here). Without one, the first part of the day gives its range from PART_OF_DAY_HOURS. A morning-type hour
    without am/pm is moved to the afternoon or evening if `when` also names that part of the day."""
    parts = [p for p in (part_of_day(v) for v in when) if p]
    for value in when:
        minutes = parse_clock(value)
        if minutes is not None:
            if minutes < 12 * 60 and not re.search(r"am|a\.m\.", str(value).lower()):
                if any(p in ("afternoon", "evening") for p in parts) and minutes + 12 * 60 < 24 * 60:
                    minutes += 12 * 60
            return minutes, None, True
    if parts:
        start, end = PART_OF_DAY_HOURS[parts[0]]
        return start * 60, end * 60, False
    return None, None, False


# ---------------------------------------------------------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class Event:
    """One event with the course fields. start_min/end_min/time_exact are derived from `when` and `how_long`."""
    event_type: str = ""
    event_label: str = ""
    who: list = field(default_factory=list)
    what: list = field(default_factory=list)
    where: list = field(default_factory=list)
    when: list = field(default_factory=list)
    how_long: Optional[int] = None
    with_what: list = field(default_factory=list)
    with_whom: list = field(default_factory=list)
    description: str = ""
    human_turn: list = field(default_factory=list)
    # the agent's questions this event answers, as in the course DayInterviewer: human_turn[i] answers agent_turn[i]
    agent_turn: list = field(default_factory=list)
    source: str = "conversation"
    start_min: Optional[int] = None
    end_min: Optional[int] = None
    time_exact: bool = False

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, not {self.source!r}")
        self.refresh_time()

    def refresh_time(self):
        """Recompute start_min/end_min from when and how_long. For an exact time, end = start + how_long when both
        are known. For a part of the day, the range of that part."""
        start, end, exact = parse_when(self.when)
        if exact and isinstance(self.how_long, int):
            end = start + self.how_long
        self.start_min, self.end_min, self.time_exact = start, end, exact

    @property
    def has_time(self) -> bool:
        return self.start_min is not None

    @property
    def uncertain_type(self) -> bool:
        return self.source == "photo" and self.event_type in UNCERTAIN_TYPES

    @classmethod
    def from_dict(cls, data: dict, source: str = "conversation") -> "Event":
        """An event from a course-format dict (e.g. an example day event or LLM slots in that shape)."""
        how_long = data.get("how_long")
        kwargs = {role: list(data.get(role) or []) for role in LIST_ROLES}
        kwargs.update(event_type=data.get("event_type") or "", event_label=data.get("event_label") or "",
                      description=data.get("description") or "",
                      how_long=how_long if isinstance(how_long, int) and how_long > 0 else None,
                      human_turn=list(data.get("human_turn") or []), agent_turn=list(data.get("agent_turn") or []),
                      source=data.get("source", source))
        return cls(**kwargs)

    def to_course_dict(self) -> dict:
        """The event in the course format, fields in the order of the example days."""
        return {"event_type": self.event_type, "event_label": self.event_label, "who": list(self.who),
                "what": list(self.what), "description": self.description, "human_turn": list(self.human_turn),
                "agent_turn": list(self.agent_turn), "where": list(self.where), "when": list(self.when),
                "how_long": self.how_long,
                "with_what": list(self.with_what), "with_whom": list(self.with_whom)}


# ---------------------------------------------------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------------------------------------------------

def get_words(text: str) -> set:
    """Words of a label without stopwords, as in the scorer."""
    text = re.sub(r"\s+", " ", str(text).lower()).strip(" .,;:!?")
    words = {re.sub(r"^0(\d:)", r"\1", word) for word in re.findall(r"[a-z0-9:']+", text)}
    return words - STOPWORDS


def jaccard_label_similarity(a: Event, b: Event) -> float:
    """Word-level Jaccard of the two event labels (kept for comparison; not the default)."""
    words_a, words_b = get_words(a.event_label), get_words(b.event_label)
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def overlap_label_similarity(a: Event, b: Event) -> float:
    """Shared words of the two labels divided by the words of the shorter label (overlap coefficient), so that a
    label with extra detail still matches: 'breakfast' vs 'breakfast with muesli' = 1.0. The event type is not part
    of it, because types_compatible already requires the same type. This is the default; replace it via
    Timeline(label_similarity=...) to add synonyms or lemmas."""
    words_a, words_b = get_words(a.event_label), get_words(b.event_label)
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / min(len(words_a), len(words_b))


def time_similarity(a: Event, b: Event) -> float:
    """1.0 if the exact intervals overlap, falling linearly to 0 at TIME_FALLOFF_MIN apart. An exact time inside a
    part of the day, or two overlapping parts of the day: PART_OF_DAY_SIMILARITY (0 if they do not fit). One event
    without any time: UNKNOWN_TIME_SIMILARITY."""
    if not a.has_time or not b.has_time:
        return UNKNOWN_TIME_SIMILARITY
    a_end = a.end_min if a.end_min is not None else a.start_min
    b_end = b.end_min if b.end_min is not None else b.start_min
    if a.time_exact and b.time_exact:
        distance = max(0, b.start_min - a_end, a.start_min - b_end)
        return max(0.0, 1 - distance / TIME_FALLOFF_MIN)
    if a.time_exact or b.time_exact:
        exact, ranged = (a, b) if a.time_exact else (b, a)
        inside = ranged.start_min <= exact.start_min < ranged.end_min
        return PART_OF_DAY_SIMILARITY if inside else 0.0
    overlap = min(a_end, b_end) > max(a.start_min, b.start_min)
    return PART_OF_DAY_SIMILARITY if overlap else 0.0


def types_compatible(a: Event, b: Event) -> bool:
    return a.event_type == b.event_type or a.uncertain_type or b.uncertain_type


# ---------------------------------------------------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------------------------------------------------

def merge_ordered(existing: list, new: list) -> list:
    """Add the values of `new` that are not in `existing`, keeping both lists' most-specific-first order: a new value
    goes right before the first existing value that comes after it in `new`, otherwise at the end."""
    result = list(existing)
    for i, value in enumerate(new):
        if value in result:
            continue
        later = [v for v in new[i + 1:] if v in result]
        position = result.index(later[0]) if later else len(result)
        result.insert(position, value)
    return result


def add_turns(target: Event, candidate: Event):
    """Add the candidate's human and agent turns that the target does not have yet (by turn_id)."""
    for role in ("human_turn", "agent_turn"):
        turns = getattr(target, role)
        seen = {turn.get("turn_id") for turn in turns}
        turns.extend(t for t in getattr(candidate, role) if t.get("turn_id") not in seen)


def merge_into(target: Event, candidate: Event):
    """Fill the empty roles of target from candidate. Never overwrites a filled value (corrections are A4).
    List roles get the values they do not have yet; where/when keep most specific first."""
    for role in LIST_ROLES:
        merged = merge_ordered(getattr(target, role), getattr(candidate, role))
        if role == "when":
            merged = sorted(merged, key=when_specificity)  # stable: equal ranks keep their order
        setattr(target, role, merged)
    for role in ("event_label", "description"):
        if not getattr(target, role):
            setattr(target, role, getattr(candidate, role))
    if target.how_long is None:
        target.how_long = candidate.how_long
    # an uncertain photo type gives way to the type from the conversation
    if target.uncertain_type and not candidate.uncertain_type and candidate.event_type:
        target.event_type = candidate.event_type
    add_turns(target, candidate)
    target.refresh_time()


# ---------------------------------------------------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------------------------------------------------

class Timeline:
    def __init__(self, label_similarity: Callable[[Event, Event], float] = overlap_label_similarity):
        self.events: dict[str, Event] = {}
        self.label_similarity = label_similarity
        self._next_id = 1

    def score(self, existing: Event, candidate: Event) -> Optional[float]:
        """The merge score of two events, or None if they may not merge (different types, or times that clash)."""
        same_label = get_words(existing.event_label) == get_words(candidate.event_label)
        # A6: the LLM does not always give the same type to the same activity ("breakfast" as meal and as
        # personal_care), so an identical label may merge across types; the time checks below still apply
        if not types_compatible(existing, candidate) and not same_label:
            return None
        time_sim = time_similarity(existing, candidate)
        if existing.has_time and candidate.has_time and time_sim <= TIME_VETO:
            return None
        if (PHOTO_SAME_TIME_MIN and "photo" in (existing.source, candidate.source)
                and existing.time_exact and candidate.time_exact
                and abs(existing.start_min - candidate.start_min) <= PHOTO_SAME_TIME_MIN):
            # the photo and the told activity at the same time are one event, whatever their labels
            return max(LABEL_WEIGHT * self.label_similarity(existing, candidate) + TIME_WEIGHT * time_sim,
                       MERGE_THRESHOLD)
        if (existing.time_exact and candidate.time_exact
                and not same_label
                and abs(existing.start_min - candidate.start_min) > SAME_START_TOLERANCE_MIN):
            return None
        return LABEL_WEIGHT * self.label_similarity(existing, candidate) + TIME_WEIGHT * time_sim

    def best_match(self, candidate: Event) -> tuple[Optional[str], float]:
        best_id, best_score = None, 0.0
        for event_id, event in self.events.items():
            score = self.score(event, candidate)
            if score is not None and score > best_score:
                best_id, best_score = event_id, score
        return best_id, best_score

    def add_or_merge(self, candidate: Event) -> tuple[str, bool]:
        """Merge candidate into the best matching event if its score >= MERGE_THRESHOLD, else add it.
        Returns (event_id, merged)."""
        best_id, best_score = self.best_match(candidate)
        if best_id is not None and best_score >= MERGE_THRESHOLD:
            merge_into(self.events[best_id], candidate)
            return best_id, True
        return self.add(candidate), False

    def add(self, event: Event) -> str:
        """Add an event without trying to merge it. Returns its id."""
        event_id = f"e{self._next_id}"
        self._next_id += 1
        self.events[event_id] = event
        return event_id

    def correct(self, event_id: str, candidate: Event, roles) -> list:
        """Overwrite `roles` of an event with the candidate's values, where the candidate has them (A4: the user
        corrected what the agent repeated). The only place where a filled value is replaced. Returns the roles
        that changed."""
        target = self.events[event_id]
        changed = []
        for role in roles:
            value = getattr(candidate, role)
            if value and value != getattr(target, role):
                setattr(target, role, list(value) if isinstance(value, list) else value)
                changed.append(role)
        add_turns(target, candidate)
        target.refresh_time()
        return changed

    def sorted_events(self) -> list[tuple[str, Event]]:
        """(event_id, event) in time order; events without a time last, in the order they were added."""
        timed = [(i, e) for i, e in self.events.items() if e.has_time]
        untimed = [(i, e) for i, e in self.events.items() if not e.has_time]
        return sorted(timed, key=lambda item: item[1].start_min) + untimed

    def to_course_json(self) -> dict:
        """{'event1': {...}, 'event2': {...}} in time order. Coreference chains are added by C (coref.py)."""
        return {f"event{n}": event.to_course_dict() for n, (_, event) in enumerate(self.sorted_events(), start=1)}

    def __len__(self):
        return len(self.events)
