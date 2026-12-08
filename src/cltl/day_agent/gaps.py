"""What the agent still has to ask about (A2): find the gaps in the timeline and rank them.

Four kinds of gap:
- no_when:       an event without any time.
- empty_stretch: 60 minutes or more between two exactly timed events with nothing in it.
- vague_when:    an event with only a part of the day ("morning"), no clock time.
- missing_role:  a role that matters for the event's type is empty (e.g. what was eaten at a meal).

rank_gaps() orders them by priority, group_top_question() bundles the top gap with up to 2 similar gaps so one
question covers several events, and question_for() turns that bundle into a question. Missing roles are asked with
wording per group of event types (A3, ROLE_QUESTIONS), e.g. "Who did you have lunch with?" for a meal.
"""

from dataclasses import dataclass, field
from typing import Optional

from cltl.day_agent.timeline import Event, Timeline

# ---------------------------------------------------------------------------------------------------------------------
# Thresholds and weights (tune these against the eval scores, do not inline numbers below)
# ---------------------------------------------------------------------------------------------------------------------

# A stretch between two timed events this long or longer, with nothing in it, is a gap
MIN_STRETCH_MIN = 60
# An event without how_long is taken to last this long when looking for empty stretches (median of the 100 gold events)
DEFAULT_DURATION_MIN = 30
# Priority = KIND_WEIGHTS[kind] + a bonus below TIER_BONUS_MAX, so a kind never overtakes a higher kind
KIND_WEIGHTS = {"no_when": 4.0, "empty_stretch": 3.0, "vague_when": 2.0, "missing_role": 1.0}
TIER_BONUS_MAX = 0.99
# An empty stretch gets the full bonus at this length; longer stretches rank higher, up to this cap
STRETCH_BONUS_FULL_MIN = 6 * 60
# One question covers at most this many gaps (= events)
MAX_GAPS_PER_QUESTION = 3
# Only these kinds are bundled; an empty stretch is always asked on its own
GROUPABLE_KINDS = {"no_when", "vague_when", "missing_role"}

# Roles to ask about per group of event types, in the order a person expects them (the first one ranks highest).
# A3: a role is in the list when it is filled in at least 60% of the gold events of that group (100 events in the 5
# example days); `where` and `how_long` are filled in all of them but are mostly given without asking, so they come
# last (how_long only for sport, other durations come from the empty-stretch question).
GROUP_ROLES = {
    "meal": ["what", "with_whom", "with_what", "where"],
    "travel": ["with_what", "where"],
    "work_study": ["what", "with_whom", "with_what", "where"],
    "sport": ["with_what", "where", "how_long"],
    "social": ["with_whom", "what", "with_what", "where"],
    "activity": ["what", "with_what", "where"],
    "personal_care": ["with_what", "where"],
}
# Every event type in the 5 example days -> its group. Unknown types fall back to DEFAULT_GROUP.
TYPE_GROUPS = {
    "meal": "meal",
    "travel": "travel",
    "work": "work_study", "study": "work_study",
    "sport": "sport",
    "communication": "social", "social": "social", "family": "social", "special": "social",
    "leisure": "activity", "hobby": "activity", "household": "activity", "shopping": "activity",
    "pet_care": "activity", "health": "activity",
    "personal_care": "personal_care",
}
DEFAULT_GROUP = "activity"


@dataclass
class Gap:
    kind: str
    event_ids: list = field(default_factory=list)
    role: Optional[str] = None
    priority: float = 0.0
    start_min: Optional[int] = None
    end_min: Optional[int] = None
    # empty_stretch only: the event before the stretch has no how_long, so it may really fill the stretch
    duration_assumed: bool = False
    # missing_role only: the group of the event's type, which picks the wording of the question
    group: Optional[str] = None


def group_of(event_type: str) -> str:
    return TYPE_GROUPS.get(event_type, DEFAULT_GROUP)


def required_roles(event_type: str) -> list:
    return GROUP_ROLES[group_of(event_type)]


def is_empty(event: Event, role: str) -> bool:
    value = getattr(event, role)
    return value is None or value == [] or value == ""


# ---------------------------------------------------------------------------------------------------------------------
# Finding gaps
# ---------------------------------------------------------------------------------------------------------------------

def find_time_gaps(timeline: Timeline) -> list:
    gaps = []
    for event_id, event in timeline.events.items():
        if not event.has_time:
            gaps.append(Gap("no_when", [event_id], "when", KIND_WEIGHTS["no_when"]))
        elif not event.time_exact:
            gaps.append(Gap("vague_when", [event_id], "when", KIND_WEIGHTS["vague_when"],
                            event.start_min, event.end_min))
    return gaps


def find_empty_stretches(timeline: Timeline) -> list:
    """Stretches of MIN_STRETCH_MIN or more between the first and the last exactly timed event that no event covers.
    An event covers start..end; without how_long it is taken to last DEFAULT_DURATION_MIN. Parts of the day are not
    used: 'afternoon' would cover 6 hours and hide every gap in it."""
    timed = sorted(((i, e) for i, e in timeline.events.items() if e.time_exact), key=lambda item: item[1].start_min)
    gaps = []
    if not timed:
        return gaps

    def coverage_end(event):
        return event.end_min if event.end_min is not None else event.start_min + DEFAULT_DURATION_MIN

    covered_id, first = timed[0]
    covered_until = coverage_end(first)
    for event_id, event in timed[1:]:
        length = event.start_min - covered_until
        if length >= MIN_STRETCH_MIN:
            bonus = TIER_BONUS_MAX * min(length / STRETCH_BONUS_FULL_MIN, 1.0)
            gaps.append(Gap("empty_stretch", [covered_id, event_id], None, KIND_WEIGHTS["empty_stretch"] + bonus,
                            covered_until, event.start_min,
                            duration_assumed=timeline.events[covered_id].how_long is None))
        end = coverage_end(event)
        if end >= covered_until:
            covered_id, covered_until = event_id, end
    return gaps


def find_missing_roles(timeline: Timeline) -> list:
    gaps = []
    for event_id, event in timeline.events.items():
        roles = required_roles(event.event_type)
        for rank, role in enumerate(roles):
            if is_empty(event, role):
                bonus = TIER_BONUS_MAX * (len(roles) - rank) / len(roles)
                gaps.append(Gap("missing_role", [event_id], role, KIND_WEIGHTS["missing_role"] + bonus,
                                group=group_of(event.event_type)))
    return gaps


def rank_gaps(timeline: Timeline) -> list:
    """All gaps, highest priority first. Ties keep the order the events were added (Python's sort is stable)."""
    gaps = find_time_gaps(timeline) + find_empty_stretches(timeline) + find_missing_roles(timeline)
    return sorted(gaps, key=lambda gap: -gap.priority)


# ---------------------------------------------------------------------------------------------------------------------
# One question for several gaps
# ---------------------------------------------------------------------------------------------------------------------

def group_top_question(gaps: list) -> list:
    """The top gap plus up to MAX_GAPS_PER_QUESTION - 1 more gaps of the same kind and role on other events,
    e.g. 'When did you have breakfast, go to the gym and call your mum?'. Empty stretches are asked alone."""
    if not gaps:
        return []
    top = gaps[0]
    if top.kind not in GROUPABLE_KINDS:
        return [top]
    group, seen = [top], set(top.event_ids)
    for gap in gaps[1:]:
        if len(group) >= MAX_GAPS_PER_QUESTION:
            break
        if (gap.kind == top.kind and gap.role == top.role and not seen & set(gap.event_ids)
                and (top.kind != "missing_role" or gap.group == top.group)):
            group.append(gap)
            seen.update(gap.event_ids)
    return group


def format_minutes(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def join_words(items: list) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# A3: the question for a missing role, per group of event types. The examples in a question are taken from the gold
# days, because a person names the things we offer as examples more readily ("a plate, a bowl or a mug").
# Labels are noun phrases ("lunch", "cycling to university"), so every question works with "{labels}".
ROLE_QUESTIONS = {
    "meal": {
        "what": "What did you eat and drink for {labels}?",
        "with_whom": "Who did you have {labels} with, or were you alone?",
        "with_what": "Did you use anything for {labels}, like a plate, a bowl, a mug or a lunch box?",
        "where": "Where did you have {labels}?",
    },
    "travel": {
        "with_what": "For {labels}, did you go on foot, by bike, by car or by public transport, and did you take "
                     "anything along?",
        "where": "Where did you go for {labels}?",
    },
    "work_study": {
        "what": "What did you work on during {labels}?",
        "with_whom": "Who did you work with during {labels}, or were you alone?",
        "with_what": "What did you use during {labels}, like a laptop, a notebook or other tools?",
        "where": "Where was {labels}?",
    },
    "sport": {
        "with_what": "What did you use for {labels}, like a bike, shoes or a sports watch?",
        "where": "Where did you do {labels}?",
        "how_long": "How long did {labels} take?",
    },
    "social": {
        "with_whom": "Who were you with during {labels}?",
        "what": "What did you talk about or have during {labels}?",
        "with_what": "Did you use anything for {labels}, like your phone?",
        "where": "Where was {labels}?",
    },
    "activity": {
        "what": "What exactly did you do or get during {labels}?",
        "with_what": "What did you use for {labels}?",
        "where": "Where was {labels}?",
    },
    "personal_care": {
        "with_what": "Did you use anything for {labels}, like an alarm, a towel or a toothbrush?",
        "where": "Where was {labels}?",
    },
}
# Used when a role is not in ROLE_QUESTIONS for the group
ROLE_TEMPLATES = {
    "what": "What did you have or do during {labels}?",
    "with_what": "What did you use for {labels}?",
    "with_whom": "Who was with you during {labels}?",
    "where": "Where was {labels}?",
    "how_long": "How long did {labels} take?",
}


def role_question(role: str, group: str, labels: str) -> str:
    template = ROLE_QUESTIONS.get(group, {}).get(role) or ROLE_TEMPLATES.get(role, "Can you tell me more about {labels}?")
    return template.format(labels=labels)


def question_for(gaps: list, timeline: Timeline) -> str:
    """The question for a group of gaps from group_top_question."""
    if not gaps:
        return "Is there anything else you did today?"
    top = gaps[0]
    if top.kind == "empty_stretch":
        until = format_minutes(top.end_min)
        if top.duration_assumed:
            # one question that gets either the duration of the event before, or what happened in between
            before = timeline.events[top.event_ids[0]].event_label or "that"
            return f"Did {before} go on until {until}, or did you do something else in between?"
        return f"What did you do between {format_minutes(top.start_min)} and {until}?"
    labels = join_words([timeline.events[gap.event_ids[0]].event_label or "that" for gap in gaps])
    if top.kind == "no_when":
        return f"What time was {labels}?"
    if top.kind == "vague_when":
        return f"Do you remember what time {labels} {'was' if len(gaps) == 1 else 'were'}?"
    return role_question(top.role, top.group, labels)
