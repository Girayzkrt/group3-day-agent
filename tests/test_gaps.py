from cltl.day_agent.gaps import (GROUP_ROLES, MAX_GAPS_PER_QUESTION, ROLE_QUESTIONS, TYPE_GROUPS, group_top_question,
                                 question_for,
                                 rank_gaps)
from cltl.day_agent.timeline import Event, Timeline


def make_timeline(*events):
    timeline = Timeline()
    ids = [timeline.add(event) for event in events]
    return timeline, ids


def full(event_type, label, when, how_long=30, **roles):
    """An event with every role the gap finder may ask about already filled."""
    filled = {"what": ["x"], "with_what": ["x"], "with_whom": ["x"], "where": ["x"]}
    filled.update(roles)
    return Event(event_type=event_type, event_label=label, when=when, how_long=how_long, **filled)


# ---------------------------------------------------------------- finding gaps

def test_every_example_day_type_has_a_group(example_day):
    for key, event in example_day.items():
        if key.startswith("event"):
            assert event["event_type"] in TYPE_GROUPS
    assert set(TYPE_GROUPS.values()) <= set(GROUP_ROLES)


def test_no_when_gap():
    timeline, (a, b) = make_timeline(full("meal", "breakfast", ["08:00"]), full("sport", "gym", []))
    gaps = rank_gaps(timeline)
    assert [(g.kind, g.event_ids) for g in gaps] == [("no_when", [b])]


def test_empty_stretch_uses_end_time():
    timeline, ids = make_timeline(full("work", "meeting", ["09:00"], how_long=120),  # until 11:00
                                  full("meal", "lunch", ["11:30"]),                    # 30 min later: no gap
                                  full("work", "call", ["13:00"]))                     # 12:00-13:00: gap
    stretches = [g for g in rank_gaps(timeline) if g.kind == "empty_stretch"]
    assert [(g.start_min, g.end_min) for g in stretches] == [(12 * 60, 13 * 60)]


def test_long_event_covers_shorter_ones_inside_it():
    timeline, _ = make_timeline(full("work", "shift", ["07:00"], how_long=480),  # until 15:00
                                full("meal", "lunch", ["12:00"], how_long=30),
                                full("travel", "cycling home", ["15:10"]))
    assert not [g for g in rank_gaps(timeline) if g.kind == "empty_stretch"]


def test_part_of_day_is_vague_not_missing_and_does_not_hide_a_stretch():
    timeline, ids = make_timeline(full("meal", "breakfast", ["08:00"]), full("leisure", "reading", ["afternoon"]),
                                  full("meal", "dinner", ["19:00"]))
    kinds = [(g.kind, g.event_ids) for g in rank_gaps(timeline)]
    assert ("vague_when", [ids[1]]) in kinds
    assert ("no_when", [ids[1]]) not in kinds
    assert any(kind == "empty_stretch" for kind, _ in kinds)


def test_missing_roles_per_type():
    timeline, (meal,) = make_timeline(Event(event_type="meal", event_label="lunch", when=["12:30"]))
    roles = [g.role for g in rank_gaps(timeline) if g.kind == "missing_role"]
    assert roles == ["what", "with_whom", "with_what", "where"]  # in the order of GROUP_ROLES["meal"]


# ---------------------------------------------------------------- ranking

def test_priority_order_no_when_then_stretch_then_vague_then_role():
    timeline, _ = make_timeline(full("meal", "breakfast", ["08:00"]),
                                Event(event_type="meal", event_label="lunch", when=["afternoon"]),
                                full("meal", "dinner", ["19:00"]),
                                full("sport", "gym", []))
    kinds = [g.kind for g in rank_gaps(timeline)]
    assert kinds == sorted(kinds, key=["no_when", "empty_stretch", "vague_when", "missing_role"].index)
    assert kinds[0] == "no_when" and "missing_role" in kinds


def test_longer_stretch_ranks_higher():
    timeline, _ = make_timeline(full("meal", "a", ["08:00"]), full("meal", "b", ["09:30"]),
                                full("meal", "c", ["14:00"]))
    stretches = [g for g in rank_gaps(timeline) if g.kind == "empty_stretch"]
    assert [g.end_min - g.start_min for g in stretches] == [240, 60]  # events last 30 min


def test_gold_day_with_holes(example_day):
    """Remove `when` from 3 events and delete the events that start between 13:00 and 15:00: the 3 no_when gaps
    come first and an empty stretch is found in the afternoon."""
    events = [Event.from_dict(e) for key, e in example_day.items() if key.startswith("event")]
    events = [e for e in events if not (13 * 60 <= e.start_min < 15 * 60)]
    timeline = Timeline()
    ids = [timeline.add(e) for e in events]
    unknown = ids[1:4]
    for event_id in unknown:
        timeline.events[event_id].when = []
        timeline.events[event_id].refresh_time()
    gaps = rank_gaps(timeline)
    assert [g.kind for g in gaps[:3]] == ["no_when"] * 3
    assert sorted(g.event_ids[0] for g in gaps[:3]) == sorted(unknown)
    stretches = [g for g in gaps if g.kind == "empty_stretch"]
    assert any(g.start_min < 15 * 60 and g.end_min > 13 * 60 for g in stretches)


# ---------------------------------------------------------------- one question for several gaps

def test_group_bundles_same_kind_and_role_up_to_three():
    timeline, ids = make_timeline(*[full("meal", f"meal {n}", []) for n in range(5)])
    group = group_top_question(rank_gaps(timeline))
    assert len(group) == MAX_GAPS_PER_QUESTION
    assert {g.kind for g in group} == {"no_when"}
    assert [g.event_ids[0] for g in group] == ids[:3]


def test_group_never_more_than_three_events(example_day):
    timeline = Timeline()
    for key, event in example_day.items():
        if key.startswith("event"):
            timeline.add(Event.from_dict({**event, "when": [], "what": [], "with_whom": []}))
    gaps = rank_gaps(timeline)
    while gaps:
        group = group_top_question(gaps)
        assert 1 <= len(group) <= MAX_GAPS_PER_QUESTION
        assert len({event_id for g in group for event_id in g.event_ids}) <= MAX_GAPS_PER_QUESTION
        gaps = [g for g in gaps if g not in group]


def test_empty_stretch_is_asked_alone():
    timeline, _ = make_timeline(full("meal", "a", ["08:00"]), full("meal", "b", ["10:00"]),
                                full("meal", "c", ["13:00"]))
    group = group_top_question(rank_gaps(timeline))
    assert len(group) == 1 and group[0].kind == "empty_stretch"


def test_questions():
    timeline, _ = make_timeline(full("meal", "breakfast", []), full("sport", "the gym", []),
                                full("communication", "calling mum", []))
    assert question_for(group_top_question(rank_gaps(timeline)), timeline) == \
        "What time was breakfast, the gym and calling mum?"
    timeline, _ = make_timeline(full("meal", "a", ["08:00"]), full("meal", "b", ["10:30"]))
    assert question_for(group_top_question(rank_gaps(timeline)), timeline) == \
        "What did you do between 08:30 and 10:30?"
    timeline, _ = make_timeline(Event(event_type="meal", event_label="lunch", when=["12:30"], with_what=["fork"]))
    assert question_for(group_top_question(rank_gaps(timeline)), timeline) == "What did you eat and drink for lunch?"


# ---------------------------------------------------------------- events without a duration

def test_event_without_duration_is_taken_to_last_the_default():
    # 09:00 + 30 min default = 09:30, so 10:15 leaves only 45 minutes: no stretch
    timeline, _ = make_timeline(full("study", "lecture", ["09:00"], how_long=None), full("meal", "coffee", ["10:15"]))
    assert not [g for g in rank_gaps(timeline) if g.kind == "empty_stretch"]


def test_stretch_after_event_without_duration_asks_if_it_went_on():
    timeline, _ = make_timeline(full("study", "the lecture", ["09:00"], how_long=None),
                                full("work", "the meeting", ["11:10"]))
    group = group_top_question(rank_gaps(timeline))
    assert group[0].kind == "empty_stretch" and group[0].duration_assumed
    assert (group[0].start_min, group[0].end_min) == (9 * 60 + 30, 11 * 60 + 10)
    assert question_for(group, timeline) == \
        "Did the lecture go on until 11:10, or did you do something else in between?"


# ---------------------------------------------------------------- A3: questions per event type

def test_role_question_wording_depends_on_the_type():
    timeline, _ = make_timeline(full("meal", "lunch", ["12:30"], with_whom=[]))
    assert question_for(group_top_question(rank_gaps(timeline)), timeline) == \
        "Who were you with for lunch, or were you alone?"
    timeline, _ = make_timeline(full("work", "the meeting", ["10:00"], with_whom=[]))
    assert question_for(group_top_question(rank_gaps(timeline)), timeline) == \
        "Who did you work with during the meeting, or were you alone?"


def test_missing_roles_are_bundled_only_within_one_group():
    timeline, _ = make_timeline(full("meal", "breakfast", ["08:00"], with_what=[]),
                                full("meal", "lunch", ["08:30"], with_what=[]),
                                full("study", "the lecture", ["09:00"], with_what=[]))
    group = group_top_question(rank_gaps(timeline))
    assert question_for(group, timeline) == \
        "Did you use anything for breakfast and lunch, like a plate, a bowl, a mug or a lunch box?"


def test_every_group_role_has_a_question():
    for group, roles in GROUP_ROLES.items():
        for role in roles:
            assert "{labels}" in ROLE_QUESTIONS[group][role]
