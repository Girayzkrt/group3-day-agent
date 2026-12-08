import pytest

from cltl.day_agent.timeline import (Event, Timeline, merge_ordered, parse_clock, parse_when, time_similarity)


def turn(turn_id, utterance):
    return {"turn_id": turn_id, "utterance": utterance}


# ---------------------------------------------------------------- parsing times

@pytest.mark.parametrize("value, minutes", [
    ("07:30", 7 * 60 + 30), ("7:30", 7 * 60 + 30), ("7.30 pm", 19 * 60 + 30), ("7 pm", 19 * 60),
    ("half past seven", 7 * 60 + 30), ("quarter to eight", 7 * 60 + 45), ("ten past nine", 9 * 60 + 10),
    ("seven o'clock", 7 * 60), ("7 o'clock", 7 * 60), ("noon", 12 * 60), ("12 am", 0),
    ("morning", None), ("early in the morning", None), ("7", None), ("kitchen", None),
])
def test_parse_clock(value, minutes):
    assert parse_clock(value) == minutes


def test_parse_when_part_of_day_gives_range():
    assert parse_when(["early in the morning", "morning"]) == (5 * 60, 12 * 60, False)


def test_parse_when_moves_hour_to_afternoon_when_the_part_says_so():
    assert parse_when(["half past three", "afternoon"]) == (15 * 60 + 30, None, True)


def test_end_is_start_plus_how_long():
    event = Event(event_type="meal", event_label="lunch", when=["12:30"], how_long=30)
    assert (event.start_min, event.end_min) == (12 * 60 + 30, 13 * 60)


# ---------------------------------------------------------------- time similarity

def test_time_similarity_falls_off_linearly():
    a = Event(event_type="meal", when=["08:00"], how_long=20)  # 08:00-08:20
    assert time_similarity(a, Event(event_type="meal", when=["08:10"])) == 1.0
    assert time_similarity(a, Event(event_type="meal", when=["08:50"])) == pytest.approx(0.5)
    assert time_similarity(a, Event(event_type="meal", when=["10:00"])) == 0.0


def test_time_similarity_part_of_day_and_unknown():
    exact = Event(event_type="meal", when=["08:00"])
    assert time_similarity(exact, Event(event_type="meal", when=["morning"])) == 0.5
    assert time_similarity(exact, Event(event_type="meal", when=["evening"])) == 0.0
    assert time_similarity(exact, Event(event_type="meal")) == 0.5


# ---------------------------------------------------------------- the cases from the task

def test_same_activity_said_twice_becomes_one_event_with_what_filled():
    timeline = Timeline()
    first_id, merged = timeline.add_or_merge(Event(event_type="meal", event_label="breakfast", when=["08:00"],
                                                   human_turn=[turn(1, "I had breakfast at 8")]))
    assert not merged
    second_id, merged = timeline.add_or_merge(Event(event_type="meal", event_label="breakfast with muesli",
                                                    what=["muesli"],
                                                    human_turn=[turn(2, "I had muesli for breakfast")]))
    assert merged and second_id == first_id
    assert len(timeline) == 1
    event = timeline.events[first_id]
    assert event.what == ["muesli"]
    assert event.event_label == "breakfast"  # filled already, not overwritten
    assert [t["turn_id"] for t in event.human_turn] == [1, 2]


def test_same_label_four_hours_apart_stays_two_events():
    timeline = Timeline()
    timeline.add_or_merge(Event(event_type="meal", event_label="coffee", when=["09:00"]))
    _, merged = timeline.add_or_merge(Event(event_type="meal", event_label="coffee", when=["13:00"]))
    assert not merged
    assert len(timeline) == 2


def test_photo_seed_without_when_gets_time_from_conversation():
    timeline = Timeline()
    photo_id, _ = timeline.add_or_merge(Event(event_type="meal", event_label="lunch at a cafe",
                                              what=["sandwich"], source="photo"))
    event_id, merged = timeline.add_or_merge(Event(event_type="meal", event_label="lunch", when=["12:30"],
                                                   with_whom=["Lotte"]))
    assert merged and event_id == photo_id
    event = timeline.events[photo_id]
    assert event.when == ["12:30"] and event.start_min == 12 * 60 + 30
    assert event.what == ["sandwich"] and event.with_whom == ["Lotte"]
    assert event.source == "photo"


def test_photo_seed_with_uncertain_type_takes_the_conversation_type():
    timeline = Timeline()
    photo_id, _ = timeline.add_or_merge(Event(event_type="special", event_label="lunch", source="photo"))
    _, merged = timeline.add_or_merge(Event(event_type="meal", event_label="lunch", when=["12:30"]))
    assert merged
    assert timeline.events[photo_id].event_type == "meal"


def test_different_types_do_not_merge():
    timeline = Timeline()
    timeline.add_or_merge(Event(event_type="work", event_label="team meeting", when=["10:00"]))
    _, merged = timeline.add_or_merge(Event(event_type="social", event_label="meeting friends", when=["10:00"]))
    assert not merged


def test_same_label_merges_across_types():
    # A6: the LLM typed the same breakfast once as meal and once as personal_care (Daan's run)
    timeline = Timeline()
    first, _ = timeline.add_or_merge(Event(event_type="meal", event_label="breakfast", when=["06:10"]))
    second, merged = timeline.add_or_merge(Event(event_type="personal_care", event_label="breakfast", when=["06:15"]))
    assert merged and first == second and timeline.events[first].event_type == "meal"


def test_merge_never_overwrites_a_filled_role():
    timeline = Timeline()
    event_id, _ = timeline.add_or_merge(Event(event_type="meal", event_label="breakfast", when=["08:00"],
                                              how_long=20, description="cereal in the kitchen",
                                              where=["kitchen"], what=["cereal"]))
    _, merged = timeline.add_or_merge(Event(event_type="meal", event_label="breakfast", when=["08:05"],
                                            how_long=45, description="something else",
                                            where=["kitchen"], what=["coffee"]))
    assert merged
    event = timeline.events[event_id]
    assert event.how_long == 20
    assert event.description == "cereal in the kitchen"
    assert event.when[0] == "08:00"
    assert event.what == ["cereal", "coffee"]  # list roles only gain values
    assert event.where == ["kitchen"]


def test_best_match_wins_not_first():
    timeline = Timeline()
    timeline.add_or_merge(Event(event_type="meal", event_label="breakfast", when=["07:00"]))
    lunch_id, _ = timeline.add_or_merge(Event(event_type="meal", event_label="lunch", when=["12:30"]))
    event_id, merged = timeline.add_or_merge(Event(event_type="meal", event_label="lunch", when=["12:40"],
                                                   what=["soup"]))
    assert merged and event_id == lunch_id


def test_more_specific_where_and_when_go_in_front():
    timeline = Timeline()
    event_id, _ = timeline.add_or_merge(Event(event_type="work", event_label="work at the office",
                                              when=["morning"], where=["office", "Amsterdam"]))
    timeline.add_or_merge(Event(event_type="work", event_label="work", when=["09:00", "9 o'clock"],
                                where=["desk on the 3rd floor", "office"]))
    event = timeline.events[event_id]
    assert event.when == ["09:00", "9 o'clock", "morning"]
    assert event.where == ["desk on the 3rd floor", "office", "Amsterdam"]
    assert event.start_min == 9 * 60 and event.time_exact


def test_merge_ordered_keeps_both_orders():
    assert merge_ordered(["kitchen", "flat"], ["kitchen", "flat", "Amsterdam"]) == ["kitchen", "flat", "Amsterdam"]
    assert merge_ordered(["flat"], ["kitchen", "flat"]) == ["kitchen", "flat"]


# ---------------------------------------------------------------- course output

def test_course_json_in_time_order_untimed_last():
    timeline = Timeline()
    timeline.add_or_merge(Event(event_type="meal", event_label="dinner", when=["19:00"]))
    timeline.add_or_merge(Event(event_type="hobby", event_label="painting"))
    timeline.add_or_merge(Event(event_type="meal", event_label="breakfast", when=["08:00"]))
    day = timeline.to_course_json()
    assert list(day) == ["event1", "event2", "event3"]
    assert [e["event_label"] for e in day.values()] == ["breakfast", "dinner", "painting"]
    assert set(day["event1"]) >= {"event_type", "event_label", "who", "what", "where", "when", "how_long",
                                  "with_what", "with_whom", "human_turn"}


# ---------------------------------------------------------------- gold days

def gold_events(day):
    return [Event.from_dict(event) for key, event in day.items() if key.startswith("event")]


def test_gold_day_events_stay_apart(example_day):
    """The gold events of a day are all different events: none of them may merge into another."""
    timeline = Timeline()
    merges = [event.event_label for event in gold_events(example_day) if timeline.add_or_merge(event)[1]]
    assert merges == []
    assert len(timeline) == len(gold_events(example_day))


def test_gold_day_told_twice_merges_every_event(example_day):
    """Telling the same day again adds nothing: every event merges with its own copy."""
    timeline = Timeline()
    first_ids = [timeline.add_or_merge(event)[0] for event in gold_events(example_day)]
    second = [timeline.add_or_merge(event) for event in gold_events(example_day)]
    assert all(merged for _, merged in second)
    assert [event_id for event_id, _ in second] == first_ids


def test_different_label_and_different_start_is_a_different_event():
    """From a simulated run: 'shift handover' at 07:15 was merged into 'shift' at 06:45."""
    timeline = Timeline()
    timeline.add_or_merge(Event(event_type="work", event_label="shift", when=["06:45"]))
    _, merged = timeline.add_or_merge(Event(event_type="work", event_label="shift handover", when=["07:15"]))
    assert not merged
    _, merged = timeline.add_or_merge(Event(event_type="work", event_label="shift", when=["06:50"], where=["ward"]))
    assert merged  # same label, close start: still the same event
