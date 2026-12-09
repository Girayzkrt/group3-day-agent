"""The order of the conversation as in our idea: photos first, a rough day (morning, afternoon, evening), then the gap
questions; a later answer about a photo gets one follow-up; the name can be fixed in the home answer; agent_turn and
the turn trace are kept."""

import json

from cltl.day_agent import agent as agent_module
from cltl.day_agent.agent import (NAME_FIX_HOME_QUESTION, PART_QUESTIONS, PHOTO_QUESTION, PHOTO_RECOGNISED,
                                  ROUGH_DAY_INTRO, DayAgent, LLMExtractor, ExtractionContext)
from cltl.day_agent.robot_agent import LIVE_MAX_ANSWERS, LIVE_MAX_EVENTS, RobotDayAgent, event_from_seed
from cltl.day_agent.timeline import Event, Timeline

from tests.test_agent import ScriptedExtractor, slots
from tests.test_robot_agent import Seed, Turn

PARTS = dict(PART_QUESTIONS)


def robot(script):
    return RobotDayAgent(make_extractor=lambda: ScriptedExtractor(script))


def test_without_photos_the_rough_day_comes_before_the_gap_questions():
    agent = DayAgent(ScriptedExtractor({
        "Breakfast in the morning.": [slots("breakfast", part_of_day="morning", what=["toast"], with_whom=["Lotte"],
                                            with_what=["plate"], where=["kitchen"])],
    }), output_folder=None)
    agent.start()
    agent.respond("Emma")
    assert agent.respond("Amsterdam.") == f"Thank you. {PARTS['morning']}"
    assert agent.respond("Breakfast in the morning.") == PARTS["afternoon"]
    assert agent.respond("Nothing much.") == PARTS["evening"]
    # then the gaps: breakfast has only a part of the day
    assert agent.respond("Nothing much.") == "Do you remember what time breakfast was?"


def test_photos_first_one_question_per_photo_then_the_rough_day():
    agent = robot({"That was breakfast at 8:45 with Duru.": [slots("breakfast", start_time="08:45",
                                                                   with_whom=["Duru"])],
                   "The cinema at 9 pm with Giray.": [slots("cinema", "leisure", start_time="21:00",
                                                            with_whom=["Giray"])]})
    agent.on_photo("s", Seed("p1", "drinking coffee", ["coffee"], ["kitchen"]))
    agent.on_photo("s", Seed("p2", "watching a movie", ["popcorn"], ["cinema hall"]))
    agent.on_turn("s", Turn("Damla"))
    first = agent.on_turn("s", Turn("Amstelveen, the Netherlands.")).text
    assert first == ("Thank you. You showed me 2 photos, let's start with those. "
                     + PHOTO_QUESTION.format(label="drinking coffee"))
    assert agent.on_turn("s", Turn("That was breakfast at 8:45 with Duru.")).text == PHOTO_QUESTION.format(
        label="watching a movie")
    assert agent.on_turn("s", Turn("The cinema at 9 pm with Giray.")).text == f"{ROUGH_DAY_INTRO} {PARTS['morning']}"
    snapshot = agent.finalize("s")
    assert snapshot.day[snapshot.photo_events["p1"]]["when"][0] == "08:45"
    assert snapshot.day[snapshot.photo_events["p2"]]["when"][0] == "21:00"


def test_a_later_answer_about_a_photo_gets_one_follow_up_and_fills_the_same_event():
    agent = robot({
        "That was breakfast at 8:45 with my sister Duru.": [slots("breakfast", start_time="08:45",
                                                                  with_whom=["my sister Duru"])],
        "I had breakfast at 8:45 and cycled to the gym at 9:50.": [
            slots("breakfast", start_time="08:45"),
            slots("cycling to the gym", "travel", start_time="09:50", how_long=10, with_what=["bike"],
                  where=["gym"])],
        "Eggs and toast with coffee.": [slots("breakfast", what=["eggs", "toast", "coffee"])],
    })
    agent.on_photo("s", Seed("p1", "drinking coffee", [], ["kitchen"]))
    agent.on_turn("s", Turn("Damla"))
    agent.on_turn("s", Turn("Amstelveen."))
    agent.on_turn("s", Turn("That was breakfast at 8:45 with my sister Duru."))  # the photo round
    reply = agent.on_turn("s", Turn("I had breakfast at 8:45 and cycled to the gym at 9:50.")).text  # morning
    assert reply == f"{PHOTO_RECOGNISED.format(label='breakfast')} What did you eat and drink for breakfast?"
    assert agent.on_turn("s", Turn("Eggs and toast with coffee.")).text == PARTS["afternoon"]  # back to the plan
    snapshot = agent.finalize("s")
    events = [e for k, e in snapshot.day.items() if k.startswith("event")]
    assert len(events) == 2  # breakfast once, cycling
    assert snapshot.day[snapshot.photo_events["p1"]]["what"] == ["eggs", "toast", "coffee"]


def test_the_vlm_person_question_comes_first_while_nobody_is_named():
    agent = robot({
        "That was breakfast at 8:45.": [slots("breakfast", start_time="08:45")],
        "I had breakfast at 8:45.": [slots("breakfast", start_time="08:45")],
    })
    agent.on_photo("s", Seed("p1", "drinking coffee", ["coffee"], ["kitchen"], people=[{"id": "p1:p1"}],
                             question="Who is the person at the table?", target_person_id="p1:p1"))
    agent.on_turn("s", Turn("Damla"))
    agent.on_turn("s", Turn("Amstelveen."))
    agent.on_turn("s", Turn("That was breakfast at 8:45."))  # the photo round
    reply = agent.on_turn("s", Turn("I had breakfast at 8:45.")).text
    assert reply == f"{PHOTO_RECOGNISED.format(label='breakfast')} Who is the person at the table?"
    assert agent.agents["s"].detail_targets == [agent.photo_ids["s"]["p1"]]


def test_photo_and_told_event_at_the_same_time_merge_whatever_their_labels():
    timeline = Timeline()
    photo_id = timeline.add(Event(event_type="meal", event_label="drinking coffee", when=["08:45"], source="photo"))
    assert timeline.add_or_merge(Event(event_type="meal", event_label="breakfast", when=["08:50"])) == (photo_id, True)
    assert timeline.add_or_merge(Event(event_type="meal", event_label="lunch", when=["12:00"]))[1] is False
    # two told events at the same time with different labels stay two
    told = Timeline()
    told.add(Event(event_type="meal", event_label="drinking coffee", when=["08:45"]))
    assert told.add_or_merge(Event(event_type="meal", event_label="breakfast", when=["08:50"]))[1] is False


def test_vlm_clutter_is_dropped_from_the_photo_event():
    event = event_from_seed(Seed("p1", "breakfast", ["coffee", "wooden table", "chairs", "toast"],
                                 ["kitchen", "window", "apartment", "city"]))
    assert event.what == ["coffee", "toast"]
    assert event.where == ["kitchen", "apartment"]


def test_the_home_answer_can_fix_a_misheard_name():
    agent = DayAgent(ScriptedExtractor({}), output_folder=None)
    agent.start()
    assert agent.respond("My name is Domlo.").startswith("Nice to meet you, Domlo.")
    assert agent.respond("No, my name is Damla.") == NAME_FIX_HOME_QUESTION.format(name="Damla")
    assert agent.name == "Damla" and agent.state == "home"
    agent.respond("Amstelveen, the Netherlands.")
    assert agent.home == "Amstelveen, the Netherlands"

    same_answer = DayAgent(ScriptedExtractor({}), output_folder=None)
    same_answer.start()
    same_answer.respond("Domlo")
    same_answer.respond("My name is Damla, I live in Amstelveen.")
    assert same_answer.name == "Damla" and same_answer.home == "Amstelveen" and same_answer.state == "events"


def test_the_extractor_is_told_that_going_somewhere_is_travel():
    extractor = LLMExtractor(client=None, model="m")
    text = extractor.instruction(ExtractionContext("Damla", "Amstelveen", "q", "a"))
    assert "is a travel event, not sport" in text and "where is the destination" in text


def test_events_keep_the_agent_turn_and_the_trace_says_what_each_answer_did(monkeypatch):
    monkeypatch.setattr(agent_module, "ROUGH_DAY", False)
    agent = DayAgent(ScriptedExtractor({
        "Breakfast at 8.": [slots("breakfast", start_time="08:00")],
        "Toast, with Lotte.": [slots("breakfast", what=["toast"], with_whom=["Lotte"])],
    }), output_folder=None)
    agent.start()
    agent.respond("Emma")
    day_question = agent.respond("Amsterdam.")
    second_question = agent.respond("Breakfast at 8.")
    agent.respond("Toast, with Lotte.")
    breakfast = agent.day["event1"]
    assert breakfast["agent_turn"][0] == {"turn_id": breakfast["human_turn"][0]["turn_id"] - 1,
                                          "utterance": day_question}
    assert [t["utterance"] for t in breakfast["agent_turn"]] == [day_question, second_question]
    first, second = agent.trace[-2:]
    assert first["kind"] == "day" and list(first["added"].values()) == ["breakfast"]
    event_id = next(iter(first["added"]))
    assert second["filled"] == {event_id: ["what", "with_whom"]}
    # all of it survives the bridge's save and restore
    restored = DayAgent(ScriptedExtractor({}), output_folder=None)
    restored.load_state(json.loads(json.dumps(agent.to_state())))
    assert restored.trace == agent.trace and restored.day == agent.day


def test_live_caps_are_only_a_safety_net():
    agent = robot({})
    agent.on_photo("s", Seed("p1", "a walk", [], ["park"]))
    assert (LIVE_MAX_ANSWERS, LIVE_MAX_EVENTS) == (50, 40)
    assert agent.agents["s"].max_answers == 50 and agent.agents["s"].max_events == 40


def test_a_photo_without_objects_is_still_named_and_an_untimed_photo_gets_no_detail_questions():
    agent = robot({})
    agent.on_photo("s", Seed("p1", "a clay tennis court", [], []))
    agent.on_turn("s", Turn("Damla"))
    assert agent.on_turn("s", Turn("Amstelveen.")).text.endswith(PHOTO_QUESTION.format(label="a clay tennis court"))
    day_agent = agent.agents["s"]
    photo_id = agent.photo_ids["s"]["p1"]
    assert all(photo_id not in gap.event_ids for gap in day_agent.open_gaps() if gap.kind == "missing_role")
