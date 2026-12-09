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


def test_the_photo_answer_goes_to_the_activity_that_is_the_photo_not_the_first_one():
    # an answer with several activities: the photo is the one that matches it, not the first one named
    answer = "I made breakfast with my sister in the morning at 9 but I woke up at 8 and drank coffee at 8:30."
    agent = robot({answer: [slots("waking up", "sleep", start_time="08:00"),
                            slots("drinking coffee", start_time="08:30", what=["coffee"]),
                            slots("breakfast", start_time="09:00", with_whom=["my sister"])]})
    agent.on_photo("s", Seed("p1", "having breakfast", ["toast"], ["kitchen"], people=[{"id": "p1:p1"}],
                             question="Who is woman with long dark hair?", target_person_id="p1:p1"))
    agent.on_turn("s", Turn("Damla"))
    agent.on_turn("s", Turn("Amstelveen."))
    agent.on_turn("s", Turn(answer))
    snapshot = agent.finalize("s")
    photo = snapshot.day[snapshot.photo_events["p1"]]
    assert "breakfast" in photo["event_label"] and photo["when"][0] == "09:00"
    assert photo["with_whom"] == ["my sister"]
    assert len([k for k in snapshot.day if k.startswith("event")]) == 3


def test_an_answer_that_does_not_name_the_photo_gets_no_photo_follow_up():
    agent = robot({"That was breakfast at 8:45.": [slots("breakfast", start_time="08:45")],
                   "Okay.": [slots("breakfast", start_time="08:45")]})  # the LLM repeats a known event
    agent.on_photo("s", Seed("p1", "drinking coffee", ["coffee"], ["kitchen"], people=[{"id": "p1:p1"}],
                             question="Who is the person at the table?", target_person_id="p1:p1"))
    agent.on_turn("s", Turn("Damla"))
    agent.on_turn("s", Turn("Amstelveen."))
    agent.on_turn("s", Turn("That was breakfast at 8:45."))
    assert "photo" not in agent.on_turn("s", Turn("Okay.")).text


def test_a_greeting_is_not_taken_as_the_name():
    agent = DayAgent(ScriptedExtractor({}), output_folder=None)
    agent.start()
    assert agent.respond("Hi!") == agent_module.NAME_AGAIN
    assert agent.state == "name"
    assert "Damla" in agent.respond("My name is Damla")
    assert agent.name == "Damla"


def test_the_vlm_person_question_gets_an_article():
    from cltl.day_agent.robot_agent import with_article
    assert with_article("Who is woman with long dark hair?") == "Who is the woman with long dark hair?"
    assert with_article("Who is the person on the left?") == "Who is the person on the left?"
    assert with_article("What is she holding?") == "What is she holding?"


def test_personal_care_examples_fit_the_activity_and_each_is_asked_alone():
    from cltl.day_agent.gaps import Gap, group_top_question, role_question
    assert role_question("with_what", "personal_care", "sleeping") == \
        "Did you use anything for sleeping, like an alarm or your phone?"
    assert "towel" in role_question("with_what", "personal_care", "showering")
    gaps = [Gap("missing_role", ["e1"], "with_what", group="personal_care"),
            Gap("missing_role", ["e2"], "with_what", group="personal_care")]
    assert len(group_top_question(gaps)) == 1


def test_an_event_that_only_names_a_person_is_dropped():
    from cltl.day_agent.agent import names_only_people
    assert names_only_people(slots("sister Duru", "family", with_whom=["sister Duru"]))
    assert names_only_people(slots("my friend Giray", "social"))
    assert not names_only_people(slots("calling my sister", "communication", with_whom=["my sister"]))
    assert not names_only_people(slots("Pilates", "sport"))  # capitalised, but no person word
    agent = DayAgent(ScriptedExtractor({"That is my sister Duru.": [slots("sister Duru", "family",
                                                                           with_whom=["sister Duru"])]}),
                     output_folder=None)
    agent.start()
    agent.respond("Emma")
    agent.respond("Amsterdam.")
    agent.respond("That is my sister Duru.")
    assert agent.timeline.events == {}


def test_question_wording_fits_verb_and_noun_labels():
    from cltl.day_agent.gaps import role_question
    assert role_question("with_whom", "meal", "cooking dinner") == \
        "Who were you with for cooking dinner, or were you alone?"
    assert role_question("with_what", "activity", "watching a movie") == \
        "Did you use or bring anything for watching a movie?"


def test_detail_questions_ask_for_the_specific_thing():
    from cltl.day_agent.gaps import group_top_question, question_for, rank_gaps
    timeline = Timeline()
    movie = timeline.add(Event(event_type="leisure", event_label="watching a movie in a theater", when=["21:00"],
                               what=["movie"], with_what=["ticket"], where=["Pathé"]))
    dinner = timeline.add(Event(event_type="meal", event_label="eating dinner", when=["18:30"], what=["dinner"],
                                with_whom=["Duru"], with_what=["plate"], where=["home"]))
    shop = timeline.add(Event(event_type="shopping", event_label="grocery shopping", when=["17:00"],
                              with_what=["bag"], where=["Albert Heijn"]))
    questions = {}
    gaps = rank_gaps(timeline)
    while gaps:
        group = group_top_question(gaps)
        questions[tuple(g.event_ids[0] for g in group)] = question_for(group, timeline)
        gaps = [g for g in gaps if g not in group]
    assert questions[(movie,)] == "Which movie did you see?"
    assert questions[(dinner,)] == "What did you eat and drink for dinner?"
    assert questions[(shop,)] == "What did you buy?"
    # a specific what fills the gap
    timeline.events[movie].what.append("The Hunger Games")
    assert not any(g.event_ids == [movie] and g.role == "what" for g in rank_gaps(timeline))


def test_waking_up_gets_the_sleep_examples():
    from cltl.day_agent.gaps import role_question
    assert "alarm or your phone" in role_question("with_what", "personal_care", "waking up")
    assert "alarm or your phone" in role_question("with_what", "personal_care", "getting up")


def test_a_place_among_the_objects_moves_to_where():
    from cltl.day_agent.agent import event_from_slots
    walk = event_from_slots(slots("walking to the station", "travel", with_what=["foot", "backpack"]), "Emma",
                            {"turn_id": 1, "utterance": "x"})
    assert walk.with_what == ["backpack"]
    event = event_from_slots(slots("grocery shopping", "shopping", with_what=["at the supermarket", "bag"],
                                   where=["city centre"]), "Emma", {"turn_id": 1, "utterance": "x"})
    assert event.with_what == ["bag"]
    assert event.where == ["supermarket", "city centre"]


def test_a_lower_case_name_after_my_name_is_is_a_name():
    agent = DayAgent(ScriptedExtractor({}), output_folder=None)
    agent.start()
    agent.respond("my name is damla")
    assert agent.name == "Damla"
    # a misheard name fixed in lower case in the home answer
    agent = DayAgent(ScriptedExtractor({}), output_folder=None)
    agent.start()
    agent.respond("My name is Thumbler.")
    assert agent.respond("My name is damla") == NAME_FIX_HOME_QUESTION.format(name="Damla")
    assert agent.name == "Damla" and agent.home == ""
    # "I am" still needs a capital: "i am tired" is not a name
    assert agent_module.parse_name("i am tired") != "Tired"
