import json

import pytest

from cltl.day_agent import agent as agent_module
from cltl.day_agent.agent import DayAgent, event_from_slots, make_when


def slots(label, event_type="meal", start_time=None, how_long=None, part_of_day=None, **lists):
    base = {"event_type": event_type, "event_label": label, "description": "", "what": [], "with_what": [],
            "with_whom": [], "where": [], "start_time": start_time, "part_of_day": part_of_day, "how_long": how_long}
    base.update(lists)
    return base


@pytest.fixture(autouse=True)
def no_rough_day(monkeypatch):
    """These tests check the gap questions themselves, right after the home answer. The rough-day round (morning,
    afternoon, evening) would come first; it has its own tests in test_conversation_order.py."""
    monkeypatch.setattr(agent_module, "ROUGH_DAY", False)


class ScriptedExtractor:
    """Stands in for the LLM: returns the events scripted for an answer and records what it was given."""

    def __init__(self, script):
        self.script = script
        self.contexts = []

    def __call__(self, context):
        self.contexts.append(context)
        return self.script.get(context.answer, [])


def test_make_when_as_in_example_days():
    assert make_when("05:45") == ["05:45", "quarter to six", "6 o'clock", "early in the morning", "morning"]


def test_event_from_slots_drops_narrator_and_alone_and_keeps_part_of_day():
    event = event_from_slots(slots("reading", "leisure", part_of_day="afternoon", with_whom=["alone", "Emma", "Tom"]),
                             "Emma", {"turn_id": 6, "utterance": "..."})
    assert event.with_whom == ["Tom"]
    assert event.when == ["afternoon"] and not event.time_exact
    assert event.who == ["Emma"] and event.human_turn == [{"turn_id": 6, "utterance": "..."}]


def test_conversation_merges_answers_and_asks_the_top_gap(tmp_path):
    extractor = ScriptedExtractor({
        "I had breakfast and then cycled to uni, and lunch at 12:30.": [
            slots("breakfast"), slots("cycling to university", "travel"), slots("lunch", start_time="12:30")],
        "Breakfast at 8 and I left at half past 8.": [
            slots("breakfast", start_time="08:00"), slots("cycling to university", "travel", start_time="08:30")],
    })
    agent = DayAgent(extractor, output_folder=str(tmp_path))
    assert "name" in agent.start()
    assert "Where do you live" in agent.respond("I'm Emma")
    assert "Tell me about your day" in agent.respond("Amsterdam, the Netherlands")
    question = agent.respond("I had breakfast and then cycled to uni, and lunch at 12:30.")
    assert question == "What time was breakfast and cycling to university?"
    agent.respond("Breakfast at 8 and I left at half past 8.")
    assert len(agent.day) == 3  # merged, not 5
    labels = [e["event_label"] for e in agent.day.values()]
    assert labels == ["breakfast", "cycling to university", "lunch"]
    breakfast = agent.day["event1"]
    assert breakfast["when"][0] == "08:00" and [t["turn_id"] for t in breakfast["human_turn"]] == [6, 8]
    # the extractor saw the events already noted, so it can reuse their labels
    assert "breakfast (meal), time unknown" in extractor.contexts[1].known_events
    assert extractor.contexts[1].home == "Amsterdam, the Netherlands"


def test_same_gap_is_not_asked_twice(tmp_path):
    extractor = ScriptedExtractor({"I went to the gym.": [slots("gym", "sport")]})
    agent = DayAgent(extractor, output_folder=str(tmp_path), ask_home=False)
    agent.start()
    agent.respond("Emma")
    first = agent.respond("I went to the gym.")
    second = agent.respond("I don't remember.")
    assert first == "What time was gym?"
    assert second != first


def test_stops_after_empty_continues_and_anything_else_then_saves(tmp_path):
    extractor = ScriptedExtractor({"Breakfast at 8 in the kitchen.": [
        slots("breakfast", start_time="08:00", how_long=20, what=["toast"], with_what=["plate"], where=["kitchen"],
              with_whom=["Lotte"])]})
    agent = DayAgent(extractor, output_folder=str(tmp_path), ask_home=False)
    agent.start()
    agent.respond("Emma")
    assert agent.respond("Breakfast at 8 in the kitchen.") == "And what did you do after breakfast, around 08:20?"
    assert agent.respond("Nothing much.") == "And what did you do after breakfast, around 08:20?"
    assert agent.respond("Really nothing.") == agent_module.ANYTHING_ELSE  # 2 empty continues: stop walking
    closing = agent.respond("No, that was it.")
    assert agent.done
    assert "1 activity, from 08:00 to 08:20" in closing
    saved = json.loads(open(agent.path, encoding="utf-8").read())
    assert saved["event1"]["event_label"] == "breakfast"


def test_walks_the_day_forward_until_bedtime(tmp_path):
    full = dict(how_long=30, what=["x"], with_what=["x"], with_whom=["x"], where=["x"])
    extractor = ScriptedExtractor({
        "Breakfast at 8.": [slots("breakfast", start_time="08:00", **full)],
        "Work at 9.": [slots("work", "work", start_time="09:00", **full)],
        "Went to bed at 11 pm.": [slots("going to bed", "personal_care", start_time="23:00", **full)],
    })
    agent = DayAgent(extractor, output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    assert agent.respond("Breakfast at 8.") == "And what did you do after breakfast, around 08:30?"
    assert agent.respond("Work at 9.") == "And what did you do after work, around 09:30?"
    # bedtime closes the day: the 09:30-23:00 stretch is asked, not "what did you do after"
    assert agent.respond("Went to bed at 11 pm.") == "What did you do between 09:30 and 23:00?"


def test_missing_times_come_before_walking_on_and_details_after(tmp_path):
    extractor = ScriptedExtractor({"Breakfast at 8, then the gym.": [
        slots("breakfast", start_time="08:00", how_long=20), slots("gym", "sport")]})
    agent = DayAgent(extractor, output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    assert agent.respond("Breakfast at 8, then the gym.") == "What time was gym?"
    assert agent.respond("No idea.") == "And what did you do after breakfast, around 08:20?"


def test_stop_word_and_limits(tmp_path, monkeypatch):
    agent = DayAgent(ScriptedExtractor({}), output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    agent.respond("stop")
    assert agent.done and agent.path is None

    agent = DayAgent(ScriptedExtractor({"a": [slots("gym", "sport")]}), output_folder=None, ask_home=False,
                     max_answers=3)
    agent.start()
    agent.respond("Emma")
    agent.respond("a")
    agent.respond("b")
    assert agent.done


def test_photo_seed_merges_with_what_the_user_says(tmp_path):
    extractor = ScriptedExtractor({"Lunch was at 12:30.": [slots("lunch", start_time="12:30")]})
    agent = DayAgent(extractor, output_folder=None, ask_home=False)
    agent.add_photo_events([{"event_type": "meal", "event_label": "lunch at a cafe", "what": ["sandwich"]}])
    agent.start()
    agent.respond("Emma")
    agent.respond("Lunch was at 12:30.")
    assert len(agent.day) == 1
    event = agent.day["event1"]
    assert event["what"] == ["sandwich"] and event["when"][0] == "12:30"


def test_works_with_run_interview_style_loop(tmp_path):
    """The loop of the course's run_interview: ask, answer, until done; day is a dict with event keys."""
    answers = iter(["Emma", "Amsterdam", "I had breakfast.", "At 8.", "Yoghurt.", "A bowl.", "No.", "No."])
    extractor = ScriptedExtractor({"I had breakfast.": [slots("breakfast")],
                                   "At 8.": [slots("breakfast", start_time="08:00")],
                                   "Yoghurt.": [slots("breakfast", what=["yoghurt"])],
                                   "A bowl.": [slots("breakfast", with_what=["bowl"])]})
    agent = DayAgent(extractor, output_folder=str(tmp_path))
    question = agent.start()
    turns = 0
    while not agent.done and turns < 20:
        question = agent.respond(next(answers, "stop"))
        turns += 1
    assert agent.done
    assert list(agent.day) == ["event1"]
    assert agent.day["event1"]["what"] == ["yoghurt"] and agent.day["event1"]["with_what"] == ["bowl"]


def test_asks_one_detail_of_the_new_event_while_walking(monkeypatch):
    monkeypatch.setattr(agent_module, "ASK_DETAIL_WHILE_WALKING", True)
    extractor = ScriptedExtractor({
        "Lunch at 12 with Mila.": [slots("lunch", start_time="12:00", how_long=30, with_whom=["Mila"], where=["canteen"])],
        "A sandwich. Then I went to the library.": [slots("lunch", what=["sandwich"]),
                                                    slots("studying", "study", start_time="12:30", how_long=60,
                                                          what=["notes"], with_whom=["Jonas"], with_what=["laptop"],
                                                          where=["library"])],
    })
    agent = DayAgent(extractor, output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    # lunch misses what (asked first for a meal) and with_what: one detail, in front of the walk question
    assert agent.respond("Lunch at 12 with Mila.") == \
        "What did you eat and drink for lunch? And what did you do after lunch, around 12:30?"
    # the answer fills lunch and adds a complete event: no detail left about the events of this answer
    assert agent.respond("A sandwich. Then I went to the library.") == \
        "And what did you do after studying, around 13:30?"
    assert agent.day["event1"]["what"] == ["sandwich"]


def test_answer_to_a_detail_question_fills_the_event_instead_of_adding_one(monkeypatch):
    monkeypatch.setattr(agent_module, "ASK_DETAIL_WHILE_WALKING", True)
    extractor = ScriptedExtractor({
        "I showered at 7.": [slots("showering", "personal_care", start_time="07:00", how_long=15, where=["bathroom"])],
        "I used a towel for my shower.": [slots("shower", "personal_care", with_what=["towel"])],
    })
    agent = DayAgent(extractor, output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    assert agent.respond("I showered at 7.").startswith("Did you use anything for showering")
    agent.respond("I used a towel for my shower.")
    assert len(agent.day) == 1 and agent.day["event1"]["with_what"] == ["towel"]


def test_answer_to_after_question_without_a_time_gets_the_offered_time(monkeypatch):
    monkeypatch.setattr(agent_module, "ASSUME_CONTINUE_TIME", True)
    extractor = ScriptedExtractor({
        "Woke up at 7.": [slots("waking up", "personal_care", start_time="07:00", how_long=10, with_what=["alarm"],
                                where=["bedroom"])],
        "Then we had breakfast.": [slots("breakfast", part_of_day="morning", how_long=20, what=["toast"],
                                         with_whom=["Lotte"], with_what=["plate"], where=["kitchen"])],
    })
    agent = DayAgent(extractor, output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    assert agent.respond("Woke up at 7.") == "And what did you do after waking up, around 07:10?"
    assert agent.respond("Then we had breakfast.") == "And what did you do after breakfast, around 07:30?"
    assert agent.day["event2"]["when"][0] == "07:10"


def test_walk_asks_when_an_event_ended_if_its_duration_is_unknown():
    extractor = ScriptedExtractor({"Lecture at 9.": [slots("lecture", "study", start_time="09:00", what=["x"],
                                                           with_whom=["x"], with_what=["x"], where=["x"])]})
    agent = DayAgent(extractor, output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    assert agent.respond("Lecture at 9.") == "When did lecture end, and what did you do after that?"


def test_end_time_gives_the_duration_and_the_end_question_is_asked_once():
    lecture = dict(what=["x"], with_whom=["x"], with_what=["x"], where=["x"])
    extractor = ScriptedExtractor({
        "Lecture at 9.": [slots("lecture", "study", start_time="09:00", **lecture)],
        "Not sure.": [],
        "It ended at 10:45.": [{**slots("lecture", "study"), "end_time": "10:45"}],
    })
    agent = DayAgent(extractor, output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    assert agent.respond("Lecture at 9.") == "When did lecture end, and what did you do after that?"
    assert agent.respond("Not sure.") == "And what did you do after lecture, around 09:30?"
    agent.respond("It ended at 10:45.")
    assert agent.day["event1"]["how_long"] == 105
