import json

from cltl.day_agent import agent as agent_module
from cltl.day_agent.agent import DayAgent, event_from_slots, make_when


def slots(label, event_type="meal", start_time=None, how_long=None, part_of_day=None, **lists):
    base = {"event_type": event_type, "event_label": label, "description": "", "what": [], "with_what": [],
            "with_whom": [], "where": [], "start_time": start_time, "part_of_day": part_of_day, "how_long": how_long}
    base.update(lists)
    return base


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


def test_stops_with_anything_else_then_saves(tmp_path):
    extractor = ScriptedExtractor({"Breakfast at 8 in the kitchen.": [
        slots("breakfast", start_time="08:00", how_long=20, what=["toast"], with_what=["plate"], where=["kitchen"])]})
    agent = DayAgent(extractor, output_folder=str(tmp_path), ask_home=False)
    agent.start()
    agent.respond("Emma")
    assert agent.respond("Breakfast at 8 in the kitchen.") == agent_module.ANYTHING_ELSE
    closing = agent.respond("No, that was it.")
    assert agent.done
    assert "1 activity, from 08:00 to 08:20" in closing
    saved = json.loads(open(agent.path, encoding="utf-8").read())
    assert saved["event1"]["event_label"] == "breakfast"


def test_stop_word_and_limits(tmp_path, monkeypatch):
    agent = DayAgent(ScriptedExtractor({}), output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    agent.respond("stop")
    assert agent.done and agent.path is None

    monkeypatch.setattr(agent_module, "MAX_ANSWERS", 3)
    agent = DayAgent(ScriptedExtractor({"a": [slots("gym", "sport")]}), output_folder=None, ask_home=False)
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
