import json
from dataclasses import asdict, dataclass, field

from cltl.day_agent.agent import (OPENING, PART_QUESTIONS, PHOTO_QUESTION, PHOTO_QUESTION_NO_DETAILS,
                                  ROUGH_DAY_INTRO)
from cltl.day_agent.robot_agent import RobotDayAgent

from tests.test_agent import ScriptedExtractor, slots


@dataclass(frozen=True)
class Seed:  # the fields of part_b.contracts.PhotoSeed that the agent reads
    photo_id: str
    event_label: str
    what: list
    where: list
    people: list = field(default_factory=list)
    question: str = ""
    target_person_id: str = None
    when: list = field(default_factory=list)


@dataclass(frozen=True)
class Turn:  # the fields of part_b.contracts.Turn that the agent reads
    text: str
    level: str = "high"


def robot(script):
    return RobotDayAgent(make_extractor=lambda: ScriptedExtractor(script))


MORNING = dict(PART_QUESTIONS)["morning"]


def test_first_photo_opens_the_conversation_and_later_photos_stay_silent():
    agent = robot({})
    assert agent.on_photo("s", Seed("p1", "sharing a meal", ["pasta"], ["dining room"])).text == OPENING
    assert agent.on_photo("s", Seed("p2", "a walk", [], ["park"])).text == ""
    assert agent.on_photo("s", Seed("p1", "sharing a meal", ["pasta"], ["dining room"])).text == ""  # same photo
    assert len(agent.finalize("s").day) == 3  # two events + coreference_chains


def test_answer_about_the_photo_fills_the_photo_event():
    full = dict(how_long=60, with_whom=["Lotte"], with_what=["plates"], where=["kitchen"])
    agent = robot({
        "I woke up at 7.": [slots("waking up", "personal_care", start_time="07:00", how_long=10, with_what=["alarm"],
                                  where=["bedroom"])],
        "That was dinner at 7 pm with Lotte.": [slots("pasta dinner", "meal", start_time="19:00", what=["pasta"],
                                                      **full)],
    })
    agent.on_photo("s", Seed("p1", "sharing a meal", ["plates"], ["dining room"]))
    agent.on_turn("s", Turn("Emma"))
    # photos first: the photo question comes right after the home answer
    assert agent.on_turn("s", Turn("Amsterdam, the Netherlands.")).text.endswith(
        PHOTO_QUESTION.format(label="sharing a meal"))
    agent.on_turn("s", Turn("That was dinner at 7 pm with Lotte."))
    agent.on_turn("s", Turn("I woke up at 7."))
    snapshot = agent.finalize("s")
    photo_event = snapshot.day[snapshot.photo_events["p1"]]
    assert photo_event["event_label"] == "pasta dinner" and photo_event["when"][0] == "19:00"
    assert photo_event["event_type"] == "meal" and photo_event["with_whom"] == ["Lotte"]
    assert len([key for key in snapshot.day if key.startswith("event")]) == 2


def test_confidence_level_reaches_the_agent_and_stop_finishes():
    agent = robot({"Breakfast at 8 in the kitchen.": [slots("breakfast", start_time="08:00", how_long=20,
                                                            where=["kitchen"], what=["toast"])]})
    agent.on_turn("s", Turn("hello"))  # first input: the opening
    agent.on_turn("s", Turn("Emma"))
    agent.on_turn("s", Turn("Amsterdam."))
    assert agent.on_turn("s", Turn("Breakfast at 8 in the kitchen.", "low")).text.startswith("Did I get that right")
    assert agent.on_turn("s", Turn("stop", "unknown")).finished
    assert agent.on_turn("s", Turn("more", "high")).finished


def test_mentioning_the_photo_fills_the_one_photo_without_a_time():
    agent = robot({"The dinner in the photo was at 7 pm.": [slots("pasta dinner", "meal", start_time="19:00")]})
    agent.on_photo("s", Seed("p1", "sharing a meal", ["plates"], ["dining room"]))
    agent.on_turn("s", Turn("Emma"))
    agent.on_turn("s", Turn("Amsterdam."))
    agent.on_turn("s", Turn("The dinner in the photo was at 7 pm."))
    snapshot = agent.finalize("s")
    assert snapshot.day[snapshot.photo_events["p1"]]["event_label"] == "pasta dinner"
    assert len([key for key in snapshot.day if key.startswith("event")]) == 1


def test_state_round_trip_keeps_the_timeline_and_dialogue_without_the_llm():
    agent = robot({"Lunch at 12 with Anna.": [slots("lunch", start_time="12:00", with_whom=["Anna"])]})
    agent.on_photo("s", Seed("p1", "sharing a meal", ["plates"], ["dining room"]))
    for text in ("Emma", "Amsterdam.", "Lunch at 12 with Anna."):
        agent.on_turn("s", Turn(text))
    state = json.loads(json.dumps(agent.dump_state("s")))  # B stores it as JSON
    restored = robot({})  # an extractor that finds nothing, as when the LLM is down
    restored.restore_state("s", state)
    assert restored.finalize("s") == agent.finalize("s")
    assert restored.agents["s"].question == agent.agents["s"].question
    assert restored.agents["s"].asked == agent.agents["s"].asked


def test_bridge_restart_restores_the_saved_day(tmp_path):
    from part_b.session import Session  # B's checkpointing session
    from part_b.speech import Speech
    script = {"Lunch at 12 with Anna.": [slots("lunch", start_time="12:00", with_whom=["Anna"])]}
    session = Session(tmp_path, "sid", lambda: robot(script), "live", "spec")
    session.record("photo1", "photo", asdict(Seed("p1", "sharing a meal", ["plates"], ["dining room"])))
    for n, text in enumerate(("Emma", "Amsterdam.", "Lunch at 12 with Anna.")):
        session.turn(f"t{n}", Speech(text, text, None, "unknown", "keyboard"))
    before = session.data["day"]
    resumed = Session(tmp_path, "sid", lambda: robot({}), "live", "spec")  # the LLM now finds nothing
    assert resumed.agent.finalize("sid").day == before
    assert any(event.get("event_label") == "lunch" for event in before.values() if isinstance(event, dict))


def test_answer_about_something_else_keeps_the_photo_and_asks_again():
    agent = robot({
        "I woke up at 7.": [slots("waking up", "personal_care", start_time="07:00", how_long=10)],
        "I made lunch at 12:00.": [slots("making lunch", "meal", start_time="12:00", how_long=30)],
    })
    agent.on_photo("s", Seed("p1", "building a sandcastle", ["sandcastle"], ["beach"]))
    agent.on_turn("s", Turn("Emma"))
    question = PHOTO_QUESTION.format(label="building a sandcastle")
    assert agent.on_turn("s", Turn("Amsterdam.")).text.endswith(question)
    assert agent.on_turn("s", Turn("I woke up at 7.")).text == question  # not about the photo: asked again, once
    reply = agent.on_turn("s", Turn("I made lunch at 12:00."))
    snapshot = agent.finalize("s")
    photo = snapshot.day[snapshot.photo_events["p1"]]
    assert photo["event_label"] == "building a sandcastle" and photo["when"] == []
    labels = [e["event_label"] for k, e in snapshot.day.items() if k.startswith("event")]
    assert "making lunch" in labels
    assert reply.text == f"{ROUGH_DAY_INTRO} {MORNING}"  # then the photo round ends, the photo stays without a time


def test_two_untimed_photos_each_get_their_own_question():
    agent = robot({"I woke up at 7.": [slots("waking up", "personal_care", start_time="07:00", how_long=10)],
                   "That was at 10 with Anna.": [slots("sandcastle building", "activity", start_time="10:00",
                                                       with_whom=["Anna"])]})
    agent.on_photo("s", Seed("p1", "building a sandcastle", ["sandcastle"], ["beach"]))
    agent.on_photo("s", Seed("p2", "a picnic", ["basket"], ["park"]))
    agent.on_turn("s", Turn("Emma"))
    first = agent.on_turn("s", Turn("Amsterdam.")).text
    second = agent.on_turn("s", Turn("That was at 10 with Anna.")).text
    assert "You showed me 2 photos" in first
    assert first.endswith(PHOTO_QUESTION.format(label="building a sandcastle"))
    assert second == PHOTO_QUESTION.format(label="a picnic")


def test_photo_without_description_takes_the_answer_and_a_photo_is_asked_again_only_once():
    agent = robot({"I woke up at 7.": [slots("waking up", "personal_care", start_time="07:00", how_long=10)],
                   "We built a sandcastle at 10.": [slots("building a sandcastle", "activity", start_time="10:00")]})
    agent.on_photo("s", Seed("p1", "an activity in your photo", [], []))  # B's placeholder without Qwen
    agent.on_turn("s", Turn("Emma"))
    assert agent.on_turn("s", Turn("Amsterdam.")).text.endswith(PHOTO_QUESTION_NO_DETAILS)
    agent.on_turn("s", Turn("We built a sandcastle at 10."))
    snapshot = agent.finalize("s")
    assert snapshot.day[snapshot.photo_events["p1"]]["event_label"] == "building a sandcastle"

    other = robot({"I woke up at 7.": [slots("waking up", "personal_care", start_time="07:00", how_long=10)],
                   "Lunch at 12.": [slots("lunch", start_time="12:00", how_long=30)],
                   "Dinner at 7 pm.": [slots("dinner", start_time="19:00", how_long=60)]})
    other.on_photo("s", Seed("p1", "building a sandcastle", ["sandcastle"], ["beach"]))
    other.on_turn("s", Turn("Emma"))
    question = PHOTO_QUESTION.format(label="building a sandcastle")
    assert other.on_turn("s", Turn("Amsterdam.")).text.endswith(question)
    assert other.on_turn("s", Turn("I woke up at 7.")).text == question  # asked again once
    assert other.on_turn("s", Turn("Lunch at 12.")).text != question  # not a third time


def test_name_correction_two_answers_later_renames_the_photo_companion_not_an_older_one():
    # the photo event is the oldest in the timeline, so "the newest event with people" would pick Anna
    agent = robot({
        "I had breakfast at 7 with Anna.": [slots("breakfast", start_time="07:00", how_long=30, with_whom=["Anna"])],
        "That was at 11, a sandcastle with my cousin Mehmet.": [slots("building a sandcastle", "leisure",
                                                                      start_time="11:00", with_whom=["my cousin Mehmet"])],
        "Then we had lunch at a cafe.": [slots("lunch", where=["cafe"])],
    })
    agent.on_photo("s", Seed("p1", "building a sandcastle", ["sandcastle"], ["beach"]))
    for text in ("Emma", "Amsterdam.", "I had breakfast at 7 with Anna.",
                 "That was at 11, a sandcastle with my cousin Mehmet.", "Then we had lunch at a cafe."):
        agent.on_turn("s", Turn(text))
    assert agent.on_turn("s", Turn("Actually, his name is Murat.")).text.startswith("Thank you, Murat it is.")
    snapshot = agent.finalize("s")
    assert snapshot.day[snapshot.photo_events["p1"]]["with_whom"] == ["my cousin Murat"]
    assert [e["with_whom"] for k, e in snapshot.day.items() if k.startswith("event") and e["event_label"] == "breakfast"] == [["Anna"]]


def test_finalize_gives_the_course_format_with_coreference_chains():
    from cltl.day_agent.output import validate_day
    agent = robot({"That was dinner at 7 pm with Lotte.": [slots("pasta dinner", "meal", start_time="19:00",
                                                                 how_long=60, with_whom=["Lotte"])]})
    agent.on_photo("s", Seed("p1", "sharing a meal", ["plates"], ["dining room"]))
    agent.on_turn("s", Turn("Emma"))
    agent.on_turn("s", Turn("Amsterdam, the Netherlands."))
    agent.on_turn("s", Turn("That was dinner at 7 pm with Lotte."))
    snapshot = agent.finalize("s")
    assert validate_day(snapshot.day) == []
    chains = {chain["name"]: chain for chain in snapshot.day["coreference_chains"]}
    assert set(chains) == {"Emma", "Lotte"}
    dinner = next(key for key, event in snapshot.day.items() if key.startswith("event") and event["with_whom"])
    assert chains["Lotte"]["mentions"] == [{"event": dinner, "field": "with_whom", "mention": "Lotte"}]
    assert snapshot.photo_events["p1"] in snapshot.day  # the keys still match the photo map
