from dataclasses import dataclass, field

from cltl.day_agent.agent import OPENING, PHOTO_QUESTION
from cltl.day_agent.robot_agent import RobotDayAgent

from test_agent import ScriptedExtractor, slots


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
    agent.on_turn("s", Turn("Amsterdam, the Netherlands."))
    assert agent.on_turn("s", Turn("I woke up at 7.")).text == PHOTO_QUESTION.format(label="sharing a meal")
    agent.on_turn("s", Turn("That was dinner at 7 pm with Lotte."))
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
