from cltl.day_agent.agent import DayAgent
from cltl.day_agent.confirmation import confirmation_style, echo_text, is_correction
from cltl.day_agent.timeline import Event

from tests.test_agent import ScriptedExtractor, no_rough_day, slots  # noqa: F401 (fixture)

# every detail role filled, so no detail question (A3) is added to the questions these tests check
DETAILS = dict(what=["toast"], with_whom=["Lotte"], with_what=["plate"])


def breakfast():
    return Event(event_type="meal", event_label="breakfast", when=["08:00", "8 o'clock", "morning"],
                 where=["kitchen", "flat"])


def test_style_per_confidence():
    assert confirmation_style("low") == "explicit"
    assert confirmation_style("medium") == "implicit"
    assert confirmation_style("high") == confirmation_style("very_high") == "none"
    assert confirmation_style(None) == "none"  # the simulated user gives no confidence


def test_echo_only_time_and_place():
    event = breakfast()
    event.what = ["toast"]
    assert echo_text([(event, ["when", "where"])], "implicit") == "Breakfast at 8 o'clock in kitchen."
    assert echo_text([(event, ["when"])], "explicit") == "Did I get that right: breakfast at 8 o'clock?"
    assert echo_text([(event, ["when"])], "none") == ""


def test_correction_cues():
    assert is_correction("No, it was nine.")
    assert is_correction("Actually at half past eight")
    assert is_correction("I said the office, not the kitchen")
    assert not is_correction("Yes, and then I cycled to work.")


def agent_with(script):
    agent = DayAgent(ScriptedExtractor(script), output_folder=None, ask_home=False)
    agent.start()
    agent.respond("Emma")
    return agent


def test_medium_confidence_echoes_in_front_of_the_next_question():
    agent = agent_with({"Breakfast at 8 in the kitchen.": [
        slots("breakfast", start_time="08:00", how_long=20, where=["kitchen"], **DETAILS)]})
    question = agent.respond("Breakfast at 8 in the kitchen.", confidence="medium")
    assert question == "Breakfast at 8 o'clock in kitchen. And what did you do after breakfast, around 08:20?"


def test_high_confidence_does_not_echo():
    agent = agent_with({"Breakfast at 8 in the kitchen.": [
        slots("breakfast", start_time="08:00", how_long=20, where=["kitchen"], **DETAILS)]})
    assert agent.respond("Breakfast at 8 in the kitchen.", confidence="high") == \
        "And what did you do after breakfast, around 08:20?"


def test_correction_overwrites_echoed_time_but_not_other_roles():
    agent = agent_with({
        "Breakfast at 5 with toast.": [slots("breakfast", start_time="05:00", how_long=20, what=["toast"])],
        "No, it was at 9.": [slots("breakfast", start_time="09:00", what=["jam"])],
    })
    agent.respond("Breakfast at 5 with toast.", confidence="low")
    assert agent.question == "Did I get that right: breakfast at 5 o'clock?"
    agent.respond("No, it was at 9.")
    assert len(agent.day) == 1  # corrected, not a second breakfast
    event = agent.day["event1"]
    assert event["when"][0] == "09:00" and event["how_long"] == 20
    assert event["what"] == ["toast", "jam"]  # not an echoed role: only added to, never overwritten
    assert [t["turn_id"] for t in event["human_turn"]] == [4, 6]


def test_explicit_confirmation_then_yes_goes_on():
    agent = agent_with({"Breakfast at 8.": [slots("breakfast", start_time="08:00", how_long=20)]})
    assert agent.respond("Breakfast at 8.", confidence="low") == "Did I get that right: breakfast at 8 o'clock?"
    assert agent.respond("Yes.", confidence="high") == "And what did you do after breakfast, around 08:20?"


# ---------------------------------------------------------------- name corrections

from cltl.day_agent.confirmation import parse_name_correction, replace_name


def test_parse_name_correction():
    assert parse_name_correction("Actually, her name is Alice.") == (None, "Alice", False)
    assert parse_name_correction("No, not Anna, I meant Alice.") == ("Anna", "Alice", False)
    assert parse_name_correction("Sorry, my name is Emma.") == (None, "Emma", True)
    assert parse_name_correction("Her name is Alice.") is None  # no correction cue: a normal answer
    assert parse_name_correction("No, it was at nine.") is None


def test_replace_name():
    assert replace_name("her friend Anna", None, "Alice") == "her friend Alice"
    assert replace_name("the person on the left", None, "Alice") == "Alice"
    assert replace_name("Anna and Tom", "Anna", "Alice") == "Alice and Tom"


def test_name_correction_replaces_the_person_of_the_last_answer():
    agent = agent_with({
        "Lunch at 12 with my friend Anna.": [slots("lunch", start_time="12:00", how_long=30, with_whom=["my friend Anna"],
                                                   **{k: v for k, v in DETAILS.items() if k != "with_whom"})],
        "Actually, her name is Alice.": [slots("lunch", with_whom=["Alice"])],
    })
    agent.respond("Lunch at 12 with my friend Anna.")
    reply = agent.respond("Actually, her name is Alice.")
    assert reply.startswith("Thank you, Alice it is.")
    assert agent.day["event1"]["with_whom"] == ["my friend Alice"]
    assert len(agent.day) == 1


def test_name_correction_renames_the_person_just_mentioned_not_an_older_one():
    # the extractor also returned breakfast (with Lotte) for the lunch answer: Anna must be renamed, not Lotte
    rest = {k: v for k, v in DETAILS.items() if k != "with_whom"}
    agent = agent_with({
        "Breakfast at 8 with Lotte.": [slots("breakfast", start_time="08:00", how_long=20, with_whom=["Lotte"], **rest)],
        "At noon I had lunch with my friend Anna.": [
            slots("breakfast", with_whom=["Lotte"]),
            slots("lunch", start_time="12:00", how_long=30, with_whom=["friend Anna"], **rest)],
        "Actually, her name is Alice.": [],
    })
    agent.respond("Breakfast at 8 with Lotte.")
    agent.respond("At noon I had lunch with my friend Anna.")
    agent.respond("Actually, her name is Alice.")
    assert agent.day["event1"]["with_whom"] == ["Lotte"]
    assert agent.day["event2"]["with_whom"] == ["friend Alice"]


def test_name_correction_finds_the_person_named_two_answers_back():
    agent = DayAgent(ScriptedExtractor({
        "Breakfast at 7 with Anna.": [slots("breakfast", start_time="07:00", with_whom=["Anna"])],
        "At 11 we built a sandcastle with my cousin Mehmet.": [slots("building a sandcastle", "leisure",
                                                                    start_time="11:00", with_whom=["my cousin Mehmet"])],
        "Then we had lunch at a cafe.": [slots("lunch", where=["cafe"])],
    }), output_folder=None)
    agent.start()
    for text in ("Emma", "Amsterdam.", "Breakfast at 7 with Anna.", "At 11 we built a sandcastle with my cousin Mehmet.",
                 "Then we had lunch at a cafe."):
        agent.respond(text)
    assert agent.respond("Actually, his name is Murat.").startswith("Thank you, Murat it is.")
    people = {e.event_label: e.with_whom for e in agent.timeline.events.values()}
    assert people["breakfast"] == ["Anna"] and people["building a sandcastle"] == ["my cousin Murat"]
