"""Tests for C: the course output format (output.py), coreference chains (coref.py) and BLANC (eval/blanc.py).
Offline: no LLM. The course scorer is the copy in eval/course_eval."""

import json
import os
import sys
from pathlib import Path

import pytest

from cltl.day_agent.coref import build_chains, find_entity, merge_aliases, mention_key, person_entities
from cltl.day_agent.output import (clean_list, order_when, order_where, to_course_day, to_minutes, validate_day)

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL_DIR))

import blanc as blanc_module  # noqa: E402  (eval/ is not a package)
import course  # noqa: E402

# Chains rebuilt without an LLM should stay this close to the GOLD chains (measured Dec 8: 0.81-1.00)
MIN_BLANC_REBUILT = 0.75


def event(label, when=(), who=("Emma",), with_whom=(), how_long=30, **roles):
    return {"event_type": roles.pop("event_type", "activity"), "event_label": label, "who": list(who),
            "what": roles.pop("what", []), "where": roles.pop("where", []), "when": list(when),
            "how_long": how_long, "with_what": roles.pop("with_what", []), "with_whom": list(with_whom), **roles}


def without_chains(day):
    return {key: value for key, value in day.items() if key != "coreference_chains"}


# ---------------------------------------------------------------------------------------------------------------------
# Single fields
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, minutes", [
    (45, 45), (30.0, 30), ("45 min", 45), ("1.5 hours", 90), ("1 hour 15 min", 75), ("2h", 120),
    ("", None), (None, None), (0, None), (True, None),
])
def test_to_minutes(value, minutes):
    assert to_minutes(value) == minutes


def test_clean_list_drops_empty_unknown_and_duplicates():
    assert clean_list(["kitchen", " Kitchen ", "", None, "unknown", "her  flat"]) == ["kitchen", "her flat"]
    assert clean_list("kitchen") == ["kitchen"]
    assert clean_list(None) == []


def test_when_most_specific_first_with_leading_zero():
    assert order_when(["morning", "in the morning", "7:30", "half past seven"]) == \
        ["07:30", "half past seven", "in the morning", "morning"]


def test_where_home_and_continent_last():
    assert order_where(["Europe", "Amsterdam", "kitchen", "Netherlands", "her flat"],
                       home="Amsterdam, the Netherlands") == ["kitchen", "her flat", "Amsterdam", "Netherlands", "Europe"]


# ---------------------------------------------------------------------------------------------------------------------
# A whole day
# ---------------------------------------------------------------------------------------------------------------------

def test_events_renumbered_in_time_order():
    day = {"event1": event("lunch", when=["12:30"]), "event2": event("breakfast", when=["morning"]),
           "event3": event("nap"), "event4": event("shower", when=["7:00"])}
    labels = [day_event["event_label"] for key, day_event in to_course_day(day).items() if key.startswith("event")]
    assert labels == ["breakfast", "shower", "lunch", "nap"]  # morning starts at 05:00; no time goes last


def test_renumber_false_keeps_keys_for_the_robot_photo_map():
    day = {"event1": event("lunch", when=["12:30"]), "event2": event("breakfast", when=["08:00"])}
    result = to_course_day(day, renumber=False)
    assert result["event1"]["event_label"] == "lunch" and result["event2"]["event_label"] == "breakfast"


def test_unknown_how_long_stays_null_and_extra_keys_are_kept():
    day = {"event1": event("photo walk", how_long=None, source="photo", photo={"id": "p1"})}
    result = to_course_day(day)["event1"]
    assert result["how_long"] is None and result["source"] == "photo" and result["photo"] == {"id": "p1"}
    assert validate_day(to_course_day(day)) == []


def test_empty_who_becomes_the_narrator():
    assert to_course_day({"event1": event("run", who=[])}, narrator="Emma")["event1"]["who"] == ["Emma"]


def test_validate_day_lists_problems():
    bad = {"event1": {"event_label": "", "who": "Emma", "when": ["morning", "07:30"], "how_long": "1 hour"}}
    problems = " | ".join(validate_day(bad))
    for expected in ["no what", "who is not a list", "how_long", "not ordered", "empty event_label"]:
        assert expected in problems
    assert validate_day({}) == ["no events"]


def test_gold_days_are_valid(example_day):
    assert validate_day(example_day) == []


def test_our_version_of_a_gold_day_is_valid(example_day):
    assert validate_day(to_course_day(without_chains(example_day))) == []


# ---------------------------------------------------------------------------------------------------------------------
# Coreference chains
# ---------------------------------------------------------------------------------------------------------------------

def chain_of(chains, mention):
    return next(chain for chain in chains if any(m["mention"] == mention for m in chain["mentions"]))


def test_aliases_and_titles_merge():
    day = {"event1": event("dinner", with_whom=["her flatmate Lotte"]), "event2": event("film", with_whom=["Lotte"]),
           "event3": event("lab", with_whom=["Dr. Bakker, the lab supervisor"]),
           "event4": event("meeting", with_whom=["Bakker"])}
    chains = build_chains(day, "Emma")
    assert chain_of(chains, "Lotte") is chain_of(chains, "her flatmate Lotte")
    assert chain_of(chains, "Bakker") is chain_of(chains, "Dr. Bakker, the lab supervisor")
    assert chain_of(chains, "Lotte")["description"] == "Emma's flatmate"


def test_ambiguous_alias_stays_apart():
    keys = [mention_key("Tom"), mention_key("Tom Smith"), mention_key("Tom Jones")]
    assert merge_aliases(keys)[mention_key("Tom")] == mention_key("Tom")


def test_narrator_chain_has_every_who_and_placeholders_are_skipped():
    day = {"event1": event("run"), "event2": event("talk", with_whom=["<PHOTO>", "Emma"]), "event3": event("sleep")}
    chains = build_chains(day)
    narrator = chain_of(chains, "Emma")
    assert narrator["entity_id"] == "emma" and len(narrator["mentions"]) == 4
    assert not any(m["mention"] == "<PHOTO>" for chain in chains for m in chain["mentions"])


@pytest.mark.parametrize("mention, kind", [
    ("her dog Max", "animal"), ("about 150 fellow students", "group"), ("two client representatives", "group"),
    ("her mother", "person"), ("Jonas", "person"),
])
def test_entity_type(mention, kind):
    assert chain_of(build_chains({"event1": event("x", with_whom=[mention])}, "Emma"), mention)["type"] == kind


def test_person_entities_for_photo_people():
    chains = build_chains({"event1": event("dinner", with_whom=["her flatmate Lotte", "Jonas"])}, "Emma")
    assert find_entity(chains, "Lotte") == chain_of(chains, "her flatmate Lotte")["entity_id"]
    assert person_entities(chains, {"p1": "Lotte", "p2": "Mila", "p3": ""}) == {"p1": find_entity(chains, "Lotte")}


def test_chains_point_at_existing_values(example_day):
    day = to_course_day(without_chains(example_day))
    assert day["coreference_chains"]
    assert not [problem for problem in validate_day(day) if problem.startswith("chain")]


# ---------------------------------------------------------------------------------------------------------------------
# With the course scorer (copy in eval/course_eval) and BLANC
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scorer():
    return course.scorer()


def test_scorer_copy_is_used(scorer):
    assert Path(scorer.__file__).is_relative_to(EVAL_DIR / "course_eval")


def test_rebuilt_gold_day_scores_like_gold(example_day, scorer):
    ours = to_course_day(without_chains(example_day))
    results = scorer.evaluate_day(example_day, ours, "jaccard")
    assert results["events"].f1 == pytest.approx(1.0)
    assert results["role_fillers"]["who"].f1 == pytest.approx(1.0)


def test_rebuilt_chains_blanc(example_day, scorer):
    ours = to_course_day(without_chains(example_day), renumber=False)
    alignment = scorer.evaluate_day(example_day, ours, "jaccard")["event_alignment"]
    assert blanc_module.blanc(example_day, ours, alignment, scorer.jaccard_match)["blanc"] >= MIN_BLANC_REBUILT


def test_blanc_perfect_and_all_merged(example_day, scorer):
    alignment = [(key, key) for key in example_day if key.startswith("event")]
    assert blanc_module.blanc(example_day, example_day, alignment, scorer.jaccard_match)["blanc"] == pytest.approx(1.0)
    merged = json.loads(json.dumps(example_day))
    mentions = [m for chain in merged["coreference_chains"] for m in chain["mentions"]]
    merged["coreference_chains"] = [{"entity_id": "everyone", "mentions": mentions}]
    assert blanc_module.blanc(example_day, merged, alignment, scorer.jaccard_match)["blanc"] < 0.75


# ---------------------------------------------------------------------------------------------------------------------
# More coreference cases found while writing the live personas
# ---------------------------------------------------------------------------------------------------------------------

def test_name_after_of_is_not_the_person():
    chain = chain_of(build_chains({"event1": event("meeting", with_whom=["the parents of Noah"])}, "Lisa"),
                     "the parents of Noah")
    assert chain["name"] == "parents of Noah" and chain["type"] == "group" and "Lisa" not in chain["description"]


def test_dutch_name_particles_stay_in_the_name():
    chains = build_chains({"event1": event("therapy", with_whom=["Mrs. de Boer, a patient with a new hip"]),
                           "event2": event("walk", with_whom=["Boer"])}, "Marco")
    chain = chain_of(chains, "Boer")
    assert chain["name"] == "Mrs. de Boer" and len(chain["mentions"]) == 2
    assert chain["description"] == "a patient with a new hip"


# ---------------------------------------------------------------------------------------------------------------------
# Live-test personas (eval/make_gold.py)
# ---------------------------------------------------------------------------------------------------------------------

import make_gold  # noqa: E402

PERSONA_DIRS = make_gold.persona_dirs()


def test_when_values_as_in_the_example_days(example_day):
    for key, day_event in example_day.items():
        if key.startswith("event"):
            assert make_gold.when_values(day_event["when"][0]) == day_event["when"]


@pytest.mark.parametrize("folder", PERSONA_DIRS, ids=os.path.basename)
def test_persona_gold_is_valid(folder):
    persona = make_gold.load_persona(folder)
    day = make_gold.gold_of(folder)
    assert validate_day(day) == []
    events = [value for key, value in day.items() if key.startswith("event")]
    assert 12 <= len(events) <= 20
    assert all(make_gold.values_of(value, "where")[-1] == "Europe" for value in events)  # photo gold included
    photos = [value for value in events if "photo" in value]
    assert len(photos) == 3
    for photo_event in photos:
        for role in photo_event["photo"]["fills"]:
            assert photo_event[role] == "<PHOTO>" and photo_event["photo"]["gold"][role]
    narrator = chain_of(day["coreference_chains"], persona["name"])
    assert len(narrator["mentions"]) == len(events)
    fields = {mention["field"] for chain in day["coreference_chains"] for mention in chain["mentions"]}
    assert "photo.gold.with_whom" in fields


def test_saved_persona_gold_is_up_to_date():
    """eval/live/<name>/gold.json must be regenerated (python eval/make_gold.py) after a CSV change."""
    for folder in PERSONA_DIRS:
        saved = json.loads(open(os.path.join(folder, make_gold.GOLD_FILE), encoding="utf-8").read())
        assert saved == make_gold.gold_of(folder), folder
