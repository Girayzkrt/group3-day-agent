"""The eval scripts (C3, C6, C7 and the course analyses) on small runs in a temp folder, without an LLM or models."""

import csv
import json
import os
import sys

import pytest

pytest.importorskip("scipy")  # the course scorer
EVAL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval")
sys.path.insert(0, EVAL_DIR)

import course  # noqa: E402
import scoring  # noqa: E402

from cltl.day_agent.agent import OPENING, _encode  # noqa: E402


def example_day():
    with open(course.example_days()[0]) as file:
        return json.load(file)


def signal(sid, who, text, start):
    return {"id": sid, "text": text, "time": {"start": start},
            "mentions": [{"annotations": [{"type": "ConversationalAgent", "value": who}]}]}


def test_scoring_a_perfect_and_an_empty_day():
    gold = example_day()
    perfect = scoring.summary(scoring.score_day(gold, gold))
    assert perfect["event_f1"] == 1.0 and perfect["filler_f1"] == 1.0
    empty = scoring.summary(scoring.score_day(gold, {}))
    assert empty["event_f1"] == 0.0 and empty["events"] == 0


def make_run(tmp_path, sid, gold, exported=True):
    run = tmp_path / "runs" / sid
    (run / "captures").mkdir(parents=True)
    state = {"agent": {"fields": {"trace": _encode([{"turn_id": 2, "question": OPENING, "kind": "name", "about": [],
                                                     "answer": "Emma", "added": {}, "filled": {}}])},
                       "events": {}}}
    session = {"day": gold, "agent_state": state, "photo_events": {}, "reply": {"finished": True},
               "inputs": [{"kind": "turn", "input": {"text": "Emma", "level": "high", "source": "local_whisper"},
                           "reply": {"text": "Where do you live?"}}]}
    (run / "session.json").write_text(json.dumps(session))
    if exported:
        (run / "day.json").write_text(json.dumps(gold))
        (run / "manifest.json").write_text(json.dumps({"dialogue_finished": True}))
        (run / "turns.json").write_text(json.dumps([{"turn": {"text": "Actually, it was Anna.", "level": "high",
                                                               "source": "local_whisper"},
                                                      "reply": {"text": "Thanks"}}]))
        emissor = run / "emissor" / sid
        emissor.mkdir(parents=True)
        (emissor / "text.json").write_text(json.dumps([
            signal("g", "LEOLANI", "Do you want to talk to me?", 0),  # the platform greeting: not ours
            signal("a", "LEOLANI", OPENING, 60000),
            signal("b", "SPEAKER", "Emma", 120000),
            signal("c", "LEOLANI", "Where do you live?", 180000)]))
    return run


def test_score_live_scores_a_run_and_writes_the_report_and_tables(tmp_path, monkeypatch):
    import score_live
    gold = example_day()
    persona = tmp_path / "live" / "emma"
    persona.mkdir(parents=True)
    (persona / "gold.json").write_text(json.dumps(gold))
    monkeypatch.setattr(score_live, "LIVE_DIR", str(tmp_path / "live"))
    monkeypatch.setattr(score_live, "OUTPUT_DIR", str(tmp_path / "output"))
    make_run(tmp_path, "s1", gold)
    make_run(tmp_path, "s2", gold, exported=False)
    rows = [score_live.score_run(sid, "emma", str(tmp_path / "runs")) for sid in ("s1", "s2")]
    score_live.update_tables(rows)
    assert rows[0]["event_f1"] == 1.0 and rows[0]["exported"] and not rows[1]["exported"]
    assert rows[0]["minutes"] == 2.0  # from our first line on, without the platform greeting
    assert rows[0]["corrections"] == 1
    out = tmp_path / "output" / "s1"
    assert (out / "day.json").exists() and (out / "emissor").exists() and not (out / "captures").exists()
    report = (out / "report.md").read_text()
    assert "## FN/FP per role" in report and "[name]" in report
    assert "Not exported" in (tmp_path / "output" / "s2" / "report.md").read_text()
    with open(tmp_path / "output" / "scores.csv") as file:
        assert [r["scenario_id"] for r in csv.DictReader(file)] == ["s1", "s2"]


def test_run_eval_tables_from_saved_rows(tmp_path, monkeypatch):
    import run_eval
    monkeypatch.setattr(run_eval, "OUTPUT_DIR", str(tmp_path))
    rows = [{"agent": agent, "day": "day1", "repeat": 1, "event_f1": f1, "filler_f1": f1 / 2, "turns": 40}
            for agent, f1 in (("ours", 0.8), ("hour_by_hour", 0.6), ("part_of_day", 0.5))]
    per_agent = run_eval.write_tables(rows)
    assert [r["agent"] for r in per_agent] == ["ours", "hour_by_hour", "part_of_day"]
    assert "| ours | 1 | 0.80" in (tmp_path / "results.md").read_text()
    assert [name for name, _ in run_eval.day_files(["emma"], False)] == ["day1_emma_student"]


def test_tables_build_without_results_and_with_them(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    import tables
    monkeypatch.setattr(tables, "OUTPUT", str(tmp_path))
    monkeypatch.setattr(tables, "FIGURES", str(tmp_path / "figures"))
    tables.main()
    assert "No results yet" in (tmp_path / "results.md").read_text()
    scoring.write_csv([{"agent": "ours", "day": "d", "event_f1": 0.7, "filler_f1": 0.5, "blanc": 0.3, "turns": 30}],
                      str(tmp_path / "eval" / "results.csv"))
    tables.main()
    assert (tmp_path / "figures" / "agents_scores.png").exists()


def test_course_analyses_read_our_turns_and_parse_the_judge(tmp_path):
    import course_analyses
    sid = "s1"
    make_run(tmp_path, sid, example_day())
    turns = course_analyses.read_turns(str(tmp_path / "runs" / sid / "emissor"), sid)
    assert [t[0] for t in turns] == ["a", "b", "c"]  # the platform greeting is skipped

    class Client:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    content = '{"coherence_score": 0.8, "explanation": "A fitting follow-up."}'
                    return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": content})})]})

    assert course_analyses.judge([{"role": "user", "content": "x"}], Client, "m") == \
        {"coherence_score": 0.8, "explanation": "A fitting follow-up."}
    rows = [{"Speaker": "LEOLANI", "llm_coherence": 0.8}, {"Speaker": "SPEAKER", "llm_coherence": None}]
    assert course_analyses.averages(sid, "llm_judge", rows) == [
        {"scenario_id": sid, "analysis": "llm_judge", "speaker": "LEOLANI", "score": "llm_coherence", "mean": 0.8,
         "turns": 1}]
