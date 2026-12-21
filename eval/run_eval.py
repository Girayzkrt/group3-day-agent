"""C3: the one-command eval loop. The course's simulated user tells each GOLD day to each agent, and every collected
day is scored with the course scorer (scoring.py): ours (DayAgent) against the two course example agents (the
DayInterviewer hour by hour and per part of the day).

    python eval/run_eval.py                                   # 3 agents x the 5 example days
    python eval/run_eval.py --agents ours --days emma fred    # a subset (day names contain these words)
    python eval/run_eval.py --personas                        # also the persona days in eval/live
    python eval/run_eval.py --repeat 3                        # each run 3 times (the simulated user varies)
    python eval/run_eval.py --table                           # only rebuild the tables from the saved runs

Each run is saved in output/eval/runs/<agent>/<day>_r<n>/ (collected.json, conversation.csv, turn_evaluation.csv,
scores.json) and skipped next time unless --force, so an interrupted loop continues where it stopped.
The tables: output/eval/results.csv (one row per run) and output/eval/results.md (per agent, mean over the runs, and
per day). The LLM is the local llama-server (DAY_AGENT_LLM_URL, default http://localhost:8080/v1) for the agents and
the simulated user alike. Expect a few minutes per run on a laptop.
"""

import argparse
import copy
import csv
import glob
import json
import os
import re
import sys
import time

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVAL_DIR)
import course  # noqa: E402
import scoring  # noqa: E402

course.load()

AGENTS = ["ours", "hour_by_hour", "part_of_day"]
OUTPUT_DIR = os.path.join(course.REPO_ROOT, "output", "eval")
RUNS_DIR = os.path.join(OUTPUT_DIR, "runs")
LIVE_DIR = os.path.join(EVAL_DIR, "live")
DEFAULT_URL = "http://localhost:8080/v1"
# The columns of the tables, in this order
TABLE_COLUMNS = ["event_f1", "filler_f1", "blanc", "who_f1", "what_f1", "with_what_f1", "with_whom_f1", "where_f1",
                 "when_f1", "how_long_f1", "turns", "correct_roles_per_user_turn", "minutes"]
# The course simulated user orders the events by the first value of "when", which must be a clock time (HH:MM)
CLOCK_TIME = re.compile(r"^\d{1,2}:\d{2}$")
# A start time written in a GOLD human_turn note, e.g. "[from 7:30am]"
FROM_NOTE = re.compile(r"\[from (\d{1,2})(?::(\d{2}))?\s*(am|pm)?\]", re.IGNORECASE)


def day_files(filters: list, personas: bool) -> list:
    """(name, path) of the GOLD days: the course example days, and the persona days with --personas."""
    days = [(os.path.splitext(os.path.basename(path))[0], path) for path in course.example_days()]
    if personas:
        days += [(f"persona_{os.path.basename(os.path.dirname(path))}", path)
                 for path in sorted(glob.glob(os.path.join(LIVE_DIR, "*", "gold.json")))]
    return [(name, path) for name, path in days if not filters or any(f.lower() in name.lower() for f in filters)]


def note_time(event: dict):
    """The start time (HH:MM) in the event's human_turn notes, or None."""
    for turn in event.get("human_turn") or []:
        found = FROM_NOTE.search(turn.get("utterance", ""))
        if found:
            hour, minute, half = int(found.group(1)), int(found.group(2) or 0), (found.group(3) or "").lower()
            if half == "pm" and hour < 12:
                hour += 12
            elif half == "am" and hour == 12:
                hour = 0
            return f"{hour:02d}:{minute:02d}"
    return None


def simulated_user_day(gold: dict) -> dict:
    """The day the simulated user tells: a copy of the GOLD day in which an event whose "when" does not start with a
    clock time gets the start time of its human_turn note in front. The GOLD day itself is scored unchanged."""
    day = copy.deepcopy(gold)
    for key, event in day.items():
        if not key.startswith("event") or not isinstance(event, dict):
            continue
        when = event.get("when") or []
        if when and CLOCK_TIME.match(str(when[0])):
            continue
        start = note_time(event)
        if start is None:
            raise ValueError(f"{key}: \"when\" does not start with a clock time and no start time is noted")
        event["when"] = [start] + list(when)
    return day


def make_agent(name: str, client, model: str, folder: str):
    if name == "ours":
        from cltl.day_agent.agent import DayAgent, LLMExtractor
        return DayAgent(LLMExtractor(client, model), output_folder=None)
    interviewer = course.day_interviewer()
    return interviewer.DayInterviewer(client, model, examples_folder=course.EXAMPLE_DAYS, output_folder=folder,
                                      part_of_day=name == "part_of_day")


def collected_day(name: str, agent) -> dict:
    if name == "ours":
        from cltl.day_agent.output import to_course_day
        return to_course_day(agent.day, narrator=agent.name, home=agent.home)
    day = dict(agent.day)
    try:
        day["coreference_chains"] = agent.get_coreference_chains()
    except Exception as error:  # the course agent saves its day without chains in that case too
        print(f"    no coreference chains: {error}")
    return day


def run_one(agent_name: str, day_name: str, gold_path: str, repeat: int, client, model: str, watch: bool) -> dict:
    folder = os.path.join(RUNS_DIR, agent_name, f"{day_name}_r{repeat}")
    os.makedirs(folder, exist_ok=True)
    with open(gold_path) as file:
        gold = json.load(file)
    simulated = course.simulated_user()
    user = simulated.SimulatedUser(client, model, simulated_user_day(gold))
    agent = make_agent(agent_name, client, model, folder)
    start = time.time()
    on_turn = (lambda speaker, text: print(f"    {speaker}: {text}", flush=True)) if watch else None
    conversation = simulated.run_interview(agent, user, on_turn=on_turn)
    minutes = round((time.time() - start) / 60, 1)
    day = collected_day(agent_name, agent)
    scores = scoring.score_day(gold, day)
    scoring.save_turn_rows(scores.pop("turn_rows"), os.path.join(folder, "turn_evaluation.csv"))
    with open(os.path.join(folder, "collected.json"), "w") as file:
        json.dump(day, file, indent=2, ensure_ascii=False)
    with open(os.path.join(folder, "conversation.csv"), "w", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Turn", "Turn nr.", "Speaker", "Response"])
        for i, (speaker, text) in enumerate(conversation):
            writer.writerow([f"turn{i + 1}", i, "AGENT" if speaker == "Agent" else speaker, text])
    # turns: the questions and answers of the conversation (the scorer's turn rows leave out turns without an event)
    result = {"agent": agent_name, "day": day_name, "repeat": repeat, "model": model, "minutes": minutes,
              **scoring.summary(scores), "turns": len(conversation)}
    with open(os.path.join(folder, "scores.json"), "w") as file:
        json.dump({**result, "scores": scores}, file, indent=2, ensure_ascii=False)
    return result


def saved_results() -> list:
    rows = []
    for path in sorted(glob.glob(os.path.join(RUNS_DIR, "*", "*", "scores.json"))):
        with open(path) as file:
            data = json.load(file)
        rows.append({key: value for key, value in data.items() if key != "scores"})
    return rows


def mean(values: list):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 3) if values else None


def write_tables(rows: list):
    scoring.write_csv(rows, os.path.join(OUTPUT_DIR, "results.csv"))
    agents = [a for a in AGENTS if any(r["agent"] == a for r in rows)]
    per_agent = [{"agent": agent, "runs": sum(1 for r in rows if r["agent"] == agent),
                  **{column: mean([r.get(column) for r in rows if r["agent"] == agent]) for column in TABLE_COLUMNS}}
                 for agent in agents]
    days = list(dict.fromkeys(r["day"] for r in rows))
    lines = ["# Simulated evaluation (C3)", "",
             "The course's simulated user tells each GOLD day; the course scorer in jaccard mode. Means over all runs "
             "of an agent; `turns` counts the questions and answers, `correct_roles_per_user_turn` is what each "
             "answer yields.", "", "## Per agent", ""]
    lines += scoring.markdown_table(per_agent, ["agent", "runs"] + TABLE_COLUMNS)
    for column in ("event_f1", "filler_f1", "turns"):
        lines += ["", f"## {column} per day", ""]
        table = [{"day": day, **{agent: mean([r.get(column) for r in rows if r["agent"] == agent and r["day"] == day])
                                 for agent in agents}} for day in days]
        lines += scoring.markdown_table(table, ["day"] + agents)
    with open(os.path.join(OUTPUT_DIR, "results.md"), "w") as file:
        file.write("\n".join(lines) + "\n")
    scoring.write_csv(per_agent, os.path.join(OUTPUT_DIR, "results_per_agent.csv"))
    return per_agent


def main():
    parser = argparse.ArgumentParser(description="Simulated user x (ours, hour by hour, part of day) -> course scorer")
    parser.add_argument("--agents", nargs="+", choices=AGENTS, default=AGENTS)
    parser.add_argument("--days", nargs="+", default=[], help="only days whose name contains one of these words")
    parser.add_argument("--personas", action="store_true", help="also the persona days in eval/live")
    parser.add_argument("--repeat", type=int, default=1, help="runs per agent and day")
    parser.add_argument("--url", default=os.environ.get(course.LLM_URL_ENV) or DEFAULT_URL)
    parser.add_argument("--force", action="store_true", help="run again even when a run is saved")
    parser.add_argument("--watch", action="store_true", help="print the conversations")
    parser.add_argument("--table", action="store_true", help="only rebuild the tables from the saved runs")
    args = parser.parse_args()
    if not args.table:
        from openai import OpenAI
        client = OpenAI(base_url=args.url, api_key=os.environ.get(course.LLM_TOKEN_ENV) or "none")
        model = client.models.list().data[0].id
        for day_name, path in day_files(args.days, args.personas):
            for agent_name in args.agents:
                for repeat in range(1, args.repeat + 1):
                    saved = os.path.join(RUNS_DIR, agent_name, f"{day_name}_r{repeat}", "scores.json")
                    if os.path.exists(saved) and not args.force:
                        print(f"{agent_name:13} {day_name} r{repeat}: saved, skipped")
                        continue
                    print(f"{agent_name:13} {day_name} r{repeat} ...", flush=True)
                    row = run_one(agent_name, day_name, path, repeat, client, model, args.watch)
                    print(f"{'':13} event F1 {row['event_f1']:.2f} · filler F1 {row['filler_f1']:.2f} · "
                          f"{row['turns']} turns · {row['minutes']} min", flush=True)
    rows = saved_results()
    if not rows:
        print("No saved runs yet.")
        return
    for row in write_tables(rows):
        print(f"{row['agent']:13} runs {row['runs']} · event F1 {row['event_f1']} · filler F1 {row['filler_f1']} · "
              f"turns {row['turns']}")
    print(f"tables: {os.path.join(OUTPUT_DIR, 'results.md')}")


if __name__ == "__main__":
    main()
