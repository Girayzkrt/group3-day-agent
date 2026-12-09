"""C6: scores the live robot runs against the persona GOLD days.

    python eval/score_live.py <scenario id> [<scenario id> ...]     # persona from eval/live/runs.csv
    python eval/score_live.py <scenario id> --persona damla
    python eval/score_live.py --all                                  # every run in runs.csv with a scenario id

A run is the folder runs/<scenario id>/ that the bridge writes and `python -m part_b export` completes (day.json,
turns.json, photos.json, manifest.json, emissor/). A run that was not exported is scored from the day in its
session.json, and the report says so.

For each run, output/live/<scenario id>/ gets a copy of the run (without the bridge's captures) and:
- scores.json: the course scorer (events, roles, role fillers; jaccard and exact), BLANC, the turn effectiveness
- turn_evaluation.csv: what each answer yields, in the course's CSV format (plots in ma-communicative-robots)
- report.md: scores, FN/FP per role, efficiency, GOLD events found or missed, collected events without a GOLD match,
  duplicates, the role mismatches per aligned event, and the turn trace
output/live/scores.csv and output/live/role_errors.csv hold one row per run (per role) for the tables (tables.py).
"""

import argparse
import csv
import json
import os
import re
import shutil
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVAL_DIR)
import course  # noqa: E402
import scoring  # noqa: E402

course.load()
from cltl.day_agent.agent import OPENING, _decode  # noqa: E402
from cltl.day_agent.confirmation import is_correction  # noqa: E402

LIVE_DIR = os.path.join(EVAL_DIR, "live")
RUNS_CSV = os.path.join(LIVE_DIR, "runs.csv")
DEFAULT_RUNS = os.path.join(course.REPO_ROOT, "runs")
OUTPUT_DIR = os.path.join(course.REPO_ROOT, "output", "live")
# Not copied to output/live: the bridge's raw copies of the bus signals, only needed to rebuild an export
NOT_COPIED = {"captures"}
# A collected event that is not aligned but is this similar to an aligned GOLD event counts as a duplicate of it
DUPLICATE_SIMILARITY = 0.55  # the scorer's EVENT_THRESHOLD


# ---------------------------------------------------------------------------------------------------------------------
# Reading a run
# ---------------------------------------------------------------------------------------------------------------------

def unpack(value):
    """The bridge saves the agent state partly in the agent's own encoding (dicts as pairs, sets, tuples): plain
    values, whichever parts are encoded."""
    if isinstance(value, dict) and ({"pairs", "set", "tuple"} & set(value)) and len(value) == 1:
        return _decode(value)
    if isinstance(value, dict):
        return {key: unpack(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unpack(item) for item in value]
    return value


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as file:
        return json.load(file)


def run_log() -> dict:
    """scenario id -> row of eval/live/runs.csv."""
    if not os.path.exists(RUNS_CSV):
        return {}
    with open(RUNS_CSV, newline="") as file:
        return {row["scenario_id"].strip(): row for row in csv.DictReader(file) if row.get("scenario_id", "").strip()}


def find_run(sid: str, runs: str) -> str:
    for folder in (os.path.join(runs, sid), os.path.join(OUTPUT_DIR, sid)):
        if os.path.exists(os.path.join(folder, "session.json")) or os.path.exists(os.path.join(folder, "day.json")):
            return folder
    raise FileNotFoundError(f"No run {sid} in {runs} or {OUTPUT_DIR}")


def load_run(folder: str) -> dict:
    sid = os.path.basename(os.path.normpath(folder))
    session = read_json(os.path.join(folder, "session.json"), {})
    day = read_json(os.path.join(folder, "day.json"))
    exported = day is not None and os.path.exists(os.path.join(folder, "manifest.json"))
    if day is None:
        day = session.get("day", {})
    agent = unpack((session.get("agent_state") or {}).get("agent") or {})
    fields = agent.get("fields", {})
    events = agent.get("events") or (fields.get("timeline") or {}).get("events") or {}
    return {"sid": sid, "folder": folder, "day": day, "exported": exported, "session": session,
            "trace": fields.get("trace", []), "labels": {key: event.get("event_label", "") for key, event in events.items()
                                                         if isinstance(event, dict)},
            "turns": read_json(os.path.join(folder, "turns.json"))
            or [{"turn": row["input"], "reply": row["reply"]} for row in session.get("inputs", [])
                if row.get("kind") == "turn"],
            "manifest": read_json(os.path.join(folder, "manifest.json"), {}),
            "signals": read_json(os.path.join(folder, "emissor", sid, "text.json"), [])}


# ---------------------------------------------------------------------------------------------------------------------
# Efficiency
# ---------------------------------------------------------------------------------------------------------------------

def speaker(signal: dict):
    for mention in signal.get("mentions", []):
        for annotation in mention.get("annotations", []):
            if annotation.get("type") == "ConversationalAgent":
                return annotation.get("value")
    return None


def signal_text(signal: dict) -> str:
    return signal.get("text") or "".join(signal.get("seq", []))


def conversation_signals(signals: list) -> list:
    """The text signals from our agent's first line on: the platform's greeting before it is not our conversation."""
    signals = sorted(signals, key=lambda s: (s.get("time") or {}).get("start", 0))
    start = next((i for i, s in enumerate(signals) if signal_text(s).startswith(OPENING[:40])), 0)
    return signals[start:]


def efficiency(run: dict) -> dict:
    turns = [row["turn"] for row in run["turns"]]
    replies = [row.get("reply", {}).get("text", "") for row in run["turns"]]
    levels = {}
    for turn in turns:
        levels[turn.get("level", "unknown")] = levels.get(turn.get("level", "unknown"), 0) + 1
    sources = {}
    for turn in turns:
        sources[turn.get("source", "unknown")] = sources.get(turn.get("source", "unknown"), 0) + 1
    signals = conversation_signals(run["signals"])
    times = [(s.get("time") or {}).get("start") for s in signals if (s.get("time") or {}).get("start")]
    kinds = {}
    for entry in run["trace"]:
        kind = (entry.get("kind") or "?").split(":")[0]
        kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "answers": len(turns),
        "minutes": round((max(times) - min(times)) / 60000, 1) if len(times) > 1 else None,
        "corrections": sum(1 for turn in turns if is_correction(turn.get("text", ""))),
        "repeated_questions": sum(1 for a, b in zip(replies, replies[1:]) if a and a == b),
        "answers_without_effect": sum(1 for e in run["trace"] if not e.get("added") and not e.get("filled")),
        "confidence_levels": levels,
        "input_sources": sources,
        "question_kinds": kinds,
        "finished": run["manifest"].get("dialogue_finished", run["session"].get("reply", {}).get("finished")),
        "photos": len(run["session"].get("photo_events", {})),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------------

def duplicates(gold: dict, day: dict, alignment: list) -> list:
    """Collected events that are not aligned but look like an aligned GOLD event: (system key, GOLD key)."""
    scorer = course.scorer()
    gold_events, system_events = scoring.events_of(gold), scoring.events_of(day)
    aligned_system = {pair["system"] for pair in alignment}
    aligned_gold = {pair["gold"] for pair in alignment}
    result = []
    for key, event in system_events.items():
        if key in aligned_system:
            continue
        best = max(((scorer.get_event_similarity(gold_event, event, scoring.MODE), gold_key)
                    for gold_key, gold_event in gold_events.items()), default=(0, None))
        if best[0] >= DUPLICATE_SIMILARITY and best[1] in aligned_gold:
            result.append((key, best[1]))
    return result


def first(values, empty="none"):
    return values[0] if values else empty


def describe_entry(entry: dict, labels: dict) -> str:
    def label(event_id):
        return f'{event_id} "{labels[event_id]}"' if event_id in labels else event_id

    about = ", ".join(label(i) for i in entry.get("about") or [])
    parts = [f"[{entry.get('kind') or '?'}{' ' + about if about else ''}]"]
    parts += [f"+ {label(event_id)}" for event_id in entry.get("added") or {}]
    parts += [f"filled {', '.join(roles)} in {label(event_id)}" for event_id, roles in (entry.get("filled") or {}).items()]
    if not entry.get("added") and not entry.get("filled"):
        parts.append("nothing new")
    return " · ".join(parts)


def report(run: dict, persona: str, gold: dict, scores: dict, effort: dict) -> str:
    row = scoring.summary(scores)
    gold_events, system_events = scoring.events_of(gold), scoring.events_of(run["day"])
    alignment = scores["event_alignment"]
    by_gold = {pair["gold"]: pair for pair in alignment}
    lines = [f"# Live run {run['sid']} ({persona})", ""]
    if not run["exported"]:
        lines += ["**Not exported:** scored from the day in session.json; no EMISSOR scenario, so no duration.", ""]
    lines += [f"{effort['answers']} answers · {effort['minutes'] if effort['minutes'] is not None else '?'} minutes · "
              f"{len(system_events)} collected events · {len(gold_events)} GOLD events · "
              f"finished by the agent: {'yes' if effort['finished'] else 'no'}", "",
              "## Scores (course scorer, jaccard)", "",
              f"**Events** P {row['event_p']:.2f} · R {row['event_r']:.2f} · F1 {row['event_f1']:.2f}  ",
              f"**Roles F1** {row['role_f1']:.2f} · **Role fillers F1** {row['filler_f1']:.2f} "
              f"(exact {row['filler_f1_exact']:.2f})  ",
              f"**BLANC** {row['blanc']:.2f}  " if row["blanc"] is not None else "**BLANC** n/a  ",
              f"**Per answer** {row['correct_roles_per_user_turn']:.2f} correct roles, "
              f"{row['correct_events_per_user_turn']:.2f} correct events", "",
              "## FN/FP per role", ""]
    lines += scoring.markdown_table(scoring.role_errors(scores), ["role", "filler_tp", "filler_fp", "filler_fn",
                                                                   "filler_f1", "role_fp", "role_fn"])
    lines += ["", "## Efficiency", "",
              f"- corrections by the tester: {effort['corrections']}",
              f"- repeated questions: {effort['repeated_questions']}",
              f"- answers that added or filled nothing: {effort['answers_without_effect']}",
              f"- speech confidence: {effort['confidence_levels']}",
              f"- input: {effort['input_sources']}",
              f"- questions by kind: {effort['question_kinds']}",
              "", "## GOLD events", "", "| GOLD | Label | Type | Found as | Type right | Similarity |",
              "|---|---|---|---|---|---|"]
    for key, event in gold_events.items():
        pair = by_gold.get(key)
        if not pair:
            lines.append(f"| {key} {first(event['when'])} | {event['event_label']} | {event['event_type']} | "
                         f"**missed** | | |")
            continue
        system = system_events[pair["system"]]
        right = "yes" if system.get("event_type") == event.get("event_type") else f"no ({system.get('event_type')})"
        lines.append(f"| {key} {first(event['when'])} | {event['event_label']} | {event['event_type']} | "
                     f"{pair['system']} \"{system.get('event_label', '')}\" {first(system.get('when'), '')} | {right} | "
                     f"{pair['similarity']:.2f} |")
    dups = duplicates(gold, run["day"], alignment)
    lines += ["", "## Duplicates", ""]
    lines += [f"- {key} \"{system_events[key].get('event_label', '')}\" looks like {gold_key} "
              f"\"{gold_events[gold_key]['event_label']}\", which is already matched" for key, gold_key in dups] or ["None."]
    unmatched = [key for key in system_events if key not in {p["system"] for p in alignment} and key not in dict(dups)]
    lines += ["", "## Collected events without a GOLD match", ""]
    lines += [f"- {key} \"{system_events[key].get('event_label', '')}\" ({system_events[key].get('event_type')}, "
              f"{first(system_events[key].get('when'), 'no time')})" for key in unmatched] or ["None."]
    lines += ["", "## Role mismatches per aligned event", ""]
    lines += [f"- {pair['gold']} → {pair['system']}: {pair['comment']}" for pair in alignment if pair.get("comment")] \
        or ["None."]
    lines += ["", "## Turn trace", ""]
    if not run["trace"]:
        lines.append("No trace in session.json.")
    for entry in run["trace"]:
        lines.append(f"- **{entry.get('turn_id')}** {entry.get('question', '')}  \n  _{entry.get('answer', '')}_  \n  "
                     + describe_entry(entry, run["labels"]))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def copy_run(run: dict, out: str):
    """The run's files into output/live/<sid>/, without the captures (skipped when the run is already there)."""
    if os.path.abspath(run["folder"]) == os.path.abspath(out):
        return
    os.makedirs(out, exist_ok=True)
    for name in os.listdir(run["folder"]):
        if name in NOT_COPIED or name.startswith("."):
            continue
        source, target = os.path.join(run["folder"], name), os.path.join(out, name)
        if os.path.isdir(source):
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)


def score_run(sid: str, persona: str, runs: str, log_row: dict = None, copy: bool = True) -> dict:
    run = load_run(find_run(sid, runs))
    gold = read_json(os.path.join(LIVE_DIR, persona, "gold.json"))
    if gold is None:
        raise FileNotFoundError(f"No GOLD day eval/live/{persona}/gold.json")
    scores = scoring.score_day(gold, run["day"])
    effort = efficiency(run)
    out = os.path.join(OUTPUT_DIR, sid)
    if copy:
        copy_run(run, out)
    os.makedirs(out, exist_ok=True)
    scoring.save_turn_rows(scores.pop("turn_rows"), os.path.join(out, "turn_evaluation.csv"))
    with open(os.path.join(out, "scores.json"), "w") as file:
        json.dump({"scenario_id": sid, "persona": persona, "exported": run["exported"], "efficiency": effort,
                   **scores}, file, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "report.md"), "w") as file:
        file.write(report(run, persona, gold, scores, effort))
    log_row = log_row or {}
    return {"scenario_id": sid, "run_id": log_row.get("run_id", ""), "label": log_row.get("label", "live"),
            "persona": persona, "exported": run["exported"], "answers": effort["answers"],
            "minutes": effort["minutes"], "corrections": effort["corrections"],
            "ended": log_row.get("ended", ""), **scoring.summary(scores),
            "_roles": scoring.role_errors(scores)}


def update_tables(rows: list):
    """Adds the rows to output/live/scores.csv and role_errors.csv, replacing earlier rows of the same runs."""
    def merge(path, new_rows):
        old = []
        if os.path.exists(path):
            with open(path, newline="") as file:
                old = [r for r in csv.DictReader(file) if r["scenario_id"] not in {n["scenario_id"] for n in new_rows}]
        scoring.write_csv(old + new_rows, path)

    merge(os.path.join(OUTPUT_DIR, "scores.csv"), [{k: v for k, v in r.items() if k != "_roles"} for r in rows])
    merge(os.path.join(OUTPUT_DIR, "role_errors.csv"),
          [{"scenario_id": r["scenario_id"], "persona": r["persona"], **role} for r in rows for role in r["_roles"]])


def main():
    parser = argparse.ArgumentParser(description="Score live robot runs against the persona GOLD days (C6)")
    parser.add_argument("scenarios", nargs="*", help="scenario ids (folders in runs/)")
    parser.add_argument("--persona", help="persona folder in eval/live, if the run is not in runs.csv")
    parser.add_argument("--all", action="store_true", help="every run in eval/live/runs.csv with a scenario id")
    parser.add_argument("--runs", default=DEFAULT_RUNS, help="the bridge's runs folder (default: runs/)")
    parser.add_argument("--no-copy", action="store_true", help="do not copy the runs into output/live")
    args = parser.parse_args()
    log = run_log()
    scenarios = list(args.scenarios) + ([sid for sid in log if sid not in args.scenarios] if args.all else [])
    if not scenarios:
        parser.error("give scenario ids or --all")
    rows = []
    for sid in scenarios:
        persona = args.persona or log.get(sid, {}).get("persona", "").strip().lower()
        if not persona:
            print(f"{sid}: no persona (add the run to runs.csv or pass --persona)", file=sys.stderr)
            continue
        persona = re.sub(r"\W", "", persona)
        try:
            row = score_run(sid, persona, args.runs, log.get(sid), copy=not args.no_copy)
        except (FileNotFoundError, ValueError) as error:
            print(f"{sid}: {error}", file=sys.stderr)
            continue
        rows.append(row)
        print(f"{sid} ({persona}): event F1 {row['event_f1']:.2f} · filler F1 {row['filler_f1']:.2f} · "
              f"BLANC {row['blanc'] if row['blanc'] is not None else 'n/a'} · {row['answers']} answers"
              f"{'' if row['exported'] else ' · NOT EXPORTED'}")
        print(f"  report: {os.path.join(OUTPUT_DIR, sid, 'report.md')}")
    if rows:
        update_tables(rows)


if __name__ == "__main__":
    main()
