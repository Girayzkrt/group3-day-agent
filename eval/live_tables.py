"""C7: the tables of the persona runs, from the saved scores. Two separate files:

- output/live/tables.md: the runs in eval/live/runs.csv (the robot session: live and typed runs), from
  output/live/<scenario id>/scores.json (score_live.py)
- output/eval/tables.md: the runs of run_eval.py (the course's simulated user), from
  output/eval/runs/<agent>/<day>_r<n>/scores.json, with the number of failed event extractions per run from the logs
  in output/eval/logs/

    python eval/live_tables.py

Precision, recall and F1 are computed from the raw TP/FP/FN counts and rounded once, so they do not carry the
3-decimal rounding of the saved scores. The per-event role scores use the course scorer's evaluate_role on the
alignment saved in scores.json; their totals are checked against the saved role-filler counts.
"""

import csv
import glob
import json
import os
import re
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVAL_DIR)
import course  # noqa: E402
import run_eval  # noqa: E402
import score_live  # noqa: E402
import scoring  # noqa: E402

REPO_ROOT = course.REPO_ROOT
LIVE_OUT = os.path.join(REPO_ROOT, "output", "live")
EVAL_OUT = os.path.join(REPO_ROOT, "output", "eval")
LOGS = os.path.join(EVAL_OUT, "logs")
RUNS_CSV = os.path.join(EVAL_DIR, "live", "runs.csv")
ROLES = scoring.ROLES
MODE = scoring.MODE
# Persona order in the tables; personas not listed come after them
PERSONA_ORDER = ["jan", "marieke", "kofi"]
LABEL_ORDER = ["live", "simulated"]
LABEL_NAMES = {"simulated": "simulated (typed)"}
AGENT_ORDER = ["ours", "hour_by_hour", "part_of_day"]
# Counted per run in the run_eval.py logs: our agent's message when the LLM answer could not be read as events
EXTRACTION_WARNING = "Could not extract the events"
RUN_START = re.compile(r"^(\S+)\s+(\S+) r(\d+) \.\.\.$")
# Below this, a count is taken as a whole number when printed
TOLERANCE = 1e-6


# ---------------------------------------------------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------------------------------------------------

def prf(tp, fp, fn) -> tuple:
    """Precision, recall, F1 from the raw counts (None when undefined)."""
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return p, r, f


def dec(value, places=2) -> str:
    return "n/a" if value is None else f"{value:.{places}f}"


def count(value) -> str:
    return str(int(round(value))) if abs(value - round(value)) < TOLERANCE else f"{value:.2f}"


def counts_row(table: dict) -> list:
    tp, fp, fn = table["tp"], table["fp"], table["fn"]
    return [count(tp), count(fp), count(fn), *[dec(x) for x in prf(tp, fp, fn)]]


def table(header: list, rows: list) -> list:
    return (["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
            + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows])


def blanc_value(scores: dict) -> str:
    return dec(scores.get("blanc"), 3)


# ---------------------------------------------------------------------------------------------------------------------
# Per-run tables (both files)
# ---------------------------------------------------------------------------------------------------------------------

def types_found(gold: dict, day: dict, alignment: list) -> tuple:
    gold_events, system_events = scoring.events_of(gold), scoring.events_of(day)
    aligned = {pair["gold"]: pair["system"] for pair in alignment}
    types = {}
    for key, event in gold_events.items():
        row = types.setdefault(event.get("event_type") or "(none)", {"gold": 0, "found": 0, "type_right": 0})
        row["gold"] += 1
        if key in aligned:
            row["found"] += 1
            row["type_right"] += system_events[aligned[key]].get("event_type") == event.get("event_type")
    unmatched = {}
    for key, event in system_events.items():
        if key not in aligned.values():
            name = event.get("event_type") or "(none)"
            unmatched[name] = unmatched.get(name, 0) + 1
    return types, unmatched


def roles_per_event(gold: dict, day: dict, scores: dict, problems: list, name: str) -> list:
    scorer = course.scorer()
    gold_events, system_events = scoring.events_of(gold), scoring.events_of(day)
    gold_entities, system_entities = scorer.Entities(gold), scorer.Entities(day)
    entities = (gold_entities, system_entities, scorer.align_entities(gold_entities, system_entities, MODE))
    rows, tp_sum = [], {role: 0.0 for role in ROLES}
    for pair in scores["event_alignment"]:
        gold_event, system_event = gold_events[pair["gold"]], system_events[pair["system"]]
        cells, correct, partial = [], 0, 0.0
        for role in ROLES:
            role_table, fillers = scorer.evaluate_role(gold_event, system_event, pair["gold"], pair["system"], role,
                                                       MODE, entities)
            tp_sum[role] += fillers.tp
            if role_table.tn:
                correct, partial = correct + 1, partial + 1
                cells.append("–")
                continue
            f1 = prf(fillers.tp, fillers.fp, fillers.fn)[2] or 0.0
            correct += fillers.fp < TOLERANCE and fillers.fn < TOLERANCE
            partial += f1
            cells.append(dec(f1))
        rows.append([pair["gold"], gold_event.get("event_label", ""), gold_event.get("event_type", ""), pair["system"],
                     dec(pair["similarity"]), *cells, f"{correct}/{len(ROLES)}",
                     f"{100 * correct / len(ROLES):.0f}%", f"{100 * partial / len(ROLES):.0f}%"])
    for role in ROLES:
        if abs(tp_sum[role] - scores["role_fillers"][role]["tp"]) > 1e-3:
            problems.append(f"{name} {role}: per-event TP {tp_sum[role]:.3f}, scores.json "
                            f"{scores['role_fillers'][role]['tp']}")
    return rows


def detail_sections(runs: list, problems: list) -> list:
    """Tables 2 to 5 for a list of (name, gold, day, scores)."""
    lines = ["## 2. GOLD events found and missed per event_type", "",
             "found = aligned with a collected event; type right = the aligned event has the same event_type. "
             "Unmatched by type = collected events without a GOLD match, by their own event_type.", ""]
    for name, gold, day, scores in runs:
        types, unmatched = types_found(gold, day, scores["event_alignment"])
        total = {key: sum(row[key] for row in types.values()) for key in ("gold", "found", "type_right")}
        lines += [f"**{name}**", ""]
        lines += table(["event_type", "GOLD", "found", "missed", "type right"],
                       [[t, r["gold"], r["found"], r["gold"] - r["found"], r["type_right"]]
                        for t, r in sorted(types.items())]
                       + [["**total**", total["gold"], total["found"], total["gold"] - total["found"],
                           total["type_right"]]])
        lines += ["", "Unmatched by type: " + (", ".join(f"{t} {n}" for t, n in sorted(unmatched.items())) or "none"),
                  ""]
    lines += ["## 3. Roles correct per aligned event", "",
              "Per role: the role-filler F1 of the event pair (course scorer `evaluate_role`, jaccard); – = empty in "
              "both GOLD and collected. A role is correct when its fillers fully match (no FP, no FN) or both are "
              "empty. **% correct** = correct roles / 7; **mean score** = mean of the 7 per-role F1 values (empty in "
              "both = 1). Missed GOLD events are not in these tables (table 2).", ""]
    for name, gold, day, scores in runs:
        rows = roles_per_event(gold, day, scores, problems, name)
        lines += [f"**{name}**", ""]
        lines += table(["GOLD", "label", "type", "collected", "sim.", *ROLES, "correct", "% correct", "mean score"],
                       rows) if rows else ["No aligned events."]
        lines += [""]
    lines += ["## 4. Role fillers: P / R / F1 per role", ""]
    for name, _, _, scores in runs:
        lines += [f"**{name}**", ""]
        lines += table(["role", "TP", "FP", "FN", "P", "R", "F1"],
                       [[role, *counts_row(scores["role_fillers"][role])] for role in ROLES + ["total"]]) + [""]
    lines += ["## 5. BLANC (coreference chains)", ""]
    rows = []
    for name, _, _, scores in runs:
        detail = scores["blanc_detail"]
        rows.append([name, blanc_value(scores),
                     *[dec(detail[part][m], 3) for part in ("coref", "non_coref") for m in ("precision", "recall", "f1")],
                     detail["gold_mentions"], detail["system_mentions"], detail["mapped"]])
    lines += table(["run", "BLANC", "coref P", "coref R", "coref F1", "non-coref P", "non-coref R", "non-coref F1",
                    "GOLD mentions", "system mentions", "mapped"], rows)
    return lines


# ---------------------------------------------------------------------------------------------------------------------
# The robot session runs (runs.csv)
# ---------------------------------------------------------------------------------------------------------------------

def order(value, values):
    return values.index(value) if value in values else len(values)


def session_tables(problems: list) -> str:
    with open(RUNS_CSV, newline="") as file:
        log = [row for row in csv.DictReader(file) if row["scenario_id"].strip()]
    log.sort(key=lambda r: (order(r["persona"], PERSONA_ORDER), order(r["label"], LABEL_ORDER)))
    runs, rows = [], []
    for row in log:
        sid, persona = row["scenario_id"].strip(), row["persona"].strip()
        label = LABEL_NAMES.get(row["label"], row["label"])
        path = os.path.join(LIVE_OUT, sid, "scores.json")
        if not os.path.exists(path):
            problems.append(f"{sid}: no scores.json (run score_live.py)")
            continue
        with open(path) as file:
            scores = json.load(file)
        with open(os.path.join(EVAL_DIR, "live", persona, "gold.json")) as file:
            gold = json.load(file)
        day = score_live.load_run(score_live.find_run(sid, score_live.DEFAULT_RUNS))["day"]
        name = f"{persona} {label} ({sid[:8]})"
        runs.append((name, gold, day, scores))
        exported = "yes" if scores.get("exported") else "no"
        rows.append([persona, label, sid[:8], exported, scores["nr_of_gold_events"], scores["nr_of_events"],
                     *counts_row(scores["events"])])
    lines = ["# Robot session runs (eval/live/runs.csv)", "",
             "Course scorer, jaccard mode, from `output/live/<scenario id>/scores.json` (`python eval/score_live.py "
             "--all`). A run without an export is scored from the day in its session.json. P, R and F1 from the raw "
             "counts.", "", "## 1. Events: TP / FP / FN", ""]
    lines += table(["persona", "run", "scenario", "exported", "GOLD events", "collected", "TP", "FP", "FN", "P", "R",
                    "F1"], rows)
    lines += [""] + detail_sections(runs, problems)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# The run_eval.py runs
# ---------------------------------------------------------------------------------------------------------------------

def extraction_warnings() -> dict:
    """(agent, day, repeat) -> number of extraction warnings, from every log in output/eval/logs. A run that appears in
    several logs (run, then skipped as saved) is counted in the log where it ran."""
    found = {}
    for path in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        current = None
        with open(path) as file:
            for line in file:
                start = RUN_START.match(line.strip())
                if start:
                    current = (start.group(1), start.group(2), int(start.group(3)))
                    found[current] = 0
                elif current and EXTRACTION_WARNING in line:
                    found[current] += 1
    return found


def eval_tables(problems: list) -> str:
    warnings = extraction_warnings()
    saved = []
    for path in glob.glob(os.path.join(EVAL_OUT, "runs", "*", "*", "scores.json")):
        with open(path) as file:
            data = json.load(file)
        saved.append((path, data))
    saved.sort(key=lambda item: (not item[1]["day"].startswith("persona_"), item[1]["day"],
                                 order(item[1]["agent"], AGENT_ORDER), item[1]["repeat"]))
    gold_paths = dict(run_eval.day_files([], True))
    runs, rows, role_rows = [], [], []
    for path, data in saved:
        scores = data["scores"]
        with open(gold_paths[data["day"]]) as file:
            gold = json.load(file)
        with open(os.path.join(os.path.dirname(path), "collected.json")) as file:
            day = json.load(file)
        key = (data["agent"], data["day"], data["repeat"])
        name = f"{data['day']} · {data['agent']} r{data['repeat']}"
        runs.append((name, gold, day, scores))
        fillers = scores["role_fillers"]["total"]
        rows.append([data["day"], data["agent"], data["repeat"], scores["nr_of_gold_events"], scores["nr_of_events"],
                     *counts_row(scores["events"]), dec(prf(fillers["tp"], fillers["fp"], fillers["fn"])[2]),
                     blanc_value(scores), data["turns"], dec(data["minutes"], 1),
                     warnings.get(key, "no log") if data["agent"] == "ours" else "–"])
        role_rows.append([data["day"], data["agent"],
                          *[dec(prf(*(scores["role_fillers"][r][k] for k in ("tp", "fp", "fn")))[2]) for r in ROLES]])
    lines = ["# run_eval.py runs (the course's simulated user)", "",
             "Separate from the robot session runs of 9 December (output/live/tables.md). Course scorer, jaccard mode, "
             "from `output/eval/runs/<agent>/<day>_r<n>/scores.json`; P, R and F1 from the raw counts. "
             f"**extraction warnings** = \"{EXTRACTION_WARNING}\" lines in the run's log (our agent only).", "",
             "## 1. Events: TP / FP / FN, and per run", ""]
    lines += table(["day", "agent", "r", "GOLD events", "collected", "TP", "FP", "FN", "P", "R", "F1", "filler F1",
                    "BLANC", "turns", "minutes", "extraction warnings"], rows)
    lines += ["", "## Role-filler F1 per role", ""]
    lines += table(["day", "agent", *ROLES], role_rows)
    lines += [""] + detail_sections(runs, problems)
    return "\n".join(lines) + "\n"


def main():
    problems = []
    for text, path in ((session_tables(problems), os.path.join(LIVE_OUT, "tables.md")),
                       (eval_tables(problems), os.path.join(EVAL_OUT, "tables.md"))):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as file:
            file.write(text)
        print(path)
    print("checks:", "\n".join(problems) if problems else "per-event role-filler TPs add up to the saved counts")


if __name__ == "__main__":
    main()
