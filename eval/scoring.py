"""Scoring of one collected day against its GOLD day, shared by the eval scripts (run_eval.py, score_live.py):
the course scorer (events, roles and role fillers), BLANC on the coreference chains, the false negatives and false
positives per role, and the course's turn evaluation (what each answer of the user yields, from agent_turn and
human_turn).

The course scorer reads the values of a role shown on a photo ("<PHOTO>") from the gold of the photo, so the persona
days in eval/live are scored as they are.
"""

import csv
import os
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
if EVAL_DIR not in sys.path:
    sys.path.insert(0, EVAL_DIR)
import blanc as blanc_module  # noqa: E402
import course  # noqa: E402

# The main mode of the course scorer in our tables; exact is reported next to it
MODE = "jaccard"
ROLES = ["who", "what", "with_what", "with_whom", "where", "when", "how_long"]


def events_of(day: dict) -> dict:
    return {key: event for key, event in day.items() if key.startswith("event")}


def score_day(gold: dict, day: dict) -> dict:
    """All scores of a collected day, as plain numbers and lists (JSON-ready). The turn rows are returned under
    "turn_rows" for save_turn_rows."""
    scorer = course.scorer()
    results = {mode: scorer.evaluate_day(gold, day, mode) for mode in scorer.MODES}
    main = results[MODE]
    chains = blanc_module.blanc(gold, day, main["event_alignment"], scorer.jaccard_match)
    rows = scorer.get_turn_rows(gold, day)
    return {
        "mode": MODE,
        "nr_of_gold_events": len(events_of(gold)),
        "nr_of_events": len(events_of(day)),
        "events": main["events"].to_dict(),
        "roles": {role: table.to_dict() for role, table in main["roles"].items()},
        "role_fillers": {role: table.to_dict() for role, table in main["role_fillers"].items()},
        "exact": {"events": results["exact"]["events"].to_dict(),
                  "role_fillers": {role: table.to_dict() for role, table in results["exact"]["role_fillers"].items()}},
        "blanc": chains.get("blanc"),
        "blanc_detail": {key: value for key, value in chains.items() if key != "blanc"},
        "turn_effectiveness": scorer.get_turn_effectiveness(rows),
        "event_alignment": main["event_alignment"],
        "turn_rows": rows,
    }


def summary(scores: dict) -> dict:
    """One flat row of the main numbers, for the tables."""
    effectiveness = scores["turn_effectiveness"]
    counts = effectiveness["counts"]
    row = {
        "gold_events": scores["nr_of_gold_events"],
        "events": scores["nr_of_events"],
        "event_p": scores["events"]["precision"],
        "event_r": scores["events"]["recall"],
        "event_f1": scores["events"]["f1"],
        "role_f1": scores["roles"]["total"]["f1"],
        "filler_f1": scores["role_fillers"]["total"]["f1"],
        "filler_f1_exact": scores["exact"]["role_fillers"]["total"]["f1"],
        "blanc": scores["blanc"],
        "turns": effectiveness["nr_of_turns"],
        "user_turns": effectiveness["nr_of_user_turns"],
        "correct_roles_per_user_turn": counts[f"nr_of_correct_roles_{MODE}"]["average_per_user_turn"],
        "correct_events_per_user_turn": counts[f"nr_of_correct_events_{MODE}"]["average_per_user_turn"],
    }
    for role in ROLES:
        row[f"{role}_f1"] = scores["role_fillers"][role]["f1"]
    return {key: round(value, 3) if isinstance(value, float) else value for key, value in row.items()}


def role_errors(scores: dict) -> list:
    """Per role: TP, FP, FN of the role fillers and of the roles (filled or not), for the FN/FP error analysis."""
    rows = []
    for role in ROLES:
        fillers, roles = scores["role_fillers"][role], scores["roles"][role]
        rows.append({"role": role, "filler_tp": fillers["tp"], "filler_fp": fillers["fp"], "filler_fn": fillers["fn"],
                     "filler_f1": fillers["f1"], "role_fp": roles["fp"], "role_fn": roles["fn"]})
    return rows


def save_turn_rows(rows: list, path: str):
    """The turn evaluation in the course's CSV format (';'), which the course plots can read."""
    scorer = course.scorer()
    columns = scorer.TURN_COLUMNS + [f"nr_of_correct_{level}_{mode}" for level in ["events", "roles"]
                                     for mode in scorer.MODES]
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def write_csv(rows: list, path: str):
    """Rows (dicts) as a CSV file with ',' and the union of their keys as columns, in order of appearance."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list, columns: list) -> list:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        values = [row.get(column, "") for column in columns]
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in values) + " |")
    return lines
