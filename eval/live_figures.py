"""C7: the figures of the persona runs, from the same saved scores as live_tables.py. Static PNGs for the report in
output/figures/:

- robot_session_f1.png: event F1 and role-filler F1 per persona, live (spoken) against typed (9 December runs)
- robot_session_roles.png: role-filler F1 per role, live against typed, from the TP/FP/FN of the three personas summed
- robot_session_event_types.png: GOLD events found and missed per event_type, live and typed, three personas summed
- robot_session_knowledge.png: correct roles collected over the user's answers, per persona, live against typed
- simulated_agents.png: event F1 and role-filler F1 per GOLD day for the three agents (run_eval.py), when saved

    python eval/live_figures.py

F1 is computed from the raw counts. Every bar carries its value, so the figures read without colour.
"""

import csv
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVAL_DIR)
import course  # noqa: E402
import score_live  # noqa: E402
import scoring  # noqa: E402
from live_tables import AGENT_ORDER, LIVE_OUT, EVAL_OUT, PERSONA_ORDER, RUNS_CSV, order, types_found  # noqa: E402

FIGURES = os.path.join(course.REPO_ROOT, "output", "figures")
ROLES = scoring.ROLES
# Categorical slots in fixed order (validated palette, light surface); the first three pass all pairs
SERIES = ["#257de0", "#f47230", "#00b894"]
MISSED = "#c9c9c9"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
SURFACE = "#ffffff"
MODES = ["live", "simulated"]
MODE_NAMES = {"live": "live (spoken)", "simulated": "typed"}
AGENT_NAMES = {"ours": "ours", "hour_by_hour": "hour by hour", "part_of_day": "part of day"}
DPI = 200
BAR_GAP = 0.02  # surface gap between adjacent bars, in bar-width units


def f1(table: dict) -> float:
    denominator = 2 * table["tp"] + table["fp"] + table["fn"]
    return 2 * table["tp"] / denominator if denominator else 0.0


def summed(tables: list) -> dict:
    return {key: sum(t[key] for t in tables) for key in ("tp", "fp", "fn")}


def style(ax, title: str, ylabel: str = None):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.5, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(ax, groups: list, series: list, values: dict, names: dict, top: float = 1.0):
    """Grouped vertical bars: values[(group, series)] -> number; each bar labelled with its value."""
    width = 0.8 / len(series)
    for j, name in enumerate(series):
        xs = [i - 0.4 + width * (j + 0.5) for i in range(len(groups))]
        ys = [values.get((group, name)) for group in groups]
        for x, y in zip(xs, ys):
            if y is None:
                continue
            ax.bar(x, y, width * (1 - BAR_GAP * 2), color=SERIES[j], edgecolor=SURFACE, linewidth=1)
            ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.5, color=TEXT)
        ax.bar(0, 0, color=SERIES[j], label=names.get(name, name))  # legend entry
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, color=TEXT)
    ax.set_ylim(0, top)


def legend(figure, ncol: int, y: float = 1.06):
    """The legend on the line of the figure title, at the right."""
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="center right", ncol=ncol, frameon=False, fontsize=8.5,
                  labelcolor=TEXT, bbox_to_anchor=(0.99, y))


def save(figure, name: str) -> str:
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name)
    figure.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# The 9 December robot session runs
# ---------------------------------------------------------------------------------------------------------------------

def session_runs() -> list:
    with open(RUNS_CSV, newline="") as file:
        log = [row for row in csv.DictReader(file) if row["scenario_id"].strip()]
    runs = []
    for row in log:
        sid = row["scenario_id"].strip()
        with open(os.path.join(LIVE_OUT, sid, "scores.json")) as file:
            scores = json.load(file)
        with open(os.path.join(EVAL_DIR, "live", row["persona"], "gold.json")) as file:
            gold = json.load(file)
        day = score_live.load_run(score_live.find_run(sid, score_live.DEFAULT_RUNS))["day"]
        runs.append({"sid": sid, "persona": row["persona"], "mode": row["label"], "scores": scores, "gold": gold,
                     "day": day})
    return sorted(runs, key=lambda r: (order(r["persona"], PERSONA_ORDER), order(r["mode"], MODES)))


def figure_f1(runs: list) -> str:
    personas = list(dict.fromkeys(r["persona"] for r in runs))
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (title, get) in zip(axes, [("Events: F1", lambda s: f1(s["events"])),
                                       ("Role fillers: F1", lambda s: f1(s["role_fillers"]["total"]))]):
        style(ax, title, "F1 (jaccard)" if ax is axes[0] else None)
        values = {(r["persona"].capitalize(), r["mode"]): get(r["scores"]) for r in runs}
        bars(ax, [p.capitalize() for p in personas], MODES, values, MODE_NAMES)
    legend(figure, 2)
    figure.suptitle("Robot session, 9 December: live against typed", x=0.01, ha="left", fontsize=11.5, color=TEXT,
                    y=1.06)
    return save(figure, "robot_session_f1.png")


def figure_roles(runs: list) -> str:
    figure, ax = plt.subplots(figsize=(9, 3.6))
    style(ax, "Role fillers: F1 per role, three personas summed (TP/FP/FN)", "F1 (jaccard)")
    values = {}
    for mode in MODES:
        mode_runs = [r for r in runs if r["mode"] == mode]
        for role in ROLES:
            values[(role, mode)] = f1(summed([r["scores"]["role_fillers"][role] for r in mode_runs]))
    bars(ax, ROLES, MODES, values, MODE_NAMES)
    legend(figure, 2)
    figure.suptitle("Robot session, 9 December: which roles are filled correctly", x=0.01, ha="left", fontsize=11.5,
                    color=TEXT, y=1.06)
    return save(figure, "robot_session_roles.png")


def figure_event_types(runs: list) -> str:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    types = sorted({e.get("event_type") for r in runs for k, e in r["gold"].items() if k.startswith("event")})
    for ax, mode in zip(axes, MODES):
        found = {t: 0 for t in types}
        total = {t: 0 for t in types}
        for r in [r for r in runs if r["mode"] == mode]:
            per_type, _ = types_found(r["gold"], r["day"], r["scores"]["event_alignment"])
            for t, row in per_type.items():
                found[t] += row["found"]
                total[t] += row["gold"]
        style(ax, f"{MODE_NAMES[mode].capitalize()}: {sum(found.values())} of {sum(total.values())} GOLD events found")
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ys = range(len(types))
        ax.barh(ys, [found[t] for t in types], color=SERIES[0], edgecolor=SURFACE, linewidth=1, height=0.7,
                label="found")
        ax.barh(ys, [total[t] - found[t] for t in types], left=[found[t] for t in types], color=MISSED,
                edgecolor=SURFACE, linewidth=1, height=0.7, label="missed")
        for y, t in zip(ys, types):
            ax.annotate(f"{found[t]}/{total[t]}", (total[t], y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=TEXT)
        ax.set_yticks(list(ys))
        ax.set_yticklabels(types, color=TEXT)
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(0, max(total.values()) + 2)
    legend(figure, 2)
    figure.suptitle("Robot session, 9 December: GOLD events per type, three personas summed", x=0.01, ha="left",
                    fontsize=11.5, color=TEXT, y=1.06)
    return save(figure, "robot_session_event_types.png")


def figure_knowledge(runs: list) -> str:
    personas = list(dict.fromkeys(r["persona"] for r in runs))
    figure, axes = plt.subplots(1, len(personas), figsize=(9, 3.4), sharey=True)
    for ax, persona in zip(axes, personas):
        style(ax, persona.capitalize(), "correct roles (cumulative)" if ax is axes[0] else None)
        for j, mode in enumerate(MODES):
            run = next((r for r in runs if r["persona"] == persona and r["mode"] == mode), None)
            if run is None:
                continue
            with open(os.path.join(LIVE_OUT, run["sid"], "turn_evaluation.csv"), newline="") as file:
                turns = [row for row in csv.DictReader(file, delimiter=";") if row["Speaker"] != "AGENT"]
            total, ys = 0.0, []
            for turn in turns:
                total += float(turn.get("nr_of_correct_roles_jaccard") or 0)
                ys.append(total)
            if not ys:
                continue
            xs = list(range(1, len(ys) + 1))
            ax.plot(xs, ys, color=SERIES[j], linewidth=2, label=MODE_NAMES[mode])
            ax.plot(xs[-1], ys[-1], "o", color=SERIES[j], markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=TEXT)
        ax.set_xlabel("answer of the user (linked to an event)", color=TEXT_SECONDARY, fontsize=8.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.margins(x=0.18)
    legend(figure, 2, 1.07)
    figure.suptitle("Robot session, 9 December: correct roles per answer", x=0.01, ha="left", fontsize=11.5,
                    color=TEXT, y=1.07)
    return save(figure, "robot_session_knowledge.png")


# ---------------------------------------------------------------------------------------------------------------------
# The run_eval.py runs
# ---------------------------------------------------------------------------------------------------------------------

def figure_agents() -> str:
    rows = []
    for path in glob.glob(os.path.join(EVAL_OUT, "runs", "*", "*_r1", "scores.json")):
        with open(path) as file:
            rows.append(json.load(file))
    if not rows:
        return None
    days = sorted({r["day"] for r in rows}, key=lambda d: (not d.startswith("persona_"),
                                                           order(d.replace("persona_", ""), PERSONA_ORDER), d))
    names = {d: d.replace("persona_", "").capitalize() if d.startswith("persona_") else d.split("_")[1].capitalize()
             for d in days}
    agents = [a for a in AGENT_ORDER if any(r["agent"] == a for r in rows)]
    figure, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    for ax, (title, get) in zip(axes, [("Events: F1", lambda s: f1(s["events"])),
                                       ("Role fillers: F1", lambda s: f1(s["role_fillers"]["total"]))]):
        style(ax, title, "F1 (jaccard)")
        values = {(names[r["day"]], r["agent"]): get(r["scores"]) for r in rows}
        bars(ax, [names[d] for d in days], agents, values, AGENT_NAMES)
        n_persona = sum(d.startswith("persona_") for d in days)
        if 0 < n_persona < len(days):
            ax.axvline(n_persona - 0.5, color=GRID, linewidth=1.2)
    axes[1].annotate("persona days", (0, -0.16), xycoords=("data", "axes fraction"), fontsize=8.5,
                     color=TEXT_SECONDARY, ha="left")
    axes[1].annotate("course example days", (len([d for d in days if d.startswith("persona_")]), -0.16),
                     xycoords=("data", "axes fraction"), fontsize=8.5, color=TEXT_SECONDARY, ha="left")
    figure.tight_layout(h_pad=2.5)
    legend(figure, 3, 1.03)
    figure.suptitle("Course simulated user: ours against the course agents", x=0.01, ha="left", fontsize=11.5,
                    color=TEXT, y=1.03)
    return save(figure, "simulated_agents.png")


def main():
    runs = session_runs()
    for path in (figure_f1(runs), figure_roles(runs), figure_event_types(runs), figure_knowledge(runs),
                 figure_agents()):
        print(path or "simulated_agents.png: no saved runs yet")


if __name__ == "__main__":
    main()
