"""C7: the tables and figures for the slides and the report, from the saved results:
- output/eval/results.csv (run_eval.py): ours against the two course example agents, simulated
- output/rehearsal/<name>/scores.json (rehearse_persona.py): the simulated run of each persona day through the robot
  agent, the closest simulated counterpart of a live run
- output/live/scores.csv, role_errors.csv and <scenario id>/turn_evaluation.csv (score_live.py): the live runs

    python eval/tables.py

Writes output/results.md (all tables) and output/figures/*.png. A figure or table whose results are missing is
skipped with a note, so this can run at any stage.
"""

import csv
import glob
import json
import os
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVAL_DIR)
import scoring  # noqa: E402

REPO_ROOT = os.path.dirname(EVAL_DIR)
OUTPUT = os.path.join(REPO_ROOT, "output")
FIGURES = os.path.join(OUTPUT, "figures")
AGENTS = ["ours", "hour_by_hour", "part_of_day"]
AGENT_NAMES = {"ours": "ours", "hour_by_hour": "hour by hour", "part_of_day": "part of day"}
PERSONAS = ["damla", "steven", "giray"]
ROLES = scoring.ROLES
# Categorical colours in fixed order (validated: colour-blind separation and normal vision pass on adjacent pairs).
# Three of them are below 3:1 contrast on white, so every bar carries its value as a label and every figure has a
# table in results.md.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"


# ---------------------------------------------------------------------------------------------------------------------
# Reading the results
# ---------------------------------------------------------------------------------------------------------------------

def read_csv(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as file:
        return [{key: number(value) for key, value in row.items()} for row in csv.DictReader(file)]


def number(value):
    try:
        return float(value) if "." in value or "e" in value.lower() else int(value)
    except (TypeError, ValueError, AttributeError):
        return value


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 3) if values else None


def simulated_personas() -> dict:
    """persona -> {event_f1, filler_f1, blanc, answers} of its rehearsal (robot agent, simulated user)."""
    result = {}
    for persona in PERSONAS:
        path = os.path.join(OUTPUT, "rehearsal", persona, "scores.json")
        if os.path.exists(path):
            with open(path) as file:
                scores = json.load(file)
            result[persona] = {"event_f1": scores["events"]["f1"], "filler_f1": scores["role_fillers"]["total"]["f1"],
                               "blanc": scores.get("blanc"), "answers": scores.get("answers")}
    return result


def live_personas(rows: list) -> dict:
    """persona -> mean scores of its live runs (a restarted run has two rows, both scored)."""
    result = {}
    for persona in PERSONAS:
        runs = [r for r in rows if r.get("persona") == persona and r.get("label", "live") == "live"]
        if runs:
            result[persona] = {key: mean([r.get(key) for r in runs])
                               for key in ("event_f1", "filler_f1", "blanc", "answers", "minutes")}
            result[persona]["runs"] = len(runs)
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------

def axes(title: str, ylabel: str, width=7.0, height=4.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, ax = plt.subplots(figsize=(width, height), dpi=200)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=26)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return figure, ax


def grouped_bars(ax, groups: list, series: list, values: dict, fmt="{:.2f}"):
    """values[(group, series)] -> number or None. Bars of a group sit side by side with a 2px gap."""
    n = len(series)
    width = 0.8 / n
    for i, name in enumerate(series):
        xs, heights = [], []
        for g, group in enumerate(groups):
            value = values.get((group, name))
            if value is not None:
                xs.append(g - 0.4 + width * (i + 0.5))
                heights.append(value)
        bars = ax.bar(xs, heights, width, color=SERIES[i], edgecolor="white", linewidth=2, label=name)
        for bar, value in zip(bars, heights):
            ax.annotate(fmt.format(value), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=TEXT)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    top = max([v for v in values.values() if v is not None], default=1)
    ax.set_ylim(0, top * 1.15)  # room for the value labels
    if n > 1:
        # above the plot, under the title, so it never covers a bar or its label
        ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=n,
                  borderaxespad=0.2, handlelength=1.2)


def save(figure, name: str) -> str:
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name)
    figure.tight_layout()
    figure.savefig(path, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(figure)
    return path


def figure_agents(per_agent: list) -> str:
    agents = [AGENT_NAMES[r["agent"]] for r in per_agent]
    metrics = {"event F1": "event_f1", "role fillers F1": "filler_f1", "BLANC": "blanc"}
    values = {(metric, AGENT_NAMES[r["agent"]]): r.get(column) for r in per_agent for metric, column in metrics.items()}
    figure, ax = axes("Simulated user: ours against the course example agents", "score (0–1)")
    grouped_bars(ax, list(metrics), agents, values)
    ax.set_ylim(0, 1.1)
    return save(figure, "agents_scores.png")


def figure_agent_turns(per_agent: list) -> str:
    agents = [AGENT_NAMES[r["agent"]] for r in per_agent]
    figure, ax = axes("Turns per conversation (questions and answers)", "turns", width=5.0)
    grouped_bars(ax, agents, ["turns"], {(AGENT_NAMES[r["agent"]], "turns"): r.get("turns") for r in per_agent},
                 fmt="{:.0f}")
    return save(figure, "agents_turns.png")


def figure_sim_vs_live(simulated: dict, live: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    personas = [p for p in PERSONAS if p in simulated or p in live]
    figure, panels = plt.subplots(1, 2, figsize=(8.5, 3.8), dpi=200, sharey=True)
    for ax, (title, key) in zip(panels, [("Event F1", "event_f1"), ("Role fillers F1", "filler_f1")]):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=24)
        values = {}
        for p in personas:
            values[(p, "simulated")] = simulated.get(p, {}).get(key)
            values[(p, "live")] = live.get(p, {}).get(key)
        grouped_bars(ax, personas, ["simulated", "live"], values)
        ax.set_ylim(0, 1.1)
    figure.suptitle("Persona days: simulated rehearsal against the live robot run", x=0.01, ha="left", fontsize=11,
                    color=TEXT)
    return save(figure, "personas_simulated_vs_live.png")


def figure_role_errors(role_rows: list) -> str:
    totals = {role: {"false positives": 0.0, "false negatives": 0.0} for role in ROLES}
    for row in role_rows:
        totals[row["role"]]["false positives"] += float(row["filler_fp"])
        totals[row["role"]]["false negatives"] += float(row["filler_fn"])
    values = {(role, kind): round(totals[role][kind], 1) for role in ROLES for kind in totals[role]}
    figure, ax = axes("Live runs: role-filler errors per role (all runs)", "role fillers", width=8.0)
    grouped_bars(ax, ROLES, ["false positives", "false negatives"], values, fmt="{:.0f}")
    return save(figure, "live_role_errors.png")


def figure_knowledge(live_rows: list) -> str:
    """Cumulative correct roles (jaccard) over the user's answers, one line per live run, named at its end."""
    figure, ax = axes("Live runs: correct roles collected over the conversation", "correct roles (cumulative)")
    lines = 0
    for i, row in enumerate(live_rows):
        path = os.path.join(OUTPUT, "live", str(row["scenario_id"]), "turn_evaluation.csv")
        if not os.path.exists(path) or lines >= len(SERIES):
            continue
        with open(path, newline="") as file:
            turns = [r for r in csv.DictReader(file, delimiter=";") if r["Speaker"] != "AGENT"]
        total, ys = 0.0, []
        for turn in turns:
            total += float(turn.get("nr_of_correct_roles_jaccard") or 0)
            ys.append(total)
        if not ys:
            continue
        xs = list(range(1, len(ys) + 1))
        color = SERIES[lines]
        ax.plot(xs, ys, color=color, linewidth=2)
        ax.plot(xs[-1], ys[-1], "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=2)
        name = row.get("run_id") or f"{row['persona']} {str(row['scenario_id'])[:4]}"
        ax.annotate(f"{name} ({ys[-1]:.0f})", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
        lines += 1
    ax.set_xlabel("answer of the user", color=TEXT_SECONDARY, fontsize=9)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.margins(x=0.15)
    return save(figure, "live_knowledge_per_answer.png") if lines else None


# ---------------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------------

def main():
    lines = ["# Results", "", "Generated by `python eval/tables.py`. Course scorer in jaccard mode.", ""]
    figures = []

    eval_rows = read_csv(os.path.join(OUTPUT, "eval", "results.csv"))
    lines += ["## Simulated: ours against the course example agents (C3)", ""]
    if eval_rows:
        columns = ["event_f1", "filler_f1", "blanc", "turns", "correct_roles_per_user_turn"] + \
                  [f"{role}_f1" for role in ROLES]
        per_agent = [{"agent": agent, "runs": sum(1 for r in eval_rows if r["agent"] == agent),
                      **{c: mean([r.get(c) for r in eval_rows if r["agent"] == agent]) for c in columns}}
                     for agent in AGENTS if any(r["agent"] == agent for r in eval_rows)]
        lines += scoring.markdown_table(per_agent, ["agent", "runs"] + columns[:5])
        lines += ["", "Role fillers F1 per role:", ""]
        lines += scoring.markdown_table(per_agent, ["agent"] + [f"{role}_f1" for role in ROLES])
        figures += [figure_agents(per_agent), figure_agent_turns(per_agent)]
    else:
        lines.append("No results yet: run `python eval/run_eval.py`.")

    live_rows = read_csv(os.path.join(OUTPUT, "live", "scores.csv"))
    simulated, live = simulated_personas(), live_personas(live_rows)
    lines += ["", "## Persona days: simulated rehearsal against the live run", ""]
    if simulated or live:
        table = [{"persona": p, "sim_event_f1": simulated.get(p, {}).get("event_f1"),
                  "live_event_f1": live.get(p, {}).get("event_f1"),
                  "sim_filler_f1": simulated.get(p, {}).get("filler_f1"),
                  "live_filler_f1": live.get(p, {}).get("filler_f1"),
                  "sim_blanc": simulated.get(p, {}).get("blanc"), "live_blanc": live.get(p, {}).get("blanc"),
                  "sim_answers": simulated.get(p, {}).get("answers"), "live_answers": live.get(p, {}).get("answers"),
                  "live_runs": live.get(p, {}).get("runs", 0)} for p in PERSONAS if p in simulated or p in live]
        lines += scoring.markdown_table(table, list(table[0]))
        figures.append(figure_sim_vs_live(simulated, live))
    else:
        lines.append("No results yet: run `python eval/rehearse_persona.py` and `python eval/score_live.py`.")

    lines += ["", "## Live runs (C6)", ""]
    if live_rows:
        lines += scoring.markdown_table(live_rows, ["run_id", "persona", "label", "answers", "minutes", "corrections",
                                                    "event_f1", "filler_f1", "blanc", "correct_roles_per_user_turn",
                                                    "ended", "exported"])
        role_rows = read_csv(os.path.join(OUTPUT, "live", "role_errors.csv"))
        if role_rows:
            totals = [{"role": role, **{k: round(sum(float(r[k]) for r in role_rows if r["role"] == role), 2)
                                        for k in ("filler_tp", "filler_fp", "filler_fn", "role_fp", "role_fn")}}
                      for role in ROLES]
            lines += ["", "FN/FP per role, summed over the live runs:", ""]
            lines += scoring.markdown_table(totals, list(totals[0]))
            figures.append(figure_role_errors(role_rows))
        figures.append(figure_knowledge(live_rows))
    else:
        lines.append("No results yet: run `python eval/score_live.py --all` after the session.")

    figures = [f for f in figures if f]
    if figures:
        lines += ["", "## Figures", ""] + [f"![{os.path.basename(f)}](figures/{os.path.basename(f)})" for f in figures]
    with open(os.path.join(OUTPUT, "results.md"), "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"tables: {os.path.join(OUTPUT, 'results.md')}")
    for path in figures:
        print(f"figure: {path}")


if __name__ == "__main__":
    main()
