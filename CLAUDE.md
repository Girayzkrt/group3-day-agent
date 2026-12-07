# CLAUDE.md – group3-day-agent

Read this first in every session on this repo. It is the team's shared plan and rules.

## What we build
An agent that rebuilds one day of a person's life through conversation, running on the Leolani robot
(speech + photos). It starts from the day's photos, keeps a timeline with gaps, asks only about what is
missing, and confirms what it heard. Output: the course day JSON (events + `coreference_chains`).

- Live plan (whiteboard, source of truth): https://claude.ai/artifact/5YuWvp1Gh7z8VEgkH1H2RB
- Course repo: https://github.com/cltl/ma-communicative-robots/tree/2026 (read only)

## Who owns what
Only edit files you own. To change someone else's files or the shared interface, ask them first.

| Person | Area | Files |
|---|---|---|
| A | Dialogue & timeline | `src/cltl/day_agent/timeline.py`, `gaps.py`, `questions.py`, `agent.py`, `tests/test_timeline.py`, `tests/test_gaps.py` |
| B | Photos, speech & robot | `src/main.py`, `src/cltl/day_agent/service.py`, `photos.py`, `asr.py`, `config/default.config`, `config/custom.config.example` |
| C | Output, testing & results | `src/cltl/day_agent/output.py`, `coref.py`, `eval/`, `output/`, `tests/test_output.py` |
| All | Shared contract | `src/cltl/day_agent/interface.py`, `CLAUDE.md`, `requirements.txt`, `README.md` |

## Plan and deadlines
- Dec 2–3: core build · day before robot session: full simulated run + code freeze
- Dec 4 or 9: robot session (3 personas) · Dec 10: score live runs + slides
- Dec 11: final presentation · Dec 12–17: report · **Dec 18: submit**

A: A1 merge answers into existing events · A2 rank gaps (no `when`, empty stretch ≥ 60 min, missing type roles) ·
A3 questions per event type · A4 implicit confirmation (uses B's confidence level) · A5 stopping rule
(~20 events / no high-priority gaps / ~25 turns) · A6 beat the part-of-day agent using C's scores.

B: B1 robot stack running with ELIZA · B2 replace ELIZA with our agent on the event bus (`cltl.topic.text_in` →
agent → `cltl.topic.text_out`) · B3 photos → seed events via the VLM (qwen3-vl), `when` empty ·
B4 open the conversation with the photos · B5 ASR confidence → `low|medium|high|very_high` · B6 dry run, check EMISSOR ·
B7 lead the robot session, save all EMISSOR scenarios + final JSON.

C: C1 output in the course format · C2 coreference chains · C3 one-command eval loop (simulated user × ours,
hour-by-hour, part-of-day → course scorer → one table) · C4 daily scores to A · C5 live test protocol ·
C6 score live runs (BLANC, FN/FP per role) · C7 tables and figures.

## The shared contract (`src/cltl/day_agent/interface.py`)
- An event has the 9 course fields: `event_type`, `event_label`, `who`, `what`, `where`, `when`,
  `how_long`, `with_what`, `with_whom` (+ `human_turn`). `how_long` is an integer in minutes.
  `where` and `when` are lists, most specific first.
- The agent exposes the simulated-user interface: `start()`, `respond(utterance, confidence=None)`,
  `finish()`, `done`, `day`. `respond()` does no I/O, so B can call it from the event-bus service.
- Photos enter only through `agent.add_photo_events(events)` with `source="photo"`.
- Changing this file needs agreement from all three, announced in the group chat before pushing.

## Git rules
- `main` always runs. Never push to `main` directly; open a pull request, one other person merges.
- Branches: `a-dialogue`, `b-robot`, `c-eval`. Pull `main` into your branch every morning; open a small PR every evening.
- One commit per step, with a clear message (e.g. `A1: merge extracted events into timeline`).
- Do not push unless the person you work for says so.

## Secrets – never commit
- `config/custom_server.config` and `config/custom.config` are git-ignored. Only `*.example` files with
  `<password>` placeholders are committed.
- The module gets the server and tenant from `CLTL_AMQP_URL` and `CLTL_TENANT` env vars.
- The repo is private now and will be made public for the hand-in, so nothing secret may ever enter the history.
  If you find a secret in a tracked file, stop and tell the user; do not rewrite history yourself.

## Local setup notes
- The Leolani platform lives in separate folders, outside this repo (on Giray's machine: `cltl-apps-server`,
  `cltl-apps-tenant`). Do not change them and do not hard-code paths to them.
- Use `PART_OF_DAY_HOURS` and the matching logic from the course scorer
  (`src/cltl/task_evaluation/day_evaluation.py`); do not modify the scorer.

## Working rules for Claude
- Keep thresholds and weights as named constants at the top of a file.
- Ask before installing anything not in `requirements.txt` (pytest is fine).
- `pytest` must pass before a PR.
- Do not invent a llama.cpp/VLM server URL; ask for it.
