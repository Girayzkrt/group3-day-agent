# Live test protocol: robot session

Each team member tells the Leolani robot about one day: their own day, with some details invented
to fill the gaps. That day is written down **before** the session as the GOLD the run is scored against.
The setup and commands are in the README (section "Live robot session"); `docs/PART_B.md` explains the bridge.

## What we measure

- **Task effectiveness:** each exported `day.json` against the person's `gold.json` with the course scorer
  (events, roles, role fillers), plus BLANC on the coreference chains, FN/FP per role and knowledge per turn.
- **Efficiency:** turns, duration, corrections and repeats (B's `turns.json` and the notes sheet).
- **User judgement:** six 1–5 questions per run, answered right after the run.

Use the labels `rehearsal`, `simulated` and `live` consistently in the run log, slides and report.

## Files (`eval/live/`)

```
eval/live/
├── protocol.md        this file
├── notes_sheet.md     print one per run
├── runs.csv           run log, filled in during the session
└── <name>/            one folder per person (damla/, giray/, steven/)
    ├── persona.json   name, job, home       ┐ from their description
    ├── day.csv        one row per event     ┘ (the ground truth)
    ├── gold.json      GOLD day              ┐ python eval/make_gold.py
    ├── sheet.md       sheet + photo list    ┘
    └── photos/        the 3 photos
```

## Roles

- **Operator (B):** runs the stack, starts a fresh scenario per run, uploads the photos, exports the run.
  During B's own run someone else operates.
- **Tester:** the person whose day it is, by voice.
- **Note-taker (C):** notes sheet and run log, keeps time.

## Before the session

1. **Day.** Each person describes their day (times, places, people, objects); C turns it into `<name>/persona.json` and `<name>/day.csv`
   and runs `python eval/make_gold.py` and `pytest`.
2. **Photos.** Make the 3 photos listed in `<name>/sheet.md` and save them in `<name>/photos/`. If a photo shows
   something else than its note, change `photo_note` and the photo's roles in `day.csv` and run `make_gold.py` again.
3. **Freeze.** After the photos, `day.csv` and `gold.json` are not changed again.
4. **Print** each person's `sheet.md` and one notes sheet per run.
5. **Stack.** `CLTL_TENANT=group3` everywhere (ChatUI, backend, B's bridge). The agent's LLM server is running with
   the same model as the simulated runs. The platform's own greeting ("Do you want to talk to me?") stays; the
   analyses start at our agent's first line ("Hi! I would like to hear about your day…").
6. **Rehearsal.** One short run end to end, including the export. Log it in `runs.csv` as `rehearsal`; not scored.
7. **Consent.** Everyone agrees that their voice is recorded in EMISSOR and used in the reports and the hand-in.

## Each run (about 20 minutes, no fixed limit)

1. The tester reads their sheet, then keeps it in front of them.
2. The operator starts a **fresh scenario** and reads out its ID; the note-taker writes it in `runs.csv`.
3. The operator answers the platform greeting ("Do you want to talk to me?") with "yes", then uploads **all 3
   photos right away**, earliest event first. The first photo starts the conversation (the robot asks the name);
   photos 2 and 3 go up **before the tester answers**. Each takes a few seconds for the VLM. A photo uploaded
   later interrupts the conversation with a photo question.
4. The tester talks to the robot. The robot asks the name and home, then about each photo, then the morning,
   afternoon and evening, then only what is still missing (times, empty stretches, details per activity).
   Tell the day in your own words, answer what is asked with at most one extra detail, correct a mistake once,
   don't read the sheet aloud. If the robot gets your **name** wrong, say "My name is …" again (or type it).
5. The note-taker marks incidents on the notes sheet: misheard words, wrong facts, repeated questions,
   corrections, delays over 5 seconds, crashes.
6. **Stop** when the robot ends the conversation: it has nothing left to ask and gives its summary. The tester can
   say "stop" at any time, and the operator can end a run that loops or runs out of time: the day so far is
   exported as it is. The answer cap (50, `robot_agent.LIVE_MAX_ANSWERS`) is only a safety net. The note-taker
   writes how the run ended (`ended`: agent / tester / operator / cap) and the number of answers in `runs.csv`.
7. The tester answers the six questions on the notes sheet.
8. The operator exports the run (README, step 4) and checks that the manifest, `day.json` and
   `emissor/<id>/text.json` are there. The bridge stays running until this is done. The note-taker writes the end
   time and "exported: yes".

**If something breaks:** note the turn, export what is there, start a new scenario and continue where the
tester was. Log it as a new row with `restart of <run id>`. Both rows are scored.

## After the session

1. Fill in `runs.csv` (persona and scenario ID of every run) and type the notes sheets into
   `eval/live/notes/<run id>.md`.
2. **Score the live runs (C6):** `python eval/score_live.py --all`. It copies each run from `runs/` to
   `output/live/<scenario id>/` (without the bridge's captures) and writes there `scores.json`, `report.md` and
   `turn_evaluation.csv`: course scorer against `<name>/gold.json`, BLANC, FN/FP per role, knowledge per answer,
   efficiency (answers, minutes, corrections) and the error analysis (missed events, duplicates, role mismatches,
   turn trace). One row per run goes into `output/live/scores.csv` and `role_errors.csv`.
3. **Course analyses:** `python eval/course_analyses.py --course <ma-communicative-robots checkout> --all`:
   dialogue acts, emotions, likelihood and LLM-as-a-judge coherence per turn, from our agent's first line on.
   Needs the `transformers` package and, for the judge, llama-server running.
4. **Simulated comparison (C3), any time:** `python eval/run_eval.py` (ours, hour by hour and part of day on the 5
   example days; `--repeat 3` for more runs per day). Saved runs are skipped, so it can be stopped and continued.
5. **Tables and figures (C7):** `python eval/tables.py` writes `output/results.md` and `output/figures/`.
6. Commit `runs.csv`, the notes, `output/live/`, `output/eval/` and `output/results.md` with the figures.
