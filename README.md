# group3-day-agent

A conversational agent that rebuilds one day of a person's life by talking with them. It was built by Group 3
(Damla Tutuncu, Giray Kurt, Steven Chen) for the course Conversational AI and Robots 2026 at the Vrije Universiteit
Amsterdam, and it runs on the Leolani robot platform.

The project is finished. This repository holds the agent, the connection to the robot, and the evaluation code and
results that the group report is based on.

## What the agent does

The person first shares photos of their day. The agent turns each photo into a first event (with
Qwen3-VL) and then talks with the person to fill in the rest of the day. The output is a day of up to 20 events in
the course format (who, what, where, when, how long, with what, with whom) plus coreference chains for the
people and things that come back.

For each answer, the agent:

1. **Extracts** the activities with Qwen2.5-7B-Instruct into a fixed form, one entry per activity.
2. **Cleans up** the entries: a valid event type, times written like the course example days.
3. **Merges** an entry into an event it already has when they are similar enough (60% label, 40% time, threshold
   0.55, the same as the course scorer). Otherwise it adds a new event.
4. **Finds gaps** in the timeline, in this order: no time, an empty stretch of 60 minutes or more, a vague time,
   a missing detail. It asks only about details that the activity type usually has (the "60% rule" from the
   example days).
5. **Asks** about the biggest gaps first, up to three in one question. Each gap is asked once.

It also checks what it heard. A local Whisper model gives each spoken answer a confidence score. Under 0.50 the
agent asks back, from 0.50 to 0.75 it repeats the time and place, and above that it goes on. The conversation
ends when no gap is left, or after two answers without a new event.

## What we did

We tested the agent on the three course scenarios, **Jan**, **Marieke** and **Kofi**. Each has 20 gold events and
two photos. Each scenario ran once in two conditions:

- **Live:** a person spoke to the robot.
- **Typed:** an LLM played the persona and typed its answers.

The runs were scored with the course scorer (jaccard mode, event match at 0.55) and BLANC for coreference.
The agent was frozen before the live session.

| Scenario | Condition | Answers | Events | P | R | F1 | Filler F1 | BLANC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Jan | live | 21 | 7 | 0.29 | 0.10 | 0.15 | 0.07 | 0.00 |
| Jan | typed | 41 | 28 | 0.50 | 0.70 | 0.58 | 0.40 | 0.21 |
| Marieke | live | 15 | 5 | 0.20 | 0.05 | 0.08 | 0.04 | 0.00 |
| Marieke | typed | 44 | 24 | 0.42 | 0.50 | 0.45 | 0.24 | 0.15 |
| Kofi | live | 31 | 13 | 0.23 | 0.15 | 0.18 | 0.08 | 0.00 |
| Kofi | typed | 28 | 20 | 0.75 | 0.75 | 0.75 | 0.46 | 0.28 |

P, R and F1 are for events; Filler F1 is for the role fillers.

**In short:** the typed runs work reasonably well (event F1 0.45 to 0.75). The live runs collected far fewer
events. The main causes were that speech arrived in pieces and the agent answered each piece as a full answer,
that the extractor made up activities from fragments, that wrong names (for example "Yan" and "Marita") had a high
confidence score so nothing flagged them, and that one photo was misread (a lost child described as a family
reunion). The details are in the group report.

## Repository layout

| Path | What it holds |
|---|---|
| `src/cltl/day_agent/` | The agent: timeline, merging, gap ranking, questions, confirmation, output and coreference |
| `src/cltl/llm/` | The connection to the LLM (a local `llama-server`) |
| `part_b/` | Photos, speech confidence and the bridge to the Leolani event bus; EMISSOR export |
| `eval/` | Evaluation: the course agents and scorer, BLANC, the simulated-user loop, scoring of live runs, tables |
| `eval/live/` | The persona days we used to rehearse (Damla, Steven, Giray) and the live test protocol |
| `runs/` | Session records of the live and typed runs |
| `tests/` | Unit tests and the five course example days |
| `docs/PART_B.md` | Setup of the robot connection |

## Running it

You need Python 3.13 and a local LLM server with the same model we used:

```
llama-server -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --port 8080 -c 4096
python -m venv .venv
.venv/bin/pip install -r requirements-part-b.txt
.venv/bin/python -m pytest tests
```

- Typed evaluation against the course agents: `python eval/run_eval.py` (see the top of the file for options).
- Rehearsal of a persona day without the robot: `python eval/rehearse_persona.py damla --watch`.
- Live on the robot: start the Leolani tenant stack, then `scripts/start_bridge.sh` (Windows:
  `scripts/start_bridge.ps1`). See [docs/PART_B.md](docs/PART_B.md) and
  [eval/live/protocol.md](eval/live/protocol.md).
- Scoring a live run: `python eval/score_live.py <scenario id>`.

The course server config (`config/custom_server.config`) and API keys are never committed.

## License

See [LICENSE](LICENSE).
