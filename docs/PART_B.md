# Part B · Photos, speech and Leolani

Part B connects the Leolani chat UI and microphone to the Group 3 interviewer.
A selected photo opens the conversation. Each subsequent human utterance gets
one response from the agent. Part A owns the timeline and question policy.
Part C receives the collected day, aligned turns, and a portable EMISSOR scenario.

## Start a rehearsal on Windows

From the repository root, install [Python](https://www.python.org/downloads/windows/)
and Git. The local verification used Python 3.13. In PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-part-b.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -c "from faster_whisper import WhisperModel; WhisperModel('base.en', device='cpu', compute_type='int8')"
```

The last command downloads and caches the English model before the session.
The tests exercise two photos, a correction and three isolated simulated
personas without calling Qwen. The [example agent](../part_b/example_agent.py)
also runs on the real event bus.

1. Start Docker Desktop. If you are migrating an existing installation, stop
   the old tenant project using its current configuration. In the
   cltl-apps tenant checkout, set `tenant: group3` under `[cltl.event.kombu]` in
   `config/custom.config` and `CLTL_PROJECT=cltl-platform-group3` in
   `config/tenant.env`. Use `group3` for the ChatUI, backend and bridge, locally
   and on SURF. Earlier recordings retain their original tenant ID.
2. Start the course Leolani server and tenant. On the group's Windows setup,
   `Start-Leolani.ps1` in the parent folder starts the local deployment, hardware
   service and chat UI. Teammates can use the
   [platform setup guide](https://github.com/leolani/cltl-apps/blob/main/doc/GETTING-STARTED.md).
   The user input, reply, upload and audio topics are respectively
   `cltl.topic.text_in`, `cltl.topic.text_out`, `cltl.topic.image` and
   `cltl.topic.microphone`. EMISSOR should record all four. Keep
   `[cltl.emissor-data] flush_interval: 0` on a server you run yourself.
3. For the initial B1 check, run the stock ELIZA and verify a single response.
   For B2 onwards, route ELIZA's `[cltl.eliza] topic_output` to
   `cltl.topic.eliza_out` on your own deployment, or stop just its container.
   On the local split deployment the command is `docker stop cltl-platform-eliza-eliza-1`.
   For a shared installation, use the course's custom-agent configuration.
   Run one answering module per tenant.
4. Set the environment in the shell that launches Part B. Copy connection
   values from the course configuration or your own running deployment.
   [The settings example](../.env.example) lists the available variables.

```powershell
# Optional on the group's Windows setup, for Qwen photo descriptions:
# $env:PARTB_CONFIG_DIR = (Resolve-Path '..').Path
$env:CLTL_TENANT = 'group3'
$env:CLTL_AMQP_URL = Read-Host 'Broker URL from your Leolani configuration'
$env:CLTL_STORAGE_URL = 'http://localhost:8001/storage/'
$env:CLTL_CHATUI_URL = 'http://localhost:8003/chatui'
$env:CLTL_EMISSOR_URL = 'http://localhost:8002/emissor'
.\.venv\Scripts\python.exe -m part_b robot --mode rehearsal --windows-voice
```

With all three Qwen settings unset, the bridge logs a warning and supplies
“What was happening in this photo?” as the suggested opening question. It keeps
the photo ID and leaves visual details empty for the participant to describe.
To enable visual analysis, point `PARTB_CONFIG_DIR` at the directory containing
`API.txt` and the workspace `*apiKey*.csv`, or supply both `DASHSCOPE_API_KEY`
and `QWEN_BASE_URL`. Incomplete settings and failed requests surface as errors.
The Alibaba Cloud workspace endpoint must end in `/compatible-mode/v1`. On campus
set the broker, storage and recorder URLs to the actual course services.
Keep credentials outside the checkout.

The local Leolani host used in testing logs POST `/text`. The optional
`--windows-voice` speaks Part B's outgoing replies with Windows System.Speech.
Omit it on a robot that already vocalizes `text_out`. For real microphone and
speaker testing, start the platform's hardware host and check its device selection.

5. Open the chat and answer the platform's “Do you want to talk to me?” prompt.
   Complete any remaining setup prompts before using **Image → Upload → Submit**.
   Wait for the robot's question about the first picture before answering.
   Submit a second picture while the first question is active. It should be
   queued silently. Speak an answer; the example also accepts typed input.
   Say “That's all” to finish. Use a fresh Leolani scenario for each persona.
   The controller owns scenario IDs; confirm the ID changes before the next run.

### How the photos and speech are handled

The bridge checks the signal ID against the active ChatUI upload store. With
Qwen configured, it sends the submitted pixels to `qwen3-vl-plus`. Ordinary camera frames have
no matching upload. If the ChatUI uses a participant-bound cookie, set
`PARTB_CHAT_ID` to the active chat ID returned by its `/chat/current` request.
The photo seed records visible activity, objects, setting and visual referring
expressions. Its `when` list starts empty. A person's position or clothing
anchors a question; names and relationships come from what the participant says.

The [course ASR implementation](https://github.com/leolani/cltl-asr/blob/c6634b9198643d194f885fbe6f3d03ca41008c7c/src/cltl_service/asr/service.py#L175)
publishes a fixed confidence of 1.0. For a speech event, B fetches its own
referenced PCM sample ranges from Leolani storage and decodes them with local
Whisper. The score is the mean word probability of that exact transcript.
It is an engineering estimate. Original and local transcripts are both retained.

| Level | Default score | Suggested Part A policy |
|---|---|---|
| `low` | below 0.50 | Ask the speaker to repeat the relevant phrase. |
| `medium` | 0.50 to below 0.75 | Confirm the uncertain detail explicitly. |
| `high` | 0.75 to below 0.90 | Confirm it inside the next question. |
| `very_high` | 0.90 and above | Continue. |
| `unknown` | no usable score | Use the available text and clarify when meaning is ambiguous. |

Set `PARTB_THRESHOLDS` to three comma-separated ascending cutoffs to tune
the policy. Source is `local_whisper`, `keyboard`, or `platform_fallback`.
A missing recording produces a usable platform transcript and a log message.

## Part A · plug in the interviewer

Implement the [three Python callbacks](../part_b/contracts.py) on a class
constructed with no arguments, then start the live bridge:

```powershell
$env:PYTHONPATH = (Resolve-Path 'src').Path
.\.venv\Scripts\python.exe -m part_b robot --agent cltl.day_agent.robot_agent:RobotDayAgent --mode live
```

`cltl.day_agent.robot_agent:RobotDayAgent` is Part A's interviewer. It calls the
LLM at `DAY_AGENT_LLM_URL` (default `http://localhost:8080/v1`, a llama.cpp
server), with optional `DAY_AGENT_LLM_API_KEY` and `DAY_AGENT_LLM_MODEL`.
`requirements-part-b.txt` includes the `openai` client it needs.
The included `part_b.example_agent:PhotoAgent` is a runnable rehearsal
implementation. It recognizes simple English name/time statements and corrections.
The main team's interviewer supplies the broader dialogue policy.

| Callback | Input | Return and ownership |
|---|---|---|
| `on_photo(session_id, seed)` | Stable photo ID, event label, objects, places, `people` with stable IDs, suggested question, optional target person, empty `when`. | Return `Reply(text, photo_id, person_id)` for the first question. Store subsequent seeds and return `Reply()` while a question is pending. |
| `on_turn(session_id, turn)` | User-turn number, previous question, IDs of the photo/person last asked about, original transcript, selected text, score, level and source. | Update the existing event and return the next utterance with its new focus. To finish, set `finished=True`. A question about the wider day can have no photo focus. |
| `finalize(session_id)` | Called after each accepted input. | Return `DaySnapshot(day, photo_events, person_entities)` without clearing state. Every seed maps to an existing course event key. Multiple photos may map to one event. The optional person map links confirmed visual person IDs to `coreference_chains[].entity_id`. |

One session creates one agent instance. B serializes turns and deduplicates
signal IDs. It writes the input, timeline and outgoing reply before publishing.
After a restart, the bridge resends pending replies for the same tenant, mode and
agent using the original signal IDs. An older checkpoint with no recorded tenant
resumes when another input arrives for that scenario. Deterministic
agents can rebuild state by replaying the recorded inputs. For an LLM agent,
implement both `dump_state(session_id) -> JSON-compatible value` and
`restore_state(session_id, value)` to resume from that saved state.

This example runs from the repo root and shows the objects A receives:

```python
from part_b.contracts import Person, PhotoSeed, Turn
from part_b.example_agent import PhotoAgent

agent = PhotoAgent()
pid = "photo-1"
person = Person("photo-1:p1", "the person on the left in a red coat")
seed = PhotoSeed(pid, "sharing a meal", ["plates"], ["dining room"], [person],
                 "Who is the person on the left in a red coat?", person.person_id)
question = agent.on_photo("demo", seed)
turn = Turn(1, question.photo_id, question.person_id, "Her name is Anna.",
            "Her name is Anna.", 0.84, "high", "local_whisper")
agent.on_turn("demo", turn)
snapshot = agent.finalize("demo")
assert snapshot.day[snapshot.photo_events[pid]]["with_whom"] == ["Anna"]
```

## Part C · export and evaluate

After the session ends, use its scenario ID to export. The recorder can be
accessed through the course HTTP service or its local EMISSOR filesystem:

```powershell
$sid = Read-Host 'Completed scenario ID'
.\.venv\Scripts\python.exe -m part_b export $sid --url $env:CLTL_EMISSOR_URL
# Alternative for the local split deployment
.\.venv\Scripts\python.exe -m part_b export $sid --recorder '..\cltl-apps-server\storage\emissor'
```

Each `runs/<scenario_id>/` contains:

| File | Use |
|---|---|
| `manifest.json` | Export completion, mode, agent, signal counts and any signal IDs recovered from the bus. |
| `day.json` | Course collection with top-level `event1`, `event2`, … and `coreference_chains`. Each event has `event_type`, `event_label`, `who`, `what`, `where`, `when`, `how_long`, `with_what` and `with_whom`. Use integer minutes for known durations; the example uses null for unknown durations. |
| `photos.json` | Each photo's initial seed, its final event key and the confirmed person-to-entity links. |
| `turns.json` | User signal ID, focused photo/person, both transcripts, confidence, and agent reply. |
| `emissor/<scenario_id>/` | Portable, reloadable recorder scenario, signal indices, images and audio. |
| `session.json`, `captures/` | Local checkpoint and original event-bus evidence, used for restart and export. |

Some course recorder builds save the media but omit an ASR signal or leave
an index incomplete. The exporter fills missing index entries from actual
captured bus signals, lists the restored IDs in the manifest, verifies media
references, and reloads the package with the EMISSOR library. Missing media
causes the export to report the affected signal. Keep the recorder and run
folders until export completes.

From the [2026 course repository](https://github.com/cltl/ma-communicative-robots/tree/2026/src/cltl/task_evaluation),
using its Python environment, evaluate the collected JSON:

```powershell
$key = Read-Host 'Full path to the course persona ground-truth JSON'
$day = Read-Host 'Full path to the exported day.json'
python -m src.cltl.task_evaluation.day_evaluation --key "$key" --collected "$day"
```

## Reproduce the integration check

With a fresh local scenario, the rehearsal bridge running, and the same
broker/tenant/storage variables in a second shell, use two public course
photos and a reproducible Windows-generated utterance:

```powershell
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$wav = Join-Path $env:TEMP 'group3-anna.wav'
$voice.SetOutputToWaveFile($wav)
$voice.Speak('Her name is Anna.')
$voice.Dispose()
$photos = '<course checkout>\data\example_days\photos\generated'
.\.venv\Scripts\python.exe -m tests.rehearse_robot "$photos\day1_emma_event16.png" "$photos\day1_emma_event9.png" $wav
```

The fixture submits real pictures through the running ChatUI and sends the WAV
through the local microphone event path. It checks the first opening question,
the silent second upload, a locally scored speech turn, a correction and session
closure. Use the printed scenario ID to export. This name-correction rehearsal
requires Qwen to identify people in both photos and calls it twice. The unit
tests also cover a conversation with all three Qwen settings unset.

### Windows integration results · December 3, 2026

Three consecutive simulated sessions used the local Docker course stack, the
two public photos named above, live Qwen calls, and a synthesized English WAV
submitted through the microphone topic. Each session produced two photo seeds,
one opening, four user turns and a finished manifest. The second upload queued
silently. After a typed correction, each event retained its own confirmed person.

| First spoken name | Local Whisper score | Corrected first photo | Second photo |
|---|---:|---|---|
| Anna | 0.909 | Alice | Jonas |
| Nora | 0.939 | Rita | Ben |
| Alex | 0.951 | Sam | Mila |

The EMISSOR library reopened all three exports, each with two images and one
audio signal. The course evaluator read all three `day.json` files. These
runs check the data path and file format. Report results from the physical
microphone, robot speaker and full Part A interviewer under the December 9
live sessions.

## December 9 · operator checklist

- For the setup slide, show how a selected image reaches Qwen and how a spoken
  answer reaches A with its confidence. For the demo, submit a second picture
  while the first question is active, correct a name, and show the two event
  records in the export. Label the example with its actual run mode.
- Before the slot, rehearse with the actual A agent, verify the microphone and speaker,
  confirm one reply per turn, and complete one export with playable media.
- Start a fresh scenario for each of the three personas. Note the persona, scenario ID
  and selected photos. Complete the platform greeting, submit the photos, and let the
  participant answer by voice. Note any mishearing, correction or delay.
- End the conversation, export that scenario, and open its manifest, day JSON and
  EMISSOR media. Record the scenario ID before moving to the next persona.
- Give C the three exported bundles and the persona-to-scenario mapping. Keep real
  recordings and participant images in the team's designated submission folder.
  Use `rehearsal`, `simulated` and `live` labels consistently in slides and reports.
