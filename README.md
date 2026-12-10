# group3-day-agent
This is the repo implemented by group-3 for Conversational AI and Robots 2026 course

## Part B – Photos, Speech & Robot

Start with [the setup and handoff guide](docs/PART_B.md). It covers the runnable
photo rehearsal, the three callbacks for Part A, speech-confidence levels, and
the EMISSOR and JSON export for Part C. The Python interface is in
[part_b/contracts.py](part_b/contracts.py).

## Live robot session (Dec 9): to-do

The whole run protocol (roles, the six questions, the notes sheet) is in
[eval/live/protocol.md](eval/live/protocol.md). This list is the setup and the commands.

### Still open before the session
- [ ] **Damla's laptop is the operator laptop.** Set it up tonight with section 0 below, and do one rehearsal.
      Only one bridge may run for `group3`: stop it everywhere else (Giray's laptop included). Also only one *platform* (the cltl-platform-group3 containers) may run with tenant `group3` on the SURF bus: a second one resets the live chat to a new conversation. Anyone testing elsewhere uses their own tenant name (for example `group3giray`) in `custom.config` and `CLTL_TENANT`.
- [ ] **EMISSOR address for the export:** confirm the course recorder URL (`CLTL_EMISSOR_URL`) with the lecturers.
- [ ] **Voice:** section 0.6 sets up the microphone on Damla's laptop. If the lecturers connect the robot's own
      microphone and speaker instead, follow their setup for that part.
- [ ] **Scoring script:** `eval/score_live.py` is named in the protocol but does not exist yet.

### What runs where
| Part | Where | Notes |
|---|---|---|
| Event bus, ASR, EMISSOR recorder | course SURF server | shared by all groups; our traffic is kept apart by the tenant `group3` |
| Chat UI, backend, context (tenant stack) | Damla's laptop, Docker | `cltl-apps` tenant checkout, `config/custom.config` points at SURF with `tenant: group3` |
| LLM for our agent | Damla's laptop, `llama-server` on port 8080 | same model as the simulated runs: Qwen2.5-7B-Instruct Q4_K_M |
| Microphone server (voice in, replies read out) | Damla's laptop, outside Docker | `run_host_server` from the tenant checkout |
| Bridge + our agent (`part_b` + `RobotDayAgent`) | Damla's laptop, this repo | one process, from `main` |
| Photo descriptions (Qwen3-VL) | Steven's Alibaba Cloud workspace | optional; without it the agent asks the participant to describe the photo |

### Secrets: never commit
- The course `custom_server.config` (broker and storage passwords) stays outside the repo.
- Steven's `DASHSCOPE_API_KEY`: get it from Steven, set it only in the terminal (below), and never put it in a file
  in this repo. Its quota is free-only, so photo calls stop when the free quota runs out. The agent still works
  then, with a general photo question.

### 0. Set up Damla's laptop (tonight, about 45 minutes)
Do this once on Damla's MacBook Pro, in Terminal (zsh). Where Windows differs, its command is given too. You need the course
`custom_server.config` (from the lecture 5 materials) and the Qwen key from Steven.

**0.1 Programs**
- **Docker Desktop** (<https://www.docker.com/products/docker-desktop/>; pick Apple Silicon or Intel to match the Mac), started.
- **Git**: run `git --version` and accept the install of Apple's command-line tools. Windows: <https://git-scm.com/download/win>.
- **Homebrew** (<https://brew.sh/>), then `brew install python@3.13 portaudio llama.cpp`. Python 3.13, not 3.14:
  the microphone library has no build for 3.14 yet. Windows: Python 3.13 from <https://www.python.org/downloads/windows/>
  (keep "py launcher" checked) and `winget install llama.cpp`.
- In Docker Desktop, Settings, Resources: give Docker at least 4 GB of memory. The LLM runs outside Docker.

**0.2 The LLM (downloads about 4.7 GB the first time)**
```
llama-server -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --port 8080 -c 4096 -ngl 99
```
Leave it running until the model is downloaded and `http://localhost:8080/v1/models` answers. On an Apple Silicon
Mac, `-ngl 99` puts the whole model on the GPU (Metal).

**0.3 The tenant stack (`cltl-apps`)**
```
git clone https://github.com/leolani/cltl-apps.git cltl-apps-tenant
cd cltl-apps-tenant
cp templates/common/config/* templates/tenant/config/* config/
```
(Windows: `Copy-Item templates/common/config/*, templates/tenant/config/* config/`.) Open the files with
`open -e config/custom.config` (TextEdit).
Then edit two files in `config/`:
- `custom.config`: under `[cltl.event.kombu]` set `tenant: group3` and `server:` to the `server:` line of the course
  `custom_server.config`. Set both `storage_url:` lines (under `[cltl.backend]` and `[cltl.backend.remote_storage]`)
  to the two `storage_url:` lines of that file; the first ends in `/storage/`, the second in `/storage`.
- `tenant.env`: `CLTL_PROJECT=cltl-platform-group3`.

Start it from `cltl-apps-tenant` (one line, Mac and Windows):
```
docker compose --env-file config/tenant.env -f modules/backend/docker-compose.yml -f modules/context/docker-compose.yml -f modules/chat-ui/docker-compose.yml -f modules/monitoring/docker-compose.yml up -d --wait --pull always
```
All four containers must be *Healthy*. Open <http://localhost:8003/chatui/static/chat.html>: you see the greeting
"Do you want to talk to me?". Nothing answers yet; that is correct.

**0.4 This repo**
```
git clone https://github.com/Girayzkrt/group3-day-agent.git
cd group3-day-agent
python3.13 -m venv .venv                     # Windows: py -3.13 -m venv .venv
.venv/bin/pip install -r requirements-part-b.txt     # Windows: .venv\Scripts\pip install -r requirements-part-b.txt
.venv/bin/python -c "from faster_whisper import WhisperModel; WhisperModel('base.en', device='cpu', compute_type='int8')"
```
The last line downloads the speech model that scores how sure the transcript is (B5).

**0.5 First test (text only)**
Start the bridge as in step 1.4 below, answer "yes" to the greeting, upload one photo from `eval/live/damla/photos/`
and type two answers. Our agent must answer within a few seconds, and only our agent.

**0.6 Microphone (for the spoken session)**
In the tenant's `config/custom.config`, make sure the `[cltl.backend.mic]` and `[cltl.backend.image]` lines that
switch to text-only are commented out (`# `). Then, from `cltl-apps-tenant`, in a terminal you keep open:
```
./modules/backend/run_host_server.sh          # Windows: start "leoserv" modules\backend\run_host_server.cmd
```
The first start installs its software and takes a few minutes. Allow Terminal to use the microphone and
camera (System Settings, Privacy & Security) when macOS asks. Restart the tenant stack (the `docker compose ...` command with `restart` instead of `up -d --wait --pull always`),
reload the chat page and speak: your words appear as text, and our replies are read out.

### 1. Start in this order (Damla's laptop, every time)
1. **Docker** (Docker Desktop) running.
2. **LLM** in its own terminal; keep it open:
   ```
   llama-server -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --port 8080 -c 4096 -ngl 99
   ```
   Check: `http://localhost:8080/v1/models` answers.
   The start-up log line "offloaded N/N layers to GPU" shows that it runs on the GPU (about 50 tokens/s on
   Giray's Windows laptop, about 4 tokens/s on the CPU).
3. **Tenant stack** from the `cltl-apps` tenant checkout:
   ```
   docker compose --env-file config/tenant.env -f modules/backend/docker-compose.yml -f modules/context/docker-compose.yml -f modules/chat-ui/docker-compose.yml -f modules/monitoring/docker-compose.yml up -d --wait
   ```
   Chat UI: http://localhost:8003/chatui/static/chat.html. For voice, also start the microphone server (0.6).
4. **Bridge + agent** from this repo (`main`), in its own terminal; keep it open. Copy the course
   `custom_server.config` into `config/` once (it is git-ignored), then:

   Mac (Terminal), Damla's MacBook Pro:
   ```zsh
   scripts/start_bridge.sh
   ```
   Windows (PowerShell), if another laptop has to take over:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start_bridge.ps1
   ```
   The script reads the server and storage addresses from `config/custom_server.config` (or `--config <file>` /
   `-Config <file>`) and asks for the Qwen key and base URL from Steven (Enter skips the photo descriptions).
   It is ready when it prints `Listening for photos and speech on tenant group3`.
   All results go to `runs/<scenario id>/` in this repo (git-ignored): `session.json` is updated after every turn
   and holds the day so far under `"day"`.

   **Experiments outside the live session:** use your own tenant, so two laptops never share `group3`.
   Set `tenant: group3<yourname>` in the tenant checkout's `config/custom.config`, restart its containers, and
   start the bridge with `scripts/start_bridge.sh --tenant group3<yourname>` (Windows: `-Tenant group3<yourname>`).

### 2. Rehearsal (not scored)
One short run end to end, including the export, logged in `eval/live/runs.csv` as `rehearsal`.
Check that only our agent answers (no ELIZA reply) and that the reply comes within a few seconds.

### 3. Each persona (Damla, Steven, Giray)
1. **Fresh scenario:** restart the context and chat UI so a new scenario ID starts:
   `docker restart cltl-platform-group3-context-1 cltl-platform-group3-chatui-1`.
   Write the scenario ID (`http://localhost:8003/chatui/chat/current`) in `runs.csv`.
2. **Platform greeting first:** answer Leolani's "Do you want to talk to me?" before anything else.
   If text comes before that, the platform answers once with "Goodbye ...".
3. **Upload all 3 photos right away** from `eval/live/<name>/photos/` (Image tab, Upload, Submit), earliest event
   first (the order in the photo table of `sheet.md`). The first photo starts our agent, which asks the name;
   upload photos 2 and 3 **before the tester answers**. The agent then asks about each photo, then the morning,
   afternoon and evening, then only what is still missing.
4. **Talk:** the tester tells the day by voice and corrects a mistake once, for example
   "Actually, her name is ...".
5. **Stop:** the agent ends by itself when it has nothing left to ask (about 20 minutes). The tester can say
   "stop" at any time, and the operator can end a run that loops; the day so far is kept. The cap of 50 answers
   is only a safety net.
6. **Export** right away (step 4 below), then the six questions on the notes sheet.

If the bridge crashes: start it again with the same script. It restores the conversation and continues.
If the restart does not help, export what is there and start a new scenario (see the protocol).

### 4. Export and score
```
PYTHONPATH=src .venv/bin/python -m part_b export <scenario id> --url "$CLTL_EMISSOR_URL"   # from the repo folder
```
This writes `runs/<scenario id>/` with `day.json`, `turns.json`, `photos.json` and the EMISSOR scenario.
Copy it to `output/live/<scenario id>/`. Score `day.json` against `eval/live/<name>/gold.json` with the course
scorer (`day_evaluation.py`, see [docs/PART_B.md](docs/PART_B.md)).

### 5. After the session
- [ ] Commit `runs.csv`, the typed notes sheets and `output/live/`. Check that no key and no `custom_server.config`
      is in the commit.
- [ ] Stop the bridge (Ctrl+C), the stack (`docker compose ... down`) and llama-server.
