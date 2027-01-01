# server/ — conversation server

A FastAPI server that runs one pipeline from `configs/pipelines/` for many clients at once.
Clients speak the mobile app's WebSocket protocol on `/api/v1/ws`
([docs/WEBSOCKET_PROTOCOL.md](../docs/WEBSOCKET_PROTOCOL.md)). Clients that send the same
`conversationId` in `start` share one **conversation**:

- **Transcription runs once per conversation.** Every client that sends audio is a channel.
  The channels are mixed into one stream, and that stream goes through the pipeline's
  VAD + ASR once.
- **Translation runs once per target language.** Each committed segment is translated once
  into each language some client in the conversation reads. Every client that wants that
  language gets the same result.
- A client that never sends audio is a listener. It gets the same partials and finals.
- **The first client is the host.** Every client gets a `room` message listing who is in the
  conversation and who may speak. The host can turn one client's mic off or on, turn every mic off
  or on, and remove a client. The server drops audio from a client whose mic is off. There is one
  host and no handover: when the host's connection ends, the conversation closes for everyone with
  4410 `room_ended`.

One server holds one model, as in production. The English and Korean finetunes are two pipelines,
and a client picks its language by picking the server.

## Start a production profile

A profile is a finished setup in `server/configs/production.<name>.yml`. All three recognize speech on
your GPU. They differ in where translation happens.

| `STITY_PROFILE` | Translation | Needs | Measured GPU memory (peak) | Cost |
|---|---|---|---|---|
| `cloud` | DeepSeek through OpenRouter | OpenRouter key | 5,346 MiB | Paid per call |
| `hybrid` | The same, and a local model when that is slow or down | OpenRouter key | 5,426 MiB; 5,584 MiB in a 20-minute server run with speech on | Paid per call. Two 20-minute test runs cost $0.04 together |
| `local` | A local model | Nothing else | 5,446 MiB | No API cost |

Measured on an RTX 1000 Ada laptop GPU with 6,141 MiB (`agent/ledger.jsonl`, 163, 169 and 171). Use an
RTX 40-series or newer card: `hybrid` and `local` use 8-bit math that older ones lack. Nothing else may
use the GPU at the same time.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and an NVIDIA driver.
2. `cp .env.example .env`. For `cloud` and `hybrid`, uncomment
   `OPENROUTER_API_TOKEN` in it and put your OpenRouter key there.
3. See what is missing. This loads no model and opens no tunnel:

   ```bash
   make server-check STITY_PROFILE=hybrid
   ```

   It lists everything at once, each with its fix. `STOP` keeps the server from starting (exit code 2),
   `WARN` means a feature would be off, `NOTE` means the first start takes longer because something is
   downloaded.
4. Start it. The same check runs first.

   ```bash
   make server STITY_PROFILE=hybrid STAGE=prod
   ```

The very first command installs the server's Python packages, which takes a while. The first start then
installs the recognizer's own environment (5.6 GB on disk) and downloads its model (4.3 GB), plus the local
translator (4.1 GB) for `hybrid` and `local`.

- **`STAGE=prod` matters.** Without it `STAGE` is `dev`, and `make server` opens a public address through
  Cloudflare. There is no password: anyone who has the address can use the server, and with `cloud` or
  `hybrid` they spend your OpenRouter credit. Write it after `make server`, or change it in `.env`: with
  `STAGE=dev` in `.env`, `STAGE=prod make server` still runs as `dev`.
- The profiles listen on every network interface (`0.0.0.0`), port 8765. `HOST` and `PORT` change that.
- `PIPELINE` and `server/configs/application.local.yml` win over the profile's pipeline, so leave
  `PIPELINE` out.
- `STITY_PROFILE` can also be set in `.env`. What you write after `make server` wins.
- Reading translations aloud is off in all three. See [Speech](#speech).
- `[USAGE-CALL]` lines in the log and `translation_usage.jsonl` hold what each paid call cost.

## Launch

This section covers the pipelines with the Qwen finetunes and the mock one.

The card needs about 22 GB free (RTX 4090, 24 GB). The ASR engine takes
`gpu_memory_utilization: 0.30` of the card and the Qwen3.5-4B translator takes `0.52`. Both
numbers come from the pipeline file. The server process holds the rest. Nothing else may share
the GPU: stop any bench run first.

```bash
cd <repo root>
make server PIPELINE=asr.qwen-seg-en+mt.qwen3.5-4b HOST=0.0.0.0  # English speakers
# or:  make server PIPELINE=asr.qwen-seg-ko+mt.qwen3.5-4b HOST=0.0.0.0  # Korean speakers
# or:  make server                                                    # mock pipeline, no GPU
```

- The translator's vLLM JIT-compiles kernels with nvcc and finds it through `CUDA_HOME`. Set it
  in `.env` (copy `.env.example`); without one the Makefile falls back to `/usr/local/cuda`. An old
  `/usr/bin/nvcc` fails with `Unknown option '-generate-dependencies-with-compile'`. `make env`
  shows what is in use.
- `PIPELINE` is a file name in `configs/pipelines/`. Configs live in S3: when `STITY_S3_BUCKET` is set,
  `make server PIPELINE=<name>` first pulls that one config into `configs/` (it never overwrites a
  local edit), then the server reads the file. Without `PIPELINE` the server runs `stity.pipeline`
  from `server/configs/application.yml`, which is `mock` (get it once with
  `make configs-pull ONLY=pipeline/mock`). `HOST` defaults to 127.0.0.1, and a
  phone needs `0.0.0.0`. `PORT` defaults to 8765. `scripts/server/run.sh` turns these into
  `STITY_STITY__PIPELINE`, `STITY_SERVER__HOST` and `STITY_SERVER__PORT`. Those variables, or a
  gitignored `server/configs/application.local.yml`, work too.
- `STAGE` defaults to `dev`. On `dev`, `make server` also runs `scripts/server/tunnel.sh`, which opens a
  Cloudflare quick tunnel to `PORT` and prints its `https://*.trycloudflare.com` URL in the log. Once the server answers through the tunnel, it also prints a QR code that opens the hosted web app pointed at it (see [Connect a client](#connect-a-client)). The
  URL changes on every start. Needs `cloudflared` on `PATH`. Any other `STAGE` (e.g. `STAGE=prod`,
  on the command line or in `.env`) starts the server without a tunnel.
- `server.cors_origins` and `server.cors_origin_regex` in `application.yml` list the browser
  origins that may call the REST API: Metro's `http://localhost:8081` and the hosted web app
  (`stity-mobile-preview.expo.app` and its per-deploy URLs). The WebSocket doesn't need them.
- **Translation server.** You do not start it yourself. At startup the `qwen3.5` translator
  checks `http://127.0.0.1:8100/v1`. If nothing is there, it starts `vllm serve Qwen/Qwen3.5-4B`
  from its own uv project (`core/components/translation/local_qwen_3_5_4b/`) and stops it when
  the server exits. Its log is `/tmp/qwen3.5-vllm.log`. If a vLLM server for that model is
  already on 8100, it is reused.
- **Startup time.** The first start on this machine's HDD took 13 min (780 s). The weights, the
  torch.compile cache and the two uv environments are all read cold. Later starts take a few
  minutes. The server is ready when the log prints `Application startup complete` and
  `GET /api/v1/healthz` answers `{"status": "ok", ...}` (see [Health](#health)).
- **Environment.** `.env` at the repository root is loaded if it exists. These pipelines need no
  API keys. The models come from the HuggingFace cache (`Doo12/...`, `Qwen/Qwen3.5-4B`).
- The server's uv environment has the same ASR stack as `bench/`: `qwen-asr[vllm]` with vLLM
  0.14, silero-vad. The translator's environment is separate (vLLM ≥ 0.17), because the two
  vLLM versions cannot share one environment.

Run it in tmux so it outlives your terminal (`.claude/rules/long-jobs-in-tmux.md`).

## Recordings

A client asks for recording with `recording: true` in `start` or `config` (the mobile app's
Developer → Record on server switch in conversation settings, development builds only), and can turn
it off again mid-conversation. The server records only when `STITY_RECORDING__ALLOWED=true`, which
is off by default; otherwise requests are refused and `ready`/`config_ok` answer `recording: false`.
Each time recording turns on it writes a new folder,
`server/logs/recordings/<date>/<time>-<participant id>/`. `STITY_RECORDING__DIR` moves the folder.
`server/logs/` is gitignored.

| File | What |
|---|---|
| `audio.wav` | Every PCM frame the client sent while recording, 16 kHz mono s16le |
| `events.jsonl` | Every JSON message in both directions except `ping` and `pong` (`speech` without its audio, but with its length as `audioSeconds`; `start` and `config` without the names given to speakers; `start` and `ready` without `resumeToken`): `{"t", "audioSeconds", "direction": "in"\|"out", "message"}`. `t` is seconds since the connection opened, `audioSeconds` how much audio had arrived by then. `facts` is kept on some `out` messages and never sent: a line's `confidence` and the voice scores of its two nearest speakers, and for each piece of speech the `voice` it used, whether it `matched` the speaker, the reason for a `fallback` and the seconds of speech the voice was learned from |
| `lines.jsonl` | One row per line and language, written when recording stops: first and last speaker label, scores, when it was shown and translated, the parts of its translation, why a translation is `missing`, and every spoken clip with its voices. A clip that fits no line gets a row with `line: null`. After a crash: `cd server && PYTHONPATH=.:.. uv run python -m app.services.line_log <folder>` |
| `meta.json` | Participant id, the `device` from `start` (with the app's build), pipeline file name, the server's `build`, the `serverConfig` the client got in `hello`, start time; end time and audio length are added when recording stops |

While any client records, the transcription worker also writes the whole room to a sibling
`<time>-room-<conversation id>/` folder: `tracks/<participant id>.wav` for each client, padded with
silence so every track lines up with `mix.wav` and the others, and `room.json` with each
participant's number and device. A room whose mics all went off gets a new folder when audio returns.

The conversation id is in the `ready` message. Replaying `audio.wav` against another pipeline and
comparing its finals with the `out` messages here is the intended test use.

## Meeting notes

Off by default; `STITY_COPILOT__ENABLED=true` turns it on. The server then keeps the last 500 lines
of each open room in memory, with dates, numbers and to-do sentences picked out by keyword rules (no
model, nothing sent anywhere). Anyone in the room can read them while it is open, including lines
from before they joined:

`GET /api/v1/rooms/{code}/notes?participant_id=<from ready>&lang=en&format=json|markdown`

Closing the room deletes them.

Speakers appear under the names in the reader's own `speakerNames` (from `start` or `config`), also on
lines noted before the name was given, and otherwise as `S1`, `S2`. Each person in a room gets only the
names they gave, so nobody sees or replaces another person's. Names are kept in memory until that
person leaves. They are not logged, and a recording leaves out `speakerNames` and the same names in
`glossary`.

## Reconnecting

When the connection of an app that asked for it (`resumable` in `start`) drops, its place in the room is
kept for `STITY_RESUME__HOLD_SEC` seconds (45; 0 turns it off). The app comes back with a private token
and is the same person: same number, host role, settings and speaker names
([protocol](../docs/WEBSOCKET_PROTOCOL.md#reconnecting)). While someone is away:

- The room stays open, also when it is the host. If they don't return in time they leave, and the person
  who has been there longest becomes the host. `stop` (End in the app) never waits and ends a host's room.
- A line they were in the middle of is finished with 1.5 s of silence, unless someone else is talking, and
  translated. Lines are kept for them until they return (the usual 256-message inbox; live drafts are
  not sent again).
- The transcription worker stays, which is what keeps speaker numbers stable. It waits for audio, so
  a room with nobody in it uses no CPU or GPU, and everything is freed when the time is up.
- Apps that didn't ask leave at once.

Tokens are 32 random bytes. A kept place is stored under the token's SHA-256 digest, in memory only
(`services/conversation/seats.py`), and tokens never go into a log or a recording.

## Limiting open rooms

No limit by default. `STITY_ROOMS__MAX_OPEN=<n>` refuses to open more than `n` rooms at once: the app then
disables Start, says the server is full, and enables it again when a room closes. People can still join a
room that is open and come back to their own, and a room whose people are all away counts until their
seats run out. There is no limit on people per room or on connections.

## Microphone hints

On by default; `STITY_AUDIO_HINTS__ENABLED=false` turns them off. The server tells a phone whose speech
has been too quiet or clipped for most of the last 5 s, and tells it again when that ends, after 10 s at
the earliest. Each of the two hints is given once per person and conversation, so people keep reading them.
Loud background noise is not reported: the level meter cannot tell it from speech.

## Speech

Off by default; `STITY_TTS__ENABLED=true` turns it on. The server then starts one voice process on the
CPU (`core/components/tts/`) together with the models, and phones ask it to read translations aloud
with `speak`. If the process does not start, the server logs why, `ready` says `speech: false`, and
everything else works. If it dies later, it is restarted after 1 s, then 2 s, 4 s and so on up to
60 s; requests in the meantime get `speech_failed`.

| Setting (`STITY_TTS__…`) | Default | What |
|---|---|---|
| `MODE` | `supertonic` | `supertonic`, or `openvoice`, which also copies the tone of a speaker's voice |
| `MATCH_SPEAKER` | `false` | Speak each line in a voice like its speaker's. Needs a pipeline that labels speakers |
| `THREADS` | 4, or 6 for `openvoice` | CPU threads for the voice process |
| `SLOW_CORES_ONLY` | `false` | Keep the voice process off the fast CPU cores. A clause then takes about twice as long (800 against 393 ms, median) |
| `DROP_ECHO` | `false` | Drop lines in which the microphone only heard our own speech. Does nothing without `ENABLED` |
| `MAX_QUEUE` | 8 | Utterances one client may have waiting |
| `MAX_WAIT_MS` | 1500 | An utterance whose first audio takes longer is dropped, not counting time behind the same client's earlier utterances; 0 turns this off |
| `TIMEOUT_SEC` | 8 | A clause that takes longer counts as a dead process |
| `START_TIMEOUT_SEC` | 60 | How long the process may take to load |
| `PYTHON_BIN` | the Cohere worker's environment | A Python with `onnxruntime` and `numpy` |

The models are read from `~/.cache/stity_models/tts/`. They are not downloaded by themselves:
`make server-check` prints the command for each one that is missing. Text is split into clauses, and clients take
turns clause by clause, so one long text does not block another phone. The voice process runs at low
CPU priority: on a machine whose CPU is fully busy, speech is the first thing to fall behind.

With `MATCH_SPEAKER`, the last 12 seconds of each room are kept in memory. When a line with a speaker
label is finished, up to 6 seconds of it go to the voice process as that speaker's sample. Nothing is
written to disk, and the samples are deleted when the room closes or all its mics go off and on again.

With `DROP_ECHO`, the last 30 seconds of each room and the speech sent to its phones are kept in memory.
A finished line is dropped when its audio matches speech we sent, that speech covers most of the line,
and the line has no words of its own. A dropped line is not sent, translated, spoken, noted or used as a
voice sample. Its live text can show on screen until then. Translations spoken before a line is
finished wait for its end whenever our speech is found in it. If the check fails, the room keeps
all its lines and the check stays off there until all mics go off and on again. Pipelines that translate
in the room stage (`zero`, `brig`) are not covered, nor is the voice of the phone itself.

## When something breaks

| Trouble | What people get |
|---|---|
| Translation is slow or down | The original after 2.5 s, the translation when it comes (apps that send `lateTranslations`; others wait for it). Past 32 waiting lines the oldest are given up and shown untranslated |
| Translation fails on a line | That line untranslated, and the translator starts afresh. After 5 failures in a row it rests for 30 s |
| End or leaving while translation hangs | At most 2 s of waiting. Shutdown takes about 10 s |
| The recognizer stops answering | End waits 3 s for it. If its process died, all rooms wait for one restart |
| A connection drops | Their place is kept for 45 s, see [Reconnecting](#reconnecting) |
| A client is more than 30 s of audio behind | Its oldest audio is dropped |
| The usage file cannot be written | Translation goes on and the log keeps each call's cost (`[USAGE-CALL]`); the file gets the missing lines once it can be written. Paid calls stop only while neither takes them |

## Health

`GET /api/v1/healthz` always answers 200. `build` is the commit the server runs, with `+` if its
files were edited since (`STITY_BUILD` sets it where there is no git). `status` is `ok` or `degraded`; `runtime` counts rooms and
workers; `workers` says what is wrong: `recognizer` (`ok`, `behind`, `stalled`), `translation` (`ok`,
`behind`, `paused`), how many seconds each is behind, lines waiting for a translation, and usage lines
not on disk yet (`usage_unsaved`). It describes open rooms, so `ok` with no rooms open says nothing
about the models.

## What the log says

What people say is not logged, only its length (`text=<12 chars>`). `STITY_LOG_SPEECH=1` shows the words, for
debugging on your own speech. `python -m bench` turns it on.

## Metrics

`GET /api/v1/metrics` answers in Prometheus text format. `asr_chunk` is the time the transcription
stage takes per audio chunk, `mt_final` the wait from a committed line to its translation. There are
also counts of early-spoken pieces and unclear lines, plus room and worker gauges.

With speech on: `tts_first_chunk` is the time from `speak` to the first clause being ready to send (including any
wait behind earlier utterances),
`tts_clause` the time per clause. `stity_speech_synthesized_total`, `stity_speech_failed_total` and
`stity_speech_dropped_total` (stopped, too late or queue full) count utterances.
`stity_speech_default_voice_total` counts utterances of a known speaker that got the default voice,
`stity_speech_voice_failed_total` samples that could not be learned, and `stity_tts_restarts_total` and
`stity_tts_start_failed_total` process trouble. With `DROP_ECHO`, `stity_echo_dropped_total` counts dropped
lines, `stity_echo_kept_other_words_total` and `stity_echo_kept_someone_else_speaks_total` lines kept
although our speech was in them, `stity_echo_early_held_total` early pieces that had to wait,
`stity_echo_check_failed_total` rooms where the check broke, and `echo_check` is the time per check. `stity_outdated_drafts_skipped_total` counts drafts
not translated because newer text of the same line was already waiting.
`stity_translations_late_total` counts lines that waited over 2.5 s for their translation,
`stity_translations_shed_total` lines given up because too many waited, `stity_translation_failures_total` lines
the translator broke on, and `stity_audio_dropped_ms_total` audio dropped past the cap. The numbers in
`workers` of [Health](#health) are gauges here. `stity_speech_ready` and `stity_speech_queue` show the
current state.

## Connect a client

**Scripted client** (the tests). This is the quickest way to see the server work, and it needs
FLEURS in `$STITY_DATA_ROOT` (see `bench/README.md`):

```bash
PYTHONPATH=server uv run --project server python server/scripts/client.py \
  --data-root $STITY_DATA_ROOT --lang en \
  --server-log <server log> --translator-log /tmp/qwen3.5-vllm.log
```

`--lang` is the language of the loaded model (`en` or `ko`). Pass the server's log to check that
each stage ran once. It prints PASS/FAIL per check and exits non-zero on a failure.

**Web app** (`mobile/`, hosted at `STITY_WEB_URL`, default `https://stity-mobile-preview.expo.app`).
With `STAGE=dev`, scan the QR code the server prints with any phone camera. It opens
`<web app>/dev-server?url=wss://….trycloudflare.com`; the app shows the address, asks before it
connects, then signs out and restarts on that server. Or enter the printed `wss://` address in
Profile → Developer → Server. The phone can be on any network. A development build of the mobile
app takes the same address in Profile → Developer → Server. Preview and production builds use the
server they were built with — see [mobile/README.md](../mobile/README.md#configuration).

## Demo script (5 minutes)

1. Start the English server (above) in tmux. Wait for `Application startup complete`, then check
   `curl localhost:8765/api/v1/healthz`.
2. **One speaker.** Open the mobile app pointed at this server, set English → Korean and speak
   English. Partials appear while you talk. Each sentence then commits and turns into Korean about half a
   second after you stop. The scripted client measured a median of 0.4 s from the end of the
   audio to the final.
3. **A shared conversation.** Run `server/scripts/client.py --cases join` (with the flags above) in a second terminal.
   A speaker and two listeners join one named conversation, one listener reading Korean and one
   Japanese. The output shows both listeners get the same originals, each in its own language.
   Point at the server log: one `Started transcription worker` for the room, and one
   `Started <lang> translation worker` per language.
4. **Robustness.** Run `--cases lifecycle,bad`. A listener leaves and comes back, and a client
   drops mid-sentence. Bad ids and malformed frames are refused with a close code. The server
   stays healthy the whole time.
5. Stop the server with Ctrl-C. `Closing N open conversation(s)` then `Stopped STiTy server`.

## What is not there yet

- No HTTP API to create or list conversations. `GET /api/v1/rooms/{code}` only answers whether one
  is open: 204, or 404 `conversation_not_found`. A conversation exists while at least one client is
  in it or has its place kept. A client that sends no `conversationId` gets a new short code in `ready`; one that sends an
  id it was given opens or rejoins it. With `join: true`, an id that isn't open is refused with close
  code 4404.
- No join tickets. Anyone who knows an id can join it.
- No backlog: a client that joins late gets only the finals committed after it joined. Only someone who
  reconnects gets the lines they missed.
- One `targetLang` per client.

## Layout

```
app/
  main.py, __main__.py      FastAPI app and uvicorn entry (python -m app)
  config.py                 application.yml (+ production.<STITY_PROFILE>.yml, application.local.yml) + STITY_* env → ServerConfig
  startup.py                what is missing before the models load; each component lists its own in `needs`
  api/websocket.py          generic receive/send loop, close codes (4000 + HTTP status)
  api/v1/endpoints/         /api/v1/ws (conversation), /api/v1/healthz, /api/v1/metrics, room notes
  services/conversation/    joining, leaving, the transcription and per-language translation workers
  services/conversation/seats.py  places kept for people whose connection dropped
  services/coach.py         too-quiet and clipping hints per phone
  services/copilot/         meeting notes kept in memory per room
  services/echo.py          finds our own speech in what a room's mics heard
  services/speech/          one voice process, its queue per client, speaker samples per room
  services/recording.py     per-connection audio + message recording (server/logs/recordings/)
  models/                   conversation state, inboxes and feeds, audio channel mixing
scripts/client.py           scripted client that plays the mobile app (the test suite)
```
