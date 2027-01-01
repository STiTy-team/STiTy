# STiTy handoff: how to continue the experiment loop

Written 2 January 2027, updated 08:30, for the next AI agent. This one file is enough to start. Paths without a leading `/` are relative to the repo, `/home/hyoungjoojin/Desktop/projects/skkai/STiTy` (`$M` in commands). "Ledger 255" means the line with `"seq": 255` in `agent/ledger.jsonl`.

| Section | Content |
|---|---|
| 1 | Goal and rules |
| 2 | The system today |
| 3 | The loop, step by step |
| 4 | What worked and what failed (ledger 194 to 283) |
| 5 | Weaknesses and risks |
| 6 | Order of work: what to do next |
| 7 | Unfinished ideas |
| 8 | Where everything is, first hour |

**Where we stand.** All work is merged into the local branch `codeep` (through ledger 283: commit logic, GPU/CPU low-level optimization, TTS quality/speed, and streaming translation resilience), nothing is pushed. Tests on it: **372 core, 195 server, 571 app** (1,138 total, all passing). The old state is the tag `before-merge-2027-01-02`. No run is active. **First open duty: the release check (section 6, step 1) with `/mnt/T7` and datasets mounted.**

## 1. Goal and rules

**Goal:** STiTy translates a live conversation between several people, mainly Korean and English, from one microphone. Other languages may turn up unannounced. It should hear the words right, translate them without misleading anyone, give each line the right speaker, and show and speak the result fast. It is a student project (SKKU, SKKAI Audio AI lab). What has been spoken can't be taken back.

The user wants an agent that finds ideas, builds them, tests them, keeps what helps and writes down what fails, without waiting for a person at each step.

### Rules from the user

| Topic | Rule |
|---|---|
| One system | One setup that works without configuration. No profiles, options or "off by default" variants. A tested change joins the system or is dropped. **When results conflict, the simpler design wins.** |
| Main models | They stay: Cohere Transcribe 2.0 (recognizer), DeepSeek v4.1 Flash through OpenRouter (translator), the local Hy-MT2 1.8B (when the cloud is slow, down or has no key), Supertonic (voice). A further model needs a very good reason; ask the user. |
| Git | `codeep` is the mainline. Never touch `main`. Merge into `codeep` by fast-forward, on this computer. **No push, no pull request, no upload, no queueing on other machines.** Keep the `agent/rejected/*` branches and old logs. |
| Data | Sound never leaves the machine. Only transcript text may go to OpenRouter. |
| Money | OpenRouter budget $10 in total, about $5 spent. Every paid call must log its usage as it happens. Stop and find the cause when a job costs $5 more than expected. Most overspending was a bug. |
| Secrets | Never print or commit keys or `.env`. |
| Processes | Stop only what you started. Never stop or type into tmux sessions you did not create. |
| Held-out data | Numbers only, once per idea, after the dev sets pass. Never read its text. See 3.3. |
| GPU | 6 GB (RTX 1000 Ada), one GPU job at a time. |
| Kernel work | Skip code for the GPU's own instructions (Triton, CUDA graphs, number formats): not confident. Tell the user what was skipped. |
| Judging | Scores alone are not trusted. Read the output logs. A sub-agent that knows nothing about the project judges translations blind. |
| Ideas | Don't drop an idea because its first test was badly built. Check the harness and the thresholds first. |
| Speech | Plain words, short reports, conclusion first, failures included. Explain a technical term in a few words. |
| Code | No comments unless asked. Unit tests for changed modules. Simple and readable. |
| Docs | They describe what exists. When a feature goes, its text goes in the same commit; the reason goes in the commit message. |
| Commits | End the message with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>` |
| `agent/FINAL_PIPELINE_PLAN.md` | Read it, never edit, move or delete it. |
| Disk | `/home` is small. Worktrees, scratch files, runs and downloads go to the USB drive `/mnt/T7/skkai`. Check it first: `mountpoint -q /mnt/T7 && ls /mnt/T7/skkai/moved`. If it is gone, tell the user; never recreate a linked folder on `/home`. |

Files the user keeps and you don't edit without being asked: `CLAUDE.md`, `CLAUDE.local.md`, `.claude/rules/`. Read them once. The opening of `CLAUDE.md` still describes an older pipeline (Qwen3-ASR); section 2 here is right.

## 2. The system today

```
microphone(s) -> server picks the clearest phone -> speech detector (Silero, a pause of 0.8 s ends a line)
 -> Cohere Transcribe 2.0, 8-bit, decodes the last 20 s again every 0.5 s
 -> a word counts after 3 matching decodes, or earlier when the model is very sure
 -> speaker label, language from the letters, "unclear" and "sung" marks
 -> line ends at a sentence end, a change of language, a pause or 30 words
 -> DeepSeek v4.1 Flash with the last 10 lines as context; finished clauses are released while the person still speaks
    (Hy-MT2 on the GPU, or on the CPU when the card is full, takes over after 1.5 s, on errors, or without a key)
 -> number check -> screen, and Supertonic voice on the CPU
```

Words used below. **Piece** or **early piece**: part of a translation released before its line ends. **Draft**: a translation of the open line. **Margin**: how far the best next word is ahead of the second best.

| Part | File |
|---|---|
| The one configuration | `configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_prod_alpha_single_channel.yml` (version 7), chosen in `server/configs/application.yml` |
| Translation logic, used by server and benchmark alike | `core/pipeline/revising_processor.py`, `core/pipeline/commit_controller.py` (when to release), `core/pipeline/spoken_ledger.py` (what was spoken), `core/pipeline/memory.py` (earlier lines) |
| Benchmark driver of the same logic | `core/pipeline/revise.py` |
| Recognizer | `core/components/transcription/cohere/transcriber.py` (rules), `worker.py` beside it (own process with the model), `fast_engine.py` (8-bit engine), `speaker.py` (voice prints) |
| Translators | `core/components/translation/api.py` (cloud and switch-over), `core/translator/fast_hymt.py` (GPU), `core/translator/cpu_hymt.py` (CPU), `core/components/translation/number_check.py`, `glossary_gate.py` and `spoken_form.py` beside it |
| Voice | `core/components/tts/supertonic.py`, `spoken_text.py` and `numbers.py` (written to spoken words), `voice_profile.py` (which stock voice a person gets) |
| Echo of our own voice, songs, phones | `core/components/echo/reference.py`, `core/components/singing/detector.py`, `core/components/mixer/clearest.py` |
| Server | `server/app/services/conversation/workers.py` (main loop of a room), `conversation.py` and `session.py` beside it, `server/app/services/speech/service.py`, `server/app/models/audio.py` |
| App (phone and web) | `mobile/src/features/conversation/`, native sound in `mobile/modules/stity-audio/` |
| Messages between app and server | `docs/WEBSOCKET_PROTOCOL.md` |

Settings that matter, all in the pipeline file: `agreement: 3`, `hop_sec: 0.5`, `window_sec: 20`, `num_beams: 2` (two candidate texts), `sure_end_margin: 1.5`, `sure_mid_margin: 2.0`, `min_confidence: -0.5` (a line below it is shown as unclear, without a translation), `unclear_confidence: -0.25` (below it: translated, marked, not read aloud), `min_silence_ms: 800`, `context_turns: 10`, `second_try_after_sec: 0.9`, `fallback_after_sec: 1.5`, `overlap_detection: false`. `configs/pipelines/` is ignored by git: add a new file there with `git add -f`.

**Start and check**

```bash
make server-check        # loads nothing, lists what is missing and how to fix it
make server              # port 8765, all network interfaces, no public address
curl localhost:8765/api/v1/healthz
```

`STAGE=dev make server` also opens a public Cloudflare address without a password: don't. To record talks: `STITY_RECORDING__ALLOWED=true`, and "Record on server" in a development build of the app; `server/logs/recordings/<day>/<time>-<id>/lines.jsonl` then has one row per line with the speaker, the scores, the pieces and the voices. Start-up takes about a minute, and about 5.6 GB of GPU memory were in use with the local translator loaded (267). The server runs from its own environment (`uv run --project server`), installed here on 2 January. On a new computer the first `make server-check` downloads several GB for it and shows nothing for minutes: let it finish; the recognizer and the voice use `core/components/transcription/cohere/.venv`.

**Model files:** Hugging Face cache `~/.cache/huggingface/hub`: `CohereLabs/cohere-transcribe-2.0`, `tencent/Hy-MT2-1.8B`, `tencent/Hy-MT2-1.8B-GGUF` (CPU copy, needs the program `llama-server`), `Unbabel/wmt22-comet-da` (scoring only). In `~/.cache/stity_models/`: `campplus_zh_en_16k.onnx` (voice prints), `ced_tiny_int8.onnx` (songs), `tts/supertonic-3/`. The voice model has to be cut once per computer (279); `make server-check` shows the command.

## 3. The loop

### 3.1 One round

1. **Choose** the next item from section 6. Faults in our own code come before new ideas. Look for earlier attempts: `grep -i <word> agent/ledger.jsonl`, section 4, `agent/idea_results/`.
2. **Reproduce the fault in today's code**, or measure how often the problem occurs. Many ideas ended here: the count was too small to matter (205, 207, 219, 234, 275).
3. **Write the pass mark before any run**, to `/mnt/T7/skkai/scratch/<name>/PASS_MARK.md`: what must improve and by how much, what may not get worse, on which data, and what happens on a miss. State the time of writing. A later change of the mark is written down openly as a deviation. Good examples: `/mnt/T7/skkai/scratch/one/PASS_MARK.md`, `/mnt/T7/skkai/scratch/final/PASS_MARK.md`, `/mnt/T7/skkai/scratch/voice-quality/why/PASS_MARK.md`.
4. **Own worktree** (3.2). One change per experiment. Commit: the benchmark refuses uncommitted changes under `core/`, `bench/` and `Qwen3-ASR/`.
5. **Unit tests** (3.2). A test for a fault must fail on the old code.
6. **Cheapest test first.** A replay of saved recognizer output costs no GPU. Then a fast run, then a run at real speed only if delay is the question.
7. **Compare** (3.4), then **read every changed line**, not only the scores.
8. **Blind judge** when translations changed (3.5).
9. **Decide** by the pass mark. A miss stays a miss in the record. Keep near misses marked as such.
10. **Write it down:** one ledger line, the status cell of the idea in `ideas/STiTy improvement plan.md` (every row with the same idea), a short result file in `agent/idea_results/`, and this file if the order of work changes.
11. **Merge**, test the merged state, remove the worktree:

```bash
git -C $M merge --ff-only agent/x/<name>
git -C $M worktree remove /mnt/T7/skkai/worktrees/<name>
```

Ledger line, one JSON object on one line: `seq` (next is 280), `id`, `date`, `hypothesis`, `result` (numbers), `decision`, `caveat` (what it doesn't show), `cost_usd`.

### 3.2 Worktree and tests

```bash
umask 022
M=/home/hyoungjoojin/Desktop/projects/skkai/STiTy; N=<name>; W=/mnt/T7/skkai/worktrees/$N
git -C $M worktree add -b agent/x/$N $W codeep
ln -s /mnt/T7/skkai/moved/STiTy/agent/logs $W/agent/logs
ln -s /mnt/T7/skkai/moved/STiTy/agent/runs $W/agent/runs
ln -s $M/bench/.venv $W/bench/.venv
ln -s /mnt/T7/skkai/moved/STiTy/bench/metrics/comet/.venv $W/bench/metrics/comet/.venv
ln -s $M/core/components/transcription/cohere/.venv $W/core/components/transcription/cohere/.venv
```

- Without the first two links, logs and runs stay in the worktree and vanish with it.
- **Never link `node_modules`** between worktrees: pnpm then breaks the original. Run `pnpm install --frozen-lockfile` in the worktree.
- All core and server tests in about 12 s, without the GPU (the server tests run with the packages of `bench`; `make test-server` is the official way): `cd $W && bash /mnt/T7/skkai/scratch/field/check.sh`. The official ones are `make test-core`, `make test-server` and `make test-mobile`.
- App: `cd $W/mobile && pnpm exec jest --ci && pnpm exec tsc --noEmit`.

### 3.3 Data

Config names are the files in `configs/datasets/`. "devlong" plays each talk as one live session. The sets are in `/home/hyoungjoojin/Desktop/projects/skkai/datasets`. Times are for one fast run with scoring.

| Config | What it is for | Time |
|---|---|---|
| `northstar_ko+en-en_devlong` | The team's acted Korean and English dinner, scenes 1, 2, 5, 6. Regression check, speaker labels | 5 min |
| `northstar-v3_ko+en-en_devlong` | Four YouTube talks with human subtitles. Regression check | 13 min |
| `northstar-chaos_open-en_devlong` | The dinner talks with guests in ja, zh, es, fr, vi, calm and noisy. Languages, noise, speakers | 12 min |
| `northstar-field_open-en_devlong` | 80 real recordings in 7 languages, tagged by situation. **Main set for finding faults** (`agent/FIELD_LOOP.md`) | 47 min |
| `northstar-field_open-en_silentlong` | 12 recordings of noise, chatter and songs. Any caption is invented | 11 min |
| The same with `-ko` instead of `-en` at the end of the language part | Korean output | not stated |

**Off limits, except for one look at the numbers per idea after dev has passed:** every config ending in `_test`, `_testlong` or `_sealedlong`, northstar scenes 3 and 4, the V3 videos 2VYaFU_jUQk, Fa9WJMrQLvw, UTWFBdPI6m4 and hawZXivP9aE. Never open the folder `northstar-field-sealed`, never `/mnt/T7/skkai/scratch/field/work` (it holds sealed texts), and never the texts of runs tagged TEST. Northstar 3 and 4 are no longer clean. Nobody has listened to the field references: compare two runs, never quote the absolute error.

### 3.4 Run and compare

One run, from the worktree:

```bash
set -a; . $M/.env; set +a
export STITY_DATA_ROOT=/home/hyoungjoojin/Desktop/projects/skkai/datasets TMPDIR=/mnt/T7/skkai/scratch/tmp UV_NO_SYNC=1
export STITY_MT_CACHE_PATH=/mnt/T7/skkai/cache/mt_exact.sqlite STITY_BENCH_PACE=fast
P=asr.cohere-2b+mt.deepseek-v4.1-flash_prod_alpha_single_channel
bash agent/bench_local.sh $P northstar_ko+en-en_devlong MYTAG      # the last output line is the run folder
```

`agent/bench_local.sh` switches uploads off; don't start the benchmark without it. A run folder holds `items.jsonl` (every record of every line), `comet_inputs.jsonl`, `comet_scores.jsonl`, `events.jsonl`, `summary.json`.

- **Two or more runs** go into one script in a new tmux session, one after the other, with a marker file at the end (`echo DONE > .../x.done`) and one line per run (`TAG folder`) in a `.runs` file. Long jobs started as children of the agent die with it. Templates: `agent/run_six.sh`, `agent/run_one.sh`. Before the first run, such a script waits until no `python -m bench` and no `cohere/worker.py` runs.
- **Translation cache** (`STITY_MT_CACHE_PATH`): an identical request gets the stored answer, so a comparison shows only what the change did, and costs less. A changed prompt misses the cache. Unset it for delay runs.
- **Fast pace** (`STITY_BENCH_PACE=fast`) is for words, translations and speakers. Sound comes about three times as fast, so fewer early pieces appear (414 to 233 on the same change that gave 124 to 139 at real speed; 262, 263). It says nothing about delay.
- **Real speed** (leave the variable unset) is for delay. One talk of nine minutes: `/mnt/T7/skkai/scratch/one/northstar-v3_ko+en-en_onetalk.yml`. Always run both sides one after the other on a quiet machine.
- The benchmark can't show: echo, several phones, the network, the app, late lines being skipped, or how the voice sounds. For those: server tests, a scripted client against the real server, headless Chrome, a person.

| Tool | Shows |
|---|---|
| `python3 agent/compare_runs.py RUN_A RUN_B` | Word errors, letter errors, COMET, delay, which talks got better or worse |
| `python3 -I agent/compare.py RUN_A RUN_B` | The same with ranges of chance; says when COMET is missing |
| `bench/.venv/bin/python agent/eval_split.py RUN_A RUN_B --show 15` | Missing, misheard and added words apart; an empty translation counts as 0 |
| `python3 agent/speaker_lines.py RUN...` | Lines with the right speaker (northstar, V3, chaos) |
| `python3 agent/same_lines.py RUN_A RUN_B` | Whether the finished transcript lines are identical |
| `bench/.venv/bin/python agent/field/report.py DATASET_DIR RUN_A RUN_B` | Field set by situation. Use this, not the headline numbers |
| `python3 -I agent/spend.py --budget-usd 10 --since 2026-12-22T15:00` | Money. Each worktree has its own `translation_usage.jsonl`: pass it with `--usage`, and add them up before you delete a worktree |
| `/mnt/T7/skkai/scratch/idea5/exact.py` | Exact replay of speaker decisions without the GPU |
| `bench/.venv/bin/python agent/replay_numbers.py` | Number check on and off over saved runs |

### 3.5 Metrics, chance and judging

- **Word errors (WER):** share of wrong, missing and added words; smaller is better. The recognizer gives the same text on a repeat, so **any change in words comes from your change**. But 32 to 45% of these errors may sit in the references (247): judge a small difference by the changed lines.
- **COMET:** a model's score of a translation against a reference, 0 to 1, higher is better. Two runs of the same system differed by up to .012, and 115 of 501 translations were worded differently (252). Less than that is not a result.
- **Right speaker:** of about 575 lines on northstar and chaos. Changes of 5 to 10 lines are weak evidence.
- **Delay:** one talk, one run is weak. Look at the average, the median and the slowest 5%.
- **Blind judge:** put only the lines that differ into a sheet, in shuffled order with neutral names (x, y), and keep the key in another file. Start a sub-agent with no context. Tell it to read only the sheet and a task file, to judge by reading and not by script, and to mark ties and serious errors. Use two judges, or swap the order. Task texts that worked: `/mnt/T7/skkai/scratch/who/TASK.md` (comparison), `/mnt/T7/skkai/scratch/judge_field/TASK.md` (finding errors). Use sub-agents as judges; no paid model is needed.
- You can't hear. Two recognizers reading the voice show whether words are understood, not whether it sounds good. Let the user listen: short files, old against new.

### 3.6 Traps we fell into

| Trap | What to do |
|---|---|
| A "paused" job kept running and loaded the CPU during a delay measurement (276) | Check with `ps` that nothing else runs; note the load beside the number |
| Two sides of a delay test ran under different load or on different machines | One after the other, same machine; repeat the old side |
| Times and dates were guessed in notes | Run `date` |
| The benchmark ignored a setting, so both sides were the same system (248, corrected in 252) | Prove that the change is active: at least one output or request must differ |
| The export left out the early pieces, and 285 translations looked missing (256) | A full translation is the pieces plus the rest: join them before anybody judges |
| A test script averaged wrongly and made a second recognizer look good (213, corrected in 214) | Recompute a surprising number in a second way |
| Status files were missing, and a script took a dead run for a finished one | Check `summary.json` and its `status`; write FAILED into the `.runs` file |
| Another job held the GPU, and the first results were void (267) | Look at `nvidia-smi` and wait for leftover `cohere/worker.py` processes |
| Rules chosen and tested on the same recordings (266) | Fix the rule on one part and check it on lines nobody has seen |
| Comparing delay with runs before ledger 253 | Don't: the old benchmark translated in parallel, which the server never did |
| Old scripts set names of settings that are gone | The server now names them and stops (278): repair the script |
| The code lines named in section 7 are from commit 9c793e04 | They may have moved a little: search for the function |

## 4. What worked and what failed

### 4.1 The merged version in numbers

| | Earlier setup | Now | Evidence |
|---|---|---|---|
| Word errors, northstar / V3 / chaos | .1149 / .1383 / .2200 | the same | 216, 262 |
| COMET, the same sets | .7899 / .7951 / .8152 | .7936 / .8018 / .8205 | 262; each gain is within chance |
| Lines with the right speaker | 438 of 576 | 473 of 575 | 250, 262 |
| Field recordings: letter errors, COMET | .164, .737 | .164, .739 | 263 |
| Lines of street musicians read aloud | 29 | 1 | 262; two recordings |
| Word errors with four phones at a table | 29.5% | 16.9% | 269; simulated room |
| Misheard words of our voice, per 1,000 | 87 | 19 | 261; counted by two recognizers, before the last voice step |
| Cut to finished translation at real speed, average / slowest 5% | .106 / .564 s | .093 / .441 s | 263; one talk |

**The transcript words did not get better in this phase. Hearing is the largest remaining loss:** 28 of 38 misleading lines (219), 156 of 272 serious field errors (256).

### 4.2 Merged

| Change | Effect | Ledger | How sure |
|---|---|---|---|
| Ten stock voices matched to people, first clause prepared early | First sound 316 to 235 ms at the median in one test (five steps to three) | 194, 197, 200 | Steps raised again later |
| Voices of quiet, far speakers get a voice print | Real table recording 13% to 31–47% coverage | 199 | Good |
| Exact translation cache, split word errors | Small changes become visible | 201 | Tool |
| Number check before speaking, one more try | Lost numbers 4 to 1 of 226, no good line changed | 202 | Good |
| Voice-print model no longer spins its CPU threads | CPU per call 88 to 36 ms | 203 | Good |
| 10 earlier lines instead of 2 for the translator | Judges 65:31 on held-out talks, serious errors 27 to 15 | 206 | Good; wrong persons not solved |
| Browser noise suppression off in the web app | Word errors 17.3% to 14.3% | 210 | Six clips; phones not measured |
| Overlap recovery, quiet leveling and overlap detection off | Word errors .3 to 1 point lower, 10 more lines with the right speaker | 211, 216, 222 | Quiet leveling is a near miss |
| Waiting Korean lines are spoken in shorter words; ready audio plays faster | Skipped lines 13.8% to 4.6% | 212, 225 | Simulated queue |
| Microphone hints (too quiet, clipping), once per talk | None on 32 good recordings | 218 | Use by people not tested |
| New live talk screen | 50 of 51 recorded lines exact | 220 | No real phone |
| No early speech in a mixed or new language | Wrong pieces 8 of 44 to 0; those lines wait 6 s longer | 224 | Good |
| Hy-MT2 on the CPU when the GPU is full | Half of the lines in .74 s, COMET .842 against .847 | 228 | Good |
| Ten small faults from the field test | See `agent/idea_results/field_small_faults.md` | 231, 232 | Unit tests; no phone |
| Build number, one log row per line | The next test with people can be read afterwards | 235 | Not tried in a real talk |
| Late sound of one phone is put where it belongs | A 1.6 s hole is gone | 236 | Test only |
| Steadier voice per person | Usable quiet samples 14% to 98% | 237 | Nobody listened |
| One system instead of four profiles | `make server` runs everything | 240 | Good |
| Languages added or removed during a talk, 13 in the app | No line lost in 800 random changes | 241, 232 | Scripted server, web only |
| First words | 3.5 s to .76 s, the overlap detector loaded too late | 242 | One clip |
| Sound kept while the connection is gone, up to 20 s | 10 lost words to 0 | 245, 246 | A phone used alone, not in rooms |
| Six settings removed | Words identical, delay equal | 248, 273, 276 | Good; delay on one talk |
| Faults found by outside reviewers | 12 in the app, 10 in core and server, several more at night | 249, 251, 270 | Good |
| Benchmark runs the server's own logic | `revise.py` 951 to 245 lines | 253 | Good |
| A finished line overtakes stale drafts | Slowest 5%: .654 to .587 s | 254, 263 | Replay and one real talk |
| Chinese-English voice-print model | 469 instead of 440 of 576 lines; the old model with new limits reaches 450 | 255, 262 | Good |
| Songs are recognized, marked and not read aloud | 32 of 38 lines; 4 of 1,133 spoken lines wrongly | 259, 262 | Two street recordings |
| A started translation is finished from its last words | Made-up sentences 11 to 0 on 522 new lines; delay +4.6 ms | 260 | Good; delay mark was relaxed openly before the second test |
| Prices, dates, units and letters written out for the voice, four steps | Misheard words down 72% on held-back lines | 261 | First clause 62 ms later, mark of 50 missed |
| 30 voices instead of 8 in a room | 62% to 79% right in a long joined talk | 265 | Joined from short clips |
| An unannounced language needs a first line of four words | Stray lines that pass 32 to 15 of 84 | 266 | Chosen on the same data |
| The clearest of several phones is heard | See 4.1; a live test on the real server showed no gain over one phone (77 and 83 wrong of 475) | 269, 274 | Simulated |
| Margin of rescued word pieces | One line of 1,133 | 271 | Correct, tiny |
| Lines held back in doubt carry the unclear mark | 90% of 90 foreign clips silent or marked | 275 | Counted from the same run |
| Names with another number are another name; faster matching; misspelt settings stop the server; 256 KB per message; honest `compare.py` | Worst name match 237 to 20 ms | 278 | Good |
| A fifth voice step without its second half | The user called it "much better"; misheard words 41 to 32 of 220 lines | 277, 279 | One listener, not blind |
| Commit logic fixes: keep agreement history across `_trim` + 80 ms frame-grid cuts; transient empty decode preserves history/partial/`unsettled`; muted zero frames excluded from noise floor; single-pass `W` op for rehear; clear stale draft on context update (C8.2, C10.1, C4.1, C8.1, C12.19) | 8 new unit tests; eliminates 1.5 s trim stalls, empty-decode audio loss, muted noise-floor bias, and multi-hop rehear | 280 | Unit tests; devlong replay pending datasets |
| GPU/CPU low-level optimization: encoder pointwise `Conv1d` to FP8Linear, fused encoder QKV/FFN, Ada FP8 `use_fast_accum=True`, fused 2-beam GEMV, `seq_len>=8` Tensor-Core prefill (zero graph break), shared single-beam cross-KV pool + CUDA graph pool, GPU mel fbank, overlapped CAM++ thread, Hy-MT2 `M>=4` Tensor-Core prefill + head/tail truncation, smooth-FFT echo `to_rate` + shared line FFT (C8.21, C8.22, C8.24, C8.28, C8.31, C8.32, C8.43, GPU-17, C12.31, C7.9, C12.18, C3.5) | Cohere VRAM alloc 2,581 to 2,278 MB (-303 MB), reserved 2,957 to 2,481 MB (-476 MB); fbank+encode 10 s 67.7 to 30.4 ms (2.23x), 15 s 92.3 to 38.7 ms (2.38x); prefill len=90 14.9 to 7.7 ms (1.95x); beam=2 step 2.22 to 2.00 ms; CAM++ 28.9 ms overlapped; Hy-MT2 prefill M=6 22.2 to 17.7 ms; echo `to_rate` 16.6 to 3.8 ms (4.35x), `is_echo` 24.6 to 18.3 ms | 281 | RTX 1000 Ada benchmarks + EN/KO ASR parity; full devlong WER replay pending datasets |
| TTS smooth-FFT resampling, 20 ms frame-RMS trimming (-40 dB) + cosine fade-out, `unfinished` continuation cadence (comma + 0.12 s clause pause), deterministic per-voice RNG seed (C13.4, C13.6, C13.12, C13.17) | `resample_audio` 21.72 to 4.57 ms (4.75x); sibilant endings preserved; unfinished pieces avoid forced full stops; bit-exact repeat per voice | 282 | Benchmarks + unit tests; listening check pending |
| Cloud streaming keep-alive drain + 60 s pool expiry, per-phase TTFT/stall stream timeouts, selective circuit-breaker error filtering, length-scaled short glossary thresholds (C12.1, C12.2, C12.4, C11.4) | Long healthy streams no longer aborted at 1.5 s; 400/422 and `EmptyReply` do not trip breaker; short terms require stronger phonetic proof | 283 | Unit tests; online keep-alive count pending |

### 4.3 Tried and rejected: don't repeat without a new reason

| Idea | Why it failed | Ledger |
|---|---|---|
| Listening again in short pieces (M48) | No words gained, 80 extra decodes on noise | 199 |
| Picking results up by signal (change 18) | The 45 ms exist only in the benchmark | 203 |
| Listening again to skipped turns (9) | Even with perfect borders it reads 3 of 27 | 204 |
| Language per word (3) | About 2 wrong labels in 177 lines are left | 205 |
| Memory for names, by hand or self-filling (6) | 0.7 repairable places per ten minutes, 2 were needed | 207, 217 |
| Naming the left-out Korean subject (11) | Right in 24 of 35 | 208 |
| Phrase sets per scene (17) | Serious errors 2 to 3 | 209 |
| A second recognizer as reader or as sign of doubt (10) | Reads 0 of 38 failed turns; confidence is as good (AUC .94) | 213, 214 |
| Faster catch-up by counting joined lines | 33 lines skipped as before | 215 |
| Sentence meaning as a release signal (16) | AUC .65, no better than simple signs | 221 |
| 35 variants of opening, merging and matching speakers (5) | Every gain breaks too many right lines | 223 |
| Re-scoring held drafts, imagined endings, patience rule (15) | .15 s on average, 3 of 25 wrong | 226 |
| Last draft as a guess for the local translator (19) | 12.6% faster, mark was 15%; 19% other texts | 227 |
| Decoding when a word ends (21) | .075 s at best | 229 |
| Overlap: second listening and gated separation (13, 14) | 14 words found, 35 wrong, 209 repeated | 230 |
| Checking each translation for alphabet, length, refusal | 1 real catch in 1,202 lines | 233 |
| Clause hold, pause plus ending, split at speakers, Hy-MT3 (F17-A, B, D, F) | Counts under their stop rules | 234 |
| Pitch rule for male or female voice | Clean clips 1.1 points worse | 237 |
| Special request for cut-off sentences | 2 wins, 3 losses, 23 ties | 238 |
| 30B translator in normal memory (22) | Loses 15:31 to the cloud; 13 GB | 239 |
| Loading the recognizer earlier by a rehearsal | .14 s | 242 |
| Prompt sentence against spoken orders; Korean-only instruction | No change; 53% instead of 60% wins | 243, 244 |
| 20 earlier lines; "keep the person open" | No clear gain; more serious errors | 264 |
| Rules against phantom speakers (18) | A third fewer cost 12 right lines | 265 |
| Speaker names for the translator | 42:32, wrong persons 6 to 9 | 268 |
| A guard for laughs and typing; language model of TinyASR (TA-1) | Only 3 of 320 sounds give a line, all marked | 275 |
| Voice cloning with Qwen3-TTS | 2.4 GB, barely real time, copies room noise | 194 |
| Async GPU-CPU token readback overlap in Hy-MT2 (C12.13) | Python gap between `.item()` and `.replay()` measured < 0.1 ms (stop rule: < 0.5 ms) | 281 |
| FP8 `use_fast_accum=True` in Hy-MT2 | Memory-bandwidth-bound at M=48 (17.41 vs 17.53 ms, no gain) | 281 |

Near misses worth another look with better data: quiet leveling on real quiet recordings (A-U2, .7 points, mark was 1), last draft as a guess (C12.14 has a new form).

## 5. Weaknesses and risks

**What goes wrong for users**
- Misheard words: names, Korean terms, noise, people talking at once. Overlapping talk is mostly lost.
- Who is meant: Korean leaves out the subject, and the translator sometimes says "I" for "you". Not solved.
- On the field set only about 58 of 80 talks can be followed from the translations alone (256).
- Phantom speakers; 102 of 575 lines carry a wrong label or none.
- 14 of the 15 remaining invented pieces are words the recognizer later took back.
- 9 of 90 clips in Thai, Russian and Indonesian pass as normal lines.
- The local translator without a key is clearly weaker.
- Two connection losses in a row can lose speech. A recognizer that fails between two steps can lose the lines of that step (270, read in the code only).

**What nobody has tested**
- Real phones, iPhones above all, real loudspeakers and echo, screen readers, several real phones in a room.
- A real talk with other people on this version. The test plan is `agent/PHONE_TEST.md` and the FT lines in 7.3.
- The voice: one listener.
- Languages other than Korean, English, Japanese, Chinese, Spanish, French and Vietnamese.

**Risks**
- **The app's privacy page is wrong.** It names Google, OpenAI and Anthropic as audio processors and says transcripts stay on the phone. Three things are true instead: sound goes to our server, text goes to OpenRouter, and talks can be saved on the server.
- Sound passes through Cloudflare when phones use the tunnel (C14.2).
- Meeting notes need only the room code and an id that the whole room knows (C14.6). There are no accounts, no limit on rooms and no password.
- Recordings and logs are never deleted by themselves (C15.4).
- A recognizer that hangs is not always noticed (C8.4).
- The version in `codeep` has not passed its release check yet.

**Decisions only the user can make** (more in 7.3)
1. What the privacy page should say, and who checks it.
2. Whether the Cloudflare tunnel is acceptable for sound.
3. Whether people outside the team will use it soon. If yes, C14.2, C14.6, C15.3, C15.4 and C15.5 move to the front.
4. Who can listen to 50 field references in Korean (TA-3), and who can lend an iPhone and an Android phone.

## 6. Order of work from 2 January 2027

Rule: confirmed faults in our own code before new ideas; each fault is reproduced first. The details of every ID are in 7.1.

| Order | What | Items | State on 2 January, 08:30 |
|---|---|---|---|
| **1** | **The release check** | below | **Open. Run with `/mnt/T7` + datasets mounted** |
| 2 | A voice that sounds better | C13.6, C13.12, C13.4, C13.17 | **Done in code (282)** alongside C13.2 (279). Listening comparison by a person still open for C13.6, C13.12, C13.17 |
| 3 | Comparisons that tell the truth | C16.18 | Done (278) |
| 4 | Small confirmed faults | C10.14, C8.17 | C11.1, C11.2, C14.12, CF-14 done (278); **C8.2, C10.1, C4.1 done (280)**; **C11.4 done (283)** |
| 5 | Cloud translator: connection, limits, honest failures | C12.3 | **C12.19 done (280)**; **C12.18 done (281)**; **C12.1, C12.2, C12.4 done (283)** |
| 6 | Nothing gets lost | C8.4, C8.5, C2.8, C15.1, C15.2 | **C8.1 done (280)** |
| 7 | Talking over our own voice | C10.13, C3.7, C3.3 | Open; the last proof needs a loudspeaker (**C3.5 done in 281**) |
| 8 | Delay inside one decode | C7.8 | **C7.9 done (281)**; **GPU mel fbank replaces C8.42 (0.22–0.30 ms, 281)**; **GPU kernels C8.21, C8.22, C8.24, C8.28, C8.31, C8.32, C8.43, GPU-17, C12.31 done (281)** |
| 9 | Who is speaking | C7.5, C7.3, C7.13, then C7.1, C7.2 | Open. Stop if the replay gains under 5 points |
| 10 | Server and benchmark closer together | C16.2, C16.3, C14.13, C16.15 | Open |
| 11 | Left from 1 January | TA-7, TA-3, F12-k, F13-c, F17-E, F17-G, F4-c, F4-g, A-X5 | Open |
| 12 | The rest | 7.2 | Open |
| Low | More models beside the main ones | TA-5, TA-6, C8.8, C8.9, C2.4, C12.23, C12.25 | Ask the user |
| – | Needs the user, a phone, kernels, training | 7.3 to 7.5 | Waiting |

### 6.1 The release check

The user stopped it on 2 January to merge sooner. Only northstar dev ran: word errors .1149, COMET .7955, right speaker 142 of 168, the same as before. That run was made before ledger 278 and 279 were merged.

1. Make a fresh worktree from `codeep` (3.2) and freeze it. A repair after the first run means that the touched sets run again.
2. Copy `agent/run_six.sh` to a new name. It points to the worktree `candidate`, which is **older than `codeep`**: change that name to your worktree, write to a new `.runs` file, use new tags, and remove the lines that wait for the `go` file or create `/mnt/T7/skkai/scratch/final/go` yourself. The comparison side `speakers` stays as it is. Add `northstar-field_open-en_silentlong`.
3. Dev first: northstar, V3, chaos, field, silent. Compare with the CAND runs in `agent/logs/one.runs`. Marks, from `/mnt/T7/skkai/scratch/final/PASS_MARK.md`: word errors within .001 on the three sets, COMET within .012, right speaker at least 469 of about 575, field letter errors at most .2 points higher, at most 20 of 84 stray-language lines pass, at most 8 of 32 real lines of unannounced languages are marked.
4. Only then one look at the sealed field set and the held-out talks, numbers only, against `speakers`: word or letter errors at most .2 points higher, COMET at most .012 lower on each. A miss within chance is written down; a clear miss goes to the user, because the merge has already happened. The way back is the tag `before-merge-2027-01-02`.
5. Ledger line, then remove the old worktrees (8.2).

**Waiting for a free GPU: 21 removal runs.** Seven settings are taken out one at a time on three sets: two candidate texts (`beam1`), the speaker's usual language (`nolangprior`), joining of short fragments (`nomerge`), listening again after gaps (`nogap`), cuts at language changes (`nolangcut`), 4 instead of 10 earlier lines (`ctx4`), shortcuts for sure words (`nosure`). Configs and marks: `/mnt/T7/skkai/scratch/round2/`, script: `agent/run_round2.sh`. They never ran. Compare the configs with today's pipeline file first, and change the worktree in the script (it says `speakers`) and the markers it waits for. About 3.5 hours. A part that earns nothing goes.

## 7. Every idea that is not finished

Made by a script from the index in `ideas/STiTy improvement plan.md`: 1,190 of its 1,406 entries, on 1,118 lines. The other 216 are finished (done, rejected, dropped or not relevant).

**How to read it**
- Several IDs on one line: the same idea from different lists. Update all of them in the index.
- "–" means not stated in the source. Then the first step is a count or a test of your own, and a pass mark.
- **State:** "fault confirmed" = the fault was read in our own code. "do", "test first", "later", "not tested" = the verdict of the source, not ours. "partly", "half done" = what is left is named. "open" = nobody has touched it. "check: change N closed" = the idea belongs to a change that was closed; find out whether this variant was covered before you spend time on it. Mostly it was.
- **The closed changes:** 1 number check, merged (202). 2 shorter wording and faster playing, merged (212, 225). 3 language per word, not built (205). 6 name memory, not built (207, 217). 9 listening again and timing heads, rejected (204, 214). 10 second recognizer, rejected (213, 214). 11 subject cue rejected, 10 earlier lines merged (206, 208). 17 phrase sets, rejected (209). 18 pickup rejected, less spinning merged (203).
- Plain numbers in brackets and "ledger" are ledger lines; "seq" too. "Change N" is a numbered change of Part A of the ideas file. Numbers such as 15.1, 12.32 or "document 1" in Part C texts mean C15.1, C12.32 and Part A. "Tab N" means chapter FN of Part B. "In print" = claimed in a paper, not measured here.
- Words such as "cloud", "hybrid" and "local profile" are from before ledger 240: there is one system now. Cloning is no longer in the code.
- **Full text of an entry:** `grep -n "C12.1\b" "ideas/STiTy improvement plan.md"`. The index row names its section. The file has notes called "Conflict C1" to "C36" where the sources disagree (section "Where the documents disagree").

### 7.1 In the order of work

#### Order 1. What is left of the removals (1)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **A-X5** | Test removing the third matching decode (seq 92), last and alone | Delay | Alone, last | A related loosening cost over 1 point of word error (seq 43) | needs GPU | open; the other settings of the removal table are gone (276). Today `agreement: 3` |

#### Order 2. A voice that sounds better (4)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C13.6** | Do not cut off the end of the last sound | Comfort | Play ten clips that end in s, sh, 요 or 스, both ways, without saying which is which. | – | 1 hour; needs people | Do; fault confirmed (core/components/tts/base.py:53): one limit at 2% of the peak |
| **C13.12** | An unfinished piece must not sound finished | Comfort, delay | Make ten split sentences both ways and listen without knowing which is which. | – | half a day; needs people | Do; fault confirmed (core/components/tts/supertonic.py:112): a full stop is added to every piece |
| **C13.4** | Change the sample rate at a friendly length | Delay | Time the function inside `worker_proc.py` on 20 real clips. | – | 1 hour | Do; fault confirmed (core/components/tts/base.py:36, core/components/echo/reference.py:47) |
| **C13.17** | One fixed starting noise per voice | Reliability | Try 5 seeds on 10 sentences without saying which is which. | If nobody has a preference, keep the fixed noise only for storing clips and for tests. | 1 hour, plus 1 hour of listening; needs people | open: new random noise for every piece (core/components/tts/supertonic.py:269) |

#### Order 4. Small confirmed faults (6)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C8.2** | Keep the count “heard three times” when the window is trimmed | Delay | Replay the long recordings with and without the line; if word error rises by more than .001, put it back. For the grid, decode 50 windows from the cut and from the cut plus 80 samples. | If the text never differs, the grid matters only for caching. | 1 hour, plus a replay of the long recordings | Do; fault confirmed (core/components/transcription/cohere/worker.py:1033): the history is emptied after a trim |
| **C10.1** | An empty or shorter decode is not a vote | Reliability, slowest words | Count in the logs how often a decode is empty or a mere beginning of the one before. | Below 1%, fix only (c). | half a day | Do the sound cut now, test the rest first; fault confirmed for part (c) (core/components/transcription/cohere/transcriber.py:422): one empty answer cuts the kept sound to 2 s; the rest is open |
| **C10.14** | Don’t swallow a real repeated start | Accuracy, lost answers | Log every cut with the source line for a day. | If no cut ever meets a repeated source word, this is only insurance. | half a day | fault confirmed (core/components/translation/api.py:87): a real repeated start is cut off |
| **C11.4** | Short names need more proof | Accuracy, fewer wrong hints | Count, in saved prompts, the hints for terms that nobody said. | Under 1 in 200 lines, skip this. | half a day | fault confirmed: one limit of .72 for every length, still so after ledger 278 (core/components/translation/glossary_gate.py, select_glossary_terms) |
| **C8.17** | Check that the recognizer’s timing head uses its own word list | Reliability | One Python line on the laptop that compares the two numbers settles the question. | – | 1 hour for the check, half a day with the counter | Do; open: align() checks no word list (core/components/transcription/cohere/worker.py:545); a precaution, not a known fault |
| **C4.1** | Do not count muted audio as the quietest sound in the room | Delay, reliability | Replay any recording with 2 s replaced by zeros and compare the early releases. | – | half a day | Do; fault confirmed (core/components/transcription/cohere/worker.py:55 and core/components/telemetry/acoustic.py:109): exact zeros count as the quiet level |

#### Order 5. The cloud translator: connection, limits, honest failures (6)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C12.1** | Keep the connection to the cloud translator open | Delay of streamed drafts | On the laptop, log httpx’s `connect_tcp` and `start_tls` events for 50 drafts. | Far fewer than 50 means that your newer code already fixed it. | half a day | Do; fault confirmed (core/components/translation/api.py:839): reading stops at the end mark, before the stream is finished |
| **C12.2** | Limit the wait for the first word and the gap between words, not the whole answer | Delay, reliability of streamed drafts | Count `[TRANS-STREAM-ERROR] TimeoutError` lines in your hybrid logs. | Zero in an hour of talk means low priority. | half a day to a day | Do; fault confirmed (core/components/translation/api.py:520): the limit is on the whole answer |
| **C12.3** | Tell “the translator failed” apart from “there is nothing to say” | Reliability | Run the 402 case of idea 12.32 in your tree. | If the exception reaches the worker, this was fixed after b00d57d. | half a day | Do; fault confirmed (core/components/translation/api.py:532): a failure returns empty text |
| **C12.4** | Don’t punish the cloud for one bad line, or for your own pause | Reliability | List all failures of the last weeks by type. | If they are all real outages, only (b) matters. | half a day, together with 12.2 | Do; fault confirmed (core/components/translation/api.py:321): every kind of failure counts the same |
| **C12.18** | When the prompt is too long, drop the middle and never the instruction | Reliability in rare cases | Log the longest prompt in a day of replay. | Under 500 tokens, add only the log line. | 1 to 2 hours | Do; fault confirmed (core/translator/fast_hymt.py, generate): only the end of a long prompt is kept, so the instruction goes first |
| **C12.19** | Forget the saved draft when topic or terms change | Accuracy in rare cases | Write a unit test: draft, change the glossary, finish with the same words, and look for the new term. | – | 1 hour plus a test | Do; fault confirmed (server/app/services/conversation/workers.py:418, core/pipeline/commit_controller.py:195): the saved draft stays |

#### Order 6. Nothing gets lost (6)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C8.4** | Let a broken recognizer process die, and make “hello” prove the GPU works | Reliability | Make `stream.feed` raise “CUDA error: an illegal memory access” once per process, and watch on the laptop whether the room recovers. | – | 1 day | Do; fault confirmed (core/components/transcription/cohere/worker.py:1395, transcriber.py:554): errors are answered and the process lives on; the check only reads "hello" |
| **C8.5** | When the recognizer hangs, save where it hangs | Reliability | Put `time.sleep(10)` into a decode and look into the log for the signal’s dump. Then sleep longer than 20 s to see the timer fire. | – | 1 hour | Do; open: no stack dump on a hang found |
| **C8.1** | Decode finished sound once, not once per half second | Delay | Take saved lines marked `[ASR-REHEAR]` and compare the text of both ways; if more than 2% of the words get worse, keep the steps. | in the test | 1 day with tests | Do; fault confirmed (core/components/transcription/cohere/transcriber.py:456, :509): finished sound goes in as live sound |
| **C2.8** | What you press during a reconnect must not vanish | Reliability | To see the fault, switch the host’s phone to flight mode, mute a guest, switch flight mode off and look. | – | half a day; needs phone | Do; fault confirmed (mobile/src/features/conversation/model/conversation-controller.ts:484): the press is lost when there is no session |
| **C15.1** | Write every line down the moment it exists | Reliability | Close the app by force in the middle of a talk and open it again. | If the lines are there, you have this already. | 2 days | Do; open: the app's store keeps only preferences (mobile/src/stores/persisted-storage.ts); where lines go in a crash was not tested |
| **C15.2** | Cut the record file at every byte and open it | Trust in saved talks | This is itself the cheap test. | – | 2 hours, together with 15.1 | Do; open |

#### Order 7. Talking over our own voice (3)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C10.13** | Hold back only the piece that may be our echo | Delay while our voice plays | First read the counter `stity_echo_early_held_total` after one real loudspeaker session. | If it is near zero, your echo cancelling already avoids the case. | 1 day | Do, after reading one counter; fault confirmed (server/app/services/conversation/workers.py:619): the whole line is held |
| **C3.7** | The voice pauses, and goes on if nobody really spoke | Reliability | First log every `barge_in` and whether words came in the next 2 s. | If over 90% had words, there is little to win back. | 2 days with iOS, Android and web | Do, and log first; fault confirmed: a barge-in stops the voice for good, there is no pause and resume (mobile/src/features/conversation/model/conversation-controller.ts, speech.stop) |
| **C3.3** | Remember how long each phone takes to play our voice | Accuracy | Log the value in one loudspeaker session. | If it spreads by more than 200 ms, do not build on it. | 1 day | Do the delay and the log line, test the limit; open; fault confirmed: the delay found by place() is not remembered (core/components/echo/reference.py:87) |

#### Order 8. Delay inside one decode (3)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C7.9** | Let the speaker model run beside the recognizer, not inside it | Delay | Log the time spent in `embed_audio` on one replay. | Under 5 ms means stop. | half a day | Do; fault confirmed (core/components/transcription/cohere/worker.py:375): the voice print is made inside the recognizer step |
| **C8.42** | The sound picture on one thread, with a third of the work | Delay | Compare both versions on 50 clips, with `dither = 0` in the library’s version, or the comparison will look like a failure. Time the one call on the laptop for 10 s of sound, idle and while the voice speaks. | Under 2 ms in both cases: drop it. | 2 hours | Do; open: no thread limit found in core or server |
| **C7.8** | The voice print model in 8 bits | Delay, CPU | Rerun `m18_speaker_eval.py` with the new file, compute stored profiles again, and never mix old and new prints. Your laptop’s processor has other whole-number instructions than the cloud computer, so time it there first. | Under 25% faster means drop it. | 2 hours | Do; open: the model is loaded in full precision; it was replaced by the Chinese-English one (ledger 255) |

#### Order 9. Who is speaking (5)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C7.5** | Measure loudness against the speaker, not against a fixed limit, before the voice print | Accuracy | Make the same table with your own recordings at 0.5, 1.5 and 3 m from the phone. | – | 3 hours; needs phone | Do, together with 7.3; partly done: the loudness limit adapts to quiet voices (core/components/transcription/cohere/speaker.py:51, ledger 199); loud voices keep the fixed limit |
| **C7.3** | A voice print for “nobody” | Accuracy | Put 2 minutes of room noise between two people in a replay and count labels. Then print 30 laughs and coughs and see what they match. | – | 1 day | Do, before 7.4; open: no entry for "nobody" in core/components/transcription/cohere/speaker.py |
| **C7.13** | A ten-second exam for the speaker tracker, with answers made by people | Evaluation | As a check, undo the fix of 7.16 and see whether the exam notices. | – | half a day | Do; open: no speaker exam in bench/tools |
| **C7.1** | Tell people apart inside the window first, then name them | Accuracy | Add this as one more arm to `agent/m18_speaker_eval.py compare`. | Fewer than 8 more right lines of the 165 stored ones means stop. | 3 days with replay | Test first, on Korean recordings from your app; open; change 5 was rejected (ledger 223), this exact form is not in the ledger |
| **C7.2** | A new voice print only after one second of something new | Delay, CPU | Run the exam of 7.13 and your own lines, and count prints and right lines. | – | 1 day on top of 7.1 | Test first, together with 7.1; open |

#### Order 10. Live server and bench closer together (4)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C16.2** | Run the bench on a simulated clock that knows how long everything took | Speed and truth of experiments | Run today’s v2 profile on dev once in each mode and count records with reason `lcp` or `early`. | If the counts agree within 10%, fast mode is still fine. | 1.5 days | open; faster pace released 233 early pieces against 414 before (262), the drop does not show at real speed (263) |
| **C16.3** | Give both sides of a comparison the same provider luck | Trust in delay numbers | Replay one pipeline against itself with two seeds. | If the delay differs by more than 30 ms, other noise is larger. | 1 day on top of the planned translation cache | partly done: translations are replayed from a store without their delays (ledger 201) |
| **C14.13** | Let the server report its own main number, and link the worst case | Honest delay numbers | Compare with the bench number on one recording. | If the two differ by more than 0.3 s, fix the definition first. | half a day | Do; open (server/app/services/metrics.py:3 has fixed steps) |
| **C16.15** | Write down the machine with every number, and refuse unequal pairs | Trust in numbers over weeks | No test is needed. | – | half a day | Do; check: machines are registered in bench/machines, but no refusal of unequal pairs was found in agent/compare.py |

#### Order 11. Left from 1 January (8)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **TA-7** | Habits from their code: fast and plain version must agree, model files checked, one-hour silence test | Silent faults | Fast against plain GPU path on 50 saved turns | Same text, or a real fault found | half a day for the first; needs GPU | open |
| **TA-3** | Find bad reference texts where two recognizers agree against the reference | Small gains can't be seen | Listen to the 50 turns found | In at least 30 the reference or the cut is wrong | 2 hours; needs a Korean speaker | counted (ledger 247): up to 45% of V3 word errors come from the reference; listening left to a Korean speaker |
| **F12-k** | Main test: 300 clean clips cut at 25, 50, 75, 90 and 100% with three endings | – | – | 60% of half-heard words found at 5% false marks per language; under 40% keep only the labels for our own cuts | 1 day, 5 min of GPU; needs GPU | open |
| **F13-c, FI-T6** | Look-back check: read the new scores of confirmed words | Words confirmed too early; New information, almost free | Lab test | At 2% of words flagged, 35% of the flags really wrong | 2–3 days for the lab tests (step 13); needs GPU | open |
| **F17-E** | Facts inside the sentence, no earlier turns, leak check | Local translator, wrong person | 50 lines with a dropped subject or a term, four versions | Wrong persons and terms fall by a third, no new repeats | 3 days; needs GPU | open; the subject cue was right on 24 of 35 lines and rejected (ledger 208), phrase sets rejected (209) |
| **F17-G** | Take the seq 53 bundle apart | Unknown causes | One part at a time with cached translations | Any part not worse in either direction moves on alone | 1 day, under 400 cloud calls; needs money | open |
| **F4-c** | Run the noise check all the time, not only while our voice plays | – | FT-6 | Same as F4-b | 1–2 days for the first version | open; 0.9% of 320 short sounds gave a line, all marked (275), so the need is small |
| **F4-g** | Keep unsure short lines out of translator memory and the speaker and voice samples | Errors spread | – | – | 1–2 days for the first version | translator memory done; rules against phantom speakers cost more right lines than they save (ledger 265) |

#### Low: more models beside the main ones (7)
Each needs the user's yes: more memory and more parts.

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **TA-5** | Short unsure lines count only if TinyASR hears words too | – | The count of F4; then Cohere's own confidence, which is free | Halves what is left, loses at most 2% of short lines, also in noise | 2–3 days | low; its reason is weak now: 0.9% of short sounds give a line (275). Alone it lost 7 of 43 short lines in café noise |
| **TA-6** | Recognizer on the CPU when the graphics card fails | Outages | Count recognizer outages over 30 s in the server logs | More than one in 20 hours, otherwise stop | 4–6 days | open, low |
| **C8.8** | TinyASR Korean as one more candidate for the second listener | Accuracy | The test is the one of change 10: 45 failed noisy turns, 100 good ones and 102 sound-alike mistakes. | – | 1 day to add it to the comparison, 3 more to build it in; needs user | Test first; open; second listeners were rejected in change 10 (ledger 213, 214); this model is not among them. A further model: ask the user |
| **C8.9** | A spare listener on the laptop while the GPU worker restarts | Reliability | Count `[ASR-RECOVER]` in the journal. | Fewer than one in ten hours means it is not worth building. | 1.5 days, after 8.8 exists; needs user | Later; open; a further model and a second way of running: ask the user |
| **C2.4** | Rough captions on the phone while the laptop is out of reach | Reliability | Open the web demo in the TinyASR repository on your two test phones and dictate Korean for five minutes. | If it falls behind or the phone gets hot, stop. | 3 days for the web, 6 to 8 with native modules for both phones; needs phone, user | Later; open; partly overtaken by the kept sound of ledger 245; adds a recognizer on the phone, so ask the user first |
| **C12.23** | A concrete small model that names the untranslated word | Accuracy | Take 100 saved lines and delete one content word from half of the translations by hand. | If it does not find 70% at 5% false alarms, stop. | 3 days, mostly building Marian and getting the model; needs people, user | Test first; open; a further model: ask the user |
| **C12.25** | Firefox’s own translator as the last safety net | Reliability | Read 50 chat lines by hand. | – | 2 to 3 days, shared with it; needs people, user | Later, only if 12.23 brings the model in anyway; open; a last safety net on the CPU exists already: Hy-MT2 (ledger 228). A further model: ask the user |

### 7.2 The rest, by module

Not ranked among each other. Inside a module: "do" before "test first" before "later".

#### Microphone, noise and phone sound (21)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C1.7** | Cut the same sound differently: the answer must stay the same | Reliability | Search your code for rules that count pieces. | If the newer version has none, only the test is left. | 1 day | Do; fault confirmed: limits count pieces, not time (core/components/telemetry/acoustic.py:38, mobile/src/services/audio/speech-energy.ts:12) |
| **C4.11** | Set the test noise by the loudness of speech, not of the whole file | Tests | Print the difference for your dev set first. | If every clip lies within 1 dB, leave it. | 1 hour | Do before the next noise test; fault confirmed (bench/augment/effects/base.py:58): loudness of the whole clip |
| **MIC-3** | Log microphone source, sample rate, loudness, clipping and echo flags per session | No live cost; makes the microphone check and every later result trustworthy | – | – | – | do |
| **C4.2** | One gain number for the parts with fixed loudness limits, none for the recognizer | Accuracy | Replay your quiet recordings with the leveler, without it, and with one gain per window. | – | (a) 1 hour and a replay, (b) 1 day | Do (a), test (b) first; partly moot: the levelling of quiet sound is off (ledger 211); the one-gain part is open |
| **C4.5** | Stop when the sound has no shape, measured before the stretch | Fewer invented lines | Run the limit over all saved dev audio. | If it blocks one window that holds a reference word, lower it or stop. | 2 hours | Do: log for a day, then switch it on; open: no check for sound without a shape |
| **C4.6** | Switch off the hidden random noise in the recognizer’s input | Reliability, repeatable tests | Decode 100 quiet clips with two different seeds. | If the text never differs, this only makes tests repeatable. | 10 minutes plus one replay | Do, together with idea 8.42; open: no setting found that switches the added noise off |
| **C4.9** | A “device” step in the test set | Tests | If the noise gate and the 3-sample average each cost under 0.002 in word error, ideas 4.3 and 1.2 move down the list. | in the test | half a day | Do; open: bench/augment/effects holds only noise, room and volume |
| **C4.3** | Fill muted stretches with the room’s own sound, never with zeros | Accuracy after a mute | Put 3 s of zeros, or of room sound, behind 100 clean lines in the window. | If the text does not differ, drop it. | half a day | Test first; open |
| **C4.4** | Remember the room’s sound average, so short windows are not stretched at random | Accuracy and delay in the first 2 s | Decode only the first 1, 1.5 and 2 s of 200 lines with `n0` at 0, 200 and 400, and compare with the text of the whole line. | If the word errors do not fall, drop it. | 1 day plus a replay | Test first; open: the whole window is stretched as one (core/components/transcription/cohere/worker.py:357) |
| **C4.7** | A music flag that costs almost nothing, straight from Opus | Accuracy in loud places | Only one piece of music was tested and no singing alone, so try K-pop. Then run it over the noisy and the clean dev set, and compare flagged windows with the error rate. | – | 1 day | Test first; open; singing is already noticed by another way (CED-tiny, ledger 259) |
| **C4.8** | One steady gain for each person inside a window | Accuracy for the far person | Take two clean clips 18 dB apart, join them with a pause, add one noise floor, and decode with and without the gain. | If the errors in the far clip do not fall by a fifth, stop. | 2 days | Test first; open |
| **C1.8** | Let ping and pong say how far each side has got | Reliability | log both counters for an hour on mobile data. | If the difference never passes 0.5 s, only the use after a reconnect is left. | 1 day, together with 1.1 | partly done: "ready" carries how much sound arrived (ledger 246); ping and pong still carry nothing |
| **FE-05, TURN-30** | TV and music gate | Front end; No counted failure, and 0 invented lines in 300 s of noise; No counted failure; 0 invented lines in 300 s of noise. Log only | – | – | – | later |
| **FE-06** | Near/far gate | Front end; Useful as the move-closer hint (change 7), risky as a gate: it can mute a quiet guest | – | – | – | later |
| **MIC-11** | Even out loudness only for voice detection | Proposed but never measured; gain for the recognizer already failed (seq 45) | – | – | – | later |
| **MIC-16** | Denoise only very quiet or failed speech, as a second look | Mumbled error fell 1.258 to .813. Try it only inside change #9 | – | – | – | later |
| **MIC-21** | Generative cleaning of stored data, offline | Safe offline only; no number behind it | – | – | – | later |
| **MIC-30** | One-owner earphone mode with personal voice filtering | The only case where it fits: 36.4 to 25.0 against another talker | – | – | – | later |
| **MIC-31** | Use strongly cleaned audio for voice detection only | Detection liked stronger cleaning than recognition (.6 against .2); useless against other voices | – | – | – | later |
| **MIC-32** | Mix half cleaned audio into speaker recognition | Published error 6.47 to 4.22 with trained mixing; side path only | – | – | – | later |
| **C1.9** | Send the backlog compressed after a drop | Delay after a drop | Encode the dev set at 32 kbit/s and compare word errors. | If they rise, drop it. | 3 days for three platforms | Later; open: the backlog of ledger 245 is sent uncompressed |

#### Echo of our own voice (14)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **ECHO-22** | Detect earphones and suggest them | About 1 line in 40 or fewer is lost with earphones | – | – | – | do |
| **C3.8** | Undo what was learned from a line that is thrown away later | Accuracy of speaker labels | Replay the echo set with and without undo, and count the speaker entries at the end. | – | 1 day | Do, after checking your newer build; open: no undo found in core/components/transcription/cohere/speaker.py |
| **C3.9** | Grade echo cleaning in three situations, with two scores and the words | Tests | Run it on the 40 lines of change 8 in document 1. | If the words alone give the same order every time, leave the marks out. | half a day | Do, before you choose any canceller; open |
| **C3.10** | Real echo recordings from thousands of devices for your echo check | Tests, reliability | Only names and sizes were seen here, not the sound itself, so open a few files first and read the terms. Start with 20 devices. | – | 1 day | Do; open |
| **ECHO-6** | Put the browser's own canceller (WebRTC) inside the app | No number found; add it to the same 40-line test | – | – | – | test first |
| **ECHO-10** | Pause the voice at a word end if the person keeps talking | Echo and interruption recovery is being built now (uncommitted, no result). Over-eager stops on "네" are the risk | – | – | – | test first |
| **ECHO-21** | Play the server voice through the web page | The browser's own voice cost 9 to 87% of words; page audio is a known signal | – | – | – | test first |
| **ECHO-3** | Log what was really played, when and how loud | Both the canceller and the text guard need it, before cloning | – | – | – | open, change 8 |
| **ECHO-8** | Other small cancellers: EchoFree, recursive hybrid, mobile 432K model | Good published numbers, but no usable code seen | – | – | – | later |
| **ECHO-17** | Stop listening while the voice plays | Only for devices where cancelling fails; loses everything said during playback | – | – | – | later |
| **ECHO-20** | Register the stock voice as a "machine" speaker | Works with stock voices only; the canceller covers more | – | – | – | later |
| **ECHO-24** | Mute the voice for 5 s when a loop appears | Last safety net; loops already fell 89 to 15 | – | – | – | later |
| **C3.5** | Look up our voice in the microphone three times faster | Load on the CPU | Look at the slowest 5% of `METRICS echo_check` on the laptop: under 20 ms means skip. | in the test | half a day | Later, unless your metric is high; open: the spectrum is calculated again for every check (core/components/echo/reference.py:90) |
| **C3.6** | Watch the leftover echo by loudness curves when the phone has already bent the sound | Tests | Run it on your stored echo set and compare it with the loudness of our voice. | If the two do not rise together, drop it. | 1 day | Later, or with the phone measurements of change 8 in document 1; open |

#### Speech detection and turns (16)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **TURN-15** | Keep leftover samples so the detector hears unbroken audio | The September server lost about 4% of audio here; check the new code | – | – | – | test first |
| **TURN-16** | Stop with an error if the voice detector is missing | The old server ran on silently. Check that the startup check covers it | – | – | – | test first |
| **TURN-17** | Keep 300 ms of audio before each speech start | Cheap check that first syllables survive; no number | – | – | – | test first |
| **C5.1** | Two cheap ears, one vote | Accuracy | Replay your cafe scenes and count real lines dropped as “unvoiced” and invented lines kept. First try the cheap rival: only lower Silero’s limit. | – | 1 day | Test first; open |
| **C5.2** | Silence after a cut word makes the recognizer finish the sentence for the speaker | Accuracy | Cut a few of your own clips the same way and send them to your Cohere worker with 0 s, with 0.8 s of zeros, and with 0.8 s of room noise. | If the share of full stops rises by less than 10 points, drop this idea, and 5.3 is safe. | half a day | Test first, before 5.3; open: no check for exact zeros at the sentence end (core/components/transcription/cohere/worker.py:941, :967) |
| **C5.3** | Pretend the silence has already happened | Delay | Compare the logged result at 300 ms with the text confirmed later. | If more than 2% more last words are wrong, drop it. | 2 days plus replay | Test first, and only after 5.2; open; earlier pause experiments were rejected (ledger 84 to 86), see C25 |
| **C5.4** | The longer someone talks, the shorter the pause that ends the line | Delay, accuracy | Count how many lines in your recorded talks reach 8 s, and how many cafe stretches pass 12 s without a pause. | Under 5% for the first and none for the second means drop it. | half a day plus replay | Test first; open; the pause is fixed at 800 ms; 600 and 500 ms for every line were rejected (ledger 134) |
| **C5.7** | Choose the pause per language at the same rate of false cuts | Delay | Draw the two histograms. | If they are less than 100 ms apart at the 95% point, drop it. | 2 hours to count, half a day to build | Test first, by counting; open; a shorter pause for every line was rejected (ledger 134) |
| **TURN-13** | Second detector (pyannote) confirms "voice but no words" | Costs 1 ms per step; at most 1.0 point on noisy chaos | – | – | – | check: change 9 closed |
| **TURN-14** | Let the recognizer's timing heads overrule a "silence" verdict | Only if over 10% of lost words fall outside detected speech | – | – | – | check: change 9 closed |
| **TURN-11** | Replace Silero with FireRedVAD | False alarms 9.4 to 2.7%, but only in its authors' clean test | – | – | – | later |
| **TURN-25** | LiveKit's small open turn model | Runs on the CPU, but the licence is unread and no Korean number was visible | – | – | – | later |
| **TURN-29** | Small turn detector trained on the recognizer's own features | Small trained head; needs 1 to 5 h of labelled real conversation | – | – | – | later |
| **TURN-31** | Reset when "speaking" lasts 12–15 s without new words | Stuck events caused the worst delays elsewhere; the soak test shows none here | – | – | – | later |
| **C5.9** | Shed silence first when too much audio waits | Reliability | First look at how often `stity_audio_dropped_ms_total` is above zero in real sessions. | If it never is, there is nothing to fix yet. | 1 to 1.5 days, mostly for the time mapping | Later; open: the oldest sound is dropped after 30 s, speech or not (server/app/models/audio.py:12) |
| **C5.10** | One timeline for “who, when, overlapped, which language”, with a settled and an open part | Reliability | A structure has no cheap test, so build it only if at least two of 5.1, 7.1 and 9.2 pass theirs. | in the test | 3 days | Later, as the frame for 5.1, 6.2, 7.1 and 9.2; open |

#### Speakers and overlap (40)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **OVL-31** | Mark which noisy chaos losses are overlaps | Not logged today; needed before spending on #13 or #14 | – | – | – | do |
| **C6.5** | Word errors by how many people talk, and two kinds of “no overlap” | Evaluation | Start with (a) on the meeting ES2011, which has times for each word. | – | 1 day | Do part (a), part (b) with the builder of idea 16.10; open |
| **C7.7** | Notice when one label holds two people | Reliability | Join two speakers of your dev scenes on purpose and see whether it is noticed. | – | half a day | Do, first as a guard for cloning; open; voice cloning itself is no longer in core/components/tts |
| **C7.12** | Three word-error numbers whose differences name the cause | Evaluation | Run it on one scene whose faults you know, and see whether the differences match your own count. | – | 1 day | Do; open |
| **C7.15** | A typed name protects the person | Reliability | Count in saved sessions how often someone gave two labels the same name. | – | 1 to 2 days | Do, together with merging; open; speaker names stay out of the recognizer's word list (ledger 268) |
| **SPK-9** | Nemotron 3 Diarization, offline as a judge | Best open one: 12.8% far-field error against 21.7%. No Korean result | – | – | – | test first |
| **OVL-5** | Offline test of three separators on the same overlaps | Stop if the best recovers under 30% of about 103 extra lost words | – | – | – | test first |
| **OVL-6** | Offline test of the public two-speaker Cohere fine-tune | No accuracy published; one evening shows what training could recover | – | – | – | test first |
| **OVL-14** | TIGER large instead of small | Twice the CPU time; one arm of the offline test | – | – | – | test first |
| **OVL-15** | SepReformer or MossFormer2 | 48.9 to 15.6 on synthetic full overlap; no real result. One offline arm | – | – | – | test first |
| **C6.1** | Two people heard in the same window can never get the same name | Accuracy | Replay your stored lines with and without the rule. | If it doesn’t help on your own scenes, leave it out. | 2 hours | Test first, together with 7.1; open; the speaker work of change 5 was rejected (ledger 223) and overlap detection is off (ledger 222) |
| **C7.4** | Take the room out of the voice print | Accuracy | Rerun `m18_speaker_eval.py` with three arms: today, only the lower limit, and both. | If the third doesn’t beat the second in the cafe scenes, take only the lower limit. | half a day | Test first, after 7.3; open |
| **C7.6** | Speaker memory of the best pieces instead of an endless sum | Accuracy | Replay saved prints with both rules, and count labels and wrong matches. | – | 1 day | Test first; open: the sum is endless (core/components/transcription/cohere/speaker.py:173) |
| **C7.10** | Show ONNX Runtime the convolutions in a shape it has fast code for | CPU, delay | First run it on `campplus_voxceleb_16k.onnx` on the laptop and time 50 runs of each version in shuffled order. | – | half a day | Test first; open: no such change in core |
| **C7.14** | Let three labelers vote, and check by hand only where they disagree | Evaluation | Then run it on a scene with known marks. | If more than 3% of the agreed time is wrong, drop it. | 1.5 days | Test first; open |
| **F1-e** | Every 10 s merge confirmed speakers at 0.50 or more | Too many speakers | Exact replay | F1 "Done when" | Part of step 9 | partly tested: merging above .6 changed nothing on balance, 18 won and 18 broken (ledger 223) |
| **F1-g** | Label words by when they were spoken, not when they were confirmed | Late labels at turn changes | Exact replay | F1 "Done when" | – | partly tested: a label from 1.5 s after the word was first heard, with other changes, won 44 and broke 29 (ledger 223) |
| **F1-b** | Cut the sample at a pause of 0.3 s or more, keep the newest part, ask for 1.5 s | Too many speakers | Exact replay of logged decisions (/mnt/T7/skkai/scratch/idea5/exact.py) | F1 "Done when" | Part of step 9: 2–3 days | open; not among the variants of ledger 223 |
| **F1-f** | After a merge older lines take the older person's number; merges reversible for ten minutes | Too many speakers | – | – | – | open |
| **F1-j** | Report labels per real person and label jumps per minute, not purity alone | Hidden speaker errors | – | – | – | open |
| **F1-k** | Offer a tap to add a quiet person who stays "Speaker ?" | Quiet third person | – | – | – | open |
| **SP-04** | Hold commits during overlap | Speakers; Separation is merged; give it strict gates | – | – | – | check: change 14 rejected (230), overlap detection off (222) |
| **SP-05** | Language learned per speaker | Speakers; Use as weak evidence; keep a history without the language prior | – | – | – | check: change 3 closed |
| **OVL-12** | Blank a separated stream that copies the original | Only as a veto on the second speaker's stream | – | – | – | check: change 14 rejected (230) |
| **OVL-13** | Check separated words against the original audio | Unpublished idea; about 60 ms | – | – | – | check: change 14 rejected (230) |
| **SPK-1** | Feed speaker labels only stretches with one clear voice | Uses pyannote, already built; about 1% more CPU | – | – | – | not tested |
| **SPK-2** | Keep a separate voice profile per language | The same person sounds about .165 less alike across languages | – | – | – | not tested |
| **SPK-3** | Never decide the speaker from under 1 s of voice | Small models are wrong 11–16% of the time at 0.5 s | – | – | – | not tested |
| **SP-01** | Streaming diarization | Speakers; The best open model is too slow live here. Use it offline as a judge | – | – | – | later |
| **SP-02** | Enrol participants, drop other voices | Speakers; Offer a 3–5 s hello. Never drop strangers: a guest may be one | – | – | – | later |
| **SP-06, TURN-32** | Do not speak backchannels | Speakers; "네" can be a real answer. Captions yes, voice only when the queue is late; "네" can be a real answer; dropping one is worse than speaking it | – | – | needs people | later |
| **SPK-15** | Replace CAM++ with ERes2NetV2 | 4.9% at 1 s, but 2.5 times larger | – | – | – | later |
| **SPK-16** | Remove the language effect from voice prints | 2.97 to 2.18% error with no retraining, in one study | – | – | – | later |
| **SPK-17** | Word-level speaker repair by a language model | Seen by title only | – | – | – | later |
| **SPK-18** | Newer labellers not read (FASTDIAR, LS-EEND, TS-VAD) | No evidence read; the last one needs voice profiles first | – | – | – | later |
| **OVL-20** | Extract one person's voice inside long overlaps only | Low expected return; keep only if more confident | – | – | – | later |
| **OVL-24** | DiCoW repairs flagged overlaps offline | For notes or labels; 19.0% on one-microphone meetings | – | – | – | later |
| **OVL-28** | Other speaker-aware recognizers not read (DM-ASR, MOSS, TagSpeech) | Titles only; read them if this path opens | – | – | – | later |
| **OVL-30** | Tell users "two people are talking" in long overlaps | Simple, honest fallback; no number | – | – | – | later |
| **C7.11** | Speaker numbers that don’t jump when groups are recomputed | Reliability | Regroup every 30 s over a recorded talk and count label changes with and without the matching. | – | 1 day | Later, only with background regrouping; open |

#### Languages (26)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C9.2** | The language of a word is what several looks at that moment said | Accuracy | Replay the guest set with saved scores, count the word labels that change and how many of them are right. | – | half a day | Do; open; change 3 was not built, too few errors left (ledger 205) |
| **C9.6** | Count the English words inside Korean sentences separately | Evaluation | First count the Latin words in your Korean references. | Always print the count, and decide nothing under about 100. | half a day | Do; open |
| **C9.1** | Count close languages together before choosing | Accuracy | Apply the rule on paper to the saved scores of each dev line. | Fewer than 4 of the 26 repaired, or more than 1 new error, means drop it. | 2 hours plus the check | Test first; open |
| **C9.4** | Seniority for languages: who spoke Korean for 30 s is not moved by one phrase | Accuracy | Replay the lines with a known wrong language, and count how many the rule would have questioned and how many right ones it would have disturbed. | – | 1 day with replay | Test first; open |
| **C9.7** | First ask which languages are in the line, then label its words | Accuracy | Count single-word islands in your guest replay, before and after 9.2, because 9.2 may remove most of them already. | – | 2 hours | Test first, by counting; open; change 3 was not built (ledger 205) |
| **F5-c** | Prefer the list on a short or unsure line and mark it doubtful; show a clear outsider | Wrong language | New recordings | Wrong labels at most 7%, 2% for lines of 2 s or more | 2–3 days with F10 (step 7) | open; related: "prefer home" gave no gain (ledger 70), stricter guests silenced lines (71) |
| **F5-d** | Start every line free: no language and no forced words from the line before | Stuck guess | Decode each wrong line again alone | Four or more come out right | needs GPU | open |
| **F5-f** | Split the text where the speaker and the letters change, even for one word | Two languages in one line | – | Same as F5-c | – | open; since ledger 224 mixed lines only wait for their end |
| **F5-g** | Second look for close calls: decode once with the other language, switch on two of three signs | Wrong language | New recordings | Same as F5-c | needs GPU | open |
| **F5-h, LANG-32** | Tap the line header to decode again in the other language | Wrong language; One day or two; also gives free labelled examples | – | – | One day or two | open |
| **F10-d** | For a person's first three lines in a new language switch off the push toward the old one | Wrong language | – | – | – | open |
| **F10-f** | Cost of each language: save the 14 scores of each dev line once and compare lists | Accuracy | The comparison | Over 1 point needs the stricter suggestion rule | 0.5 day; needs GPU | open |
| **F10-h, FI-L6** | Suggest removing a language after 15 unused minutes | Translator load; Saves calls only | – | – | – | open, small |
| **F10-i** | Show the language name on each line, with a tap to correct it | Similar languages | – | – | – | language name done (ledger 241); tap to correct not built |
| **F5-i** | Don't speak a line whose translation is the same word (오케이, 카드, names, numbers) | Needless voice | – | – | – | open |
| **F10-k** | New translator gets the last 2 lines as context; close a translator 60 s after its last reader; tell every phone about the change | – | F10-e | Same as F10-e | part of step 7 | open |
| **LANG-2** | Decode only doubtful short pieces again in the other language | About 60 ms on 10% of lines | – | – | – | check: change 3 closed |
| **LANG-3** | Ask stronger proof for a language nobody has spoken | Aims at "아 뜨거" turning into Japanese when nobody spoke Japanese | – | – | – | check: change 3 closed |
| **LANG-4** | Use each speaker's usual language as a soft hint | 92.5 to 97.0% in a keyboard-based study; keep a history without the language prior | – | – | – | check: change 3 closed |
| **LANG-36** | Send both speakers' halves in one marked request | Fixes "근데 나는?" joined to the next line without extra calls | – | – | – | check: change 3 closed |
| **LANG-27** | Let the timing heads vote on script | As a warning flag only, once change #9 exists | – | – | – | later |
| **LANG-28** | Detect English written in Korean letters | Seen mainly with the old Korean-tuned model | – | – | – | later |
| **LANG-29** | Text-based language check for English, Spanish, French | These share letters, so script cannot decide | – | – | – | later |
| **LANG-30** | Ask for the session's languages at the start | Removes impossible directions; keep it a hint, since forcing failed (seq 44) | – | – | – | later |
| **LANG-34** | Arabic: start with Cohere's Arabic model | No Arabic test set today; return to it if the goal returns | – | – | – | later |
| **LANG-35** | Arabic: translate through English | COMET .816 to .831 but +.55 s, in September | – | – | – | later |

#### Recognizer: words, loops, reliability (56)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C8.3** | Look for a loop during the decode, and force a restart when one is found | Reliability, delay | A real "네, 네, 네, 네" must survive, so first count the longest real repeat in your data. Then count `[DEGENERATE]` in all long and noisy worker logs. | None in 10 hours: build only part 3. | 1 day with tests | Do; fault confirmed (core/components/transcription/cohere/worker.py:413): the loop is noticed only after the decode and returns nothing |
| **AS-01** | Audit lost and duplicated words | Recognition errors; Old model and clean speech. Sort today's 20.2% noisy loss by cause | – | – | – | do again |
| **REC-13** | Check that your fast engine keeps the two timing heads | Half a day; change #9 depends on it | – | – | Half a day | do |
| **REC-14** | Check that verbatim mode is used | Clean mode drops fillers and may shorten "2차 2차 2차" | – | – | – | do |
| **REC-15** | Sort lost words by cause: not detected, skipped, overlapped, quiet | 28% of noisy loss is unexplained; one day decides changes #9 and #10 | – | – | one day decides changes #9 and #10 | do |
| **REC-61** | Never lose a line silently: show "\[not caught\]" and count it | Speech seconds with no text is the alarm the plan puts first | – | – | – | do |
| **C8.6** | Record the worker’s raw messages, so that a fault can be replayed exactly | Reliability | Then replay one file twice: if the results differ, the recording misses some state. | in the test | 1 day, after 8.4 | Do; open |
| **C8.7** | Save the finished 8-bit model so that a restart takes seconds | Reliability | First time the phases of one worker start. | If conversion and compilation together take under 5 s, skip the idea. | 1 to 2 days, together with 8.4 | Do; open: the 8-bit weights are made again at every start (core/components/transcription/cohere/fast_engine.py, build_fast_engine) |
| **C8.11** | Listen again to a hole with its edges, and decide by time who owns a word | Accuracy | Take 100 finished lines, pretend that one known word is a hole, and count how often each version returns it. | – | 1 to 1.5 days | Do; open: joining is by words, not by time (core/components/transcription/cohere/worker.py:104, :819) |
| **C8.18** | Tell the user after 20 s of voice without text, and compare the text of a start clip | Reliability | Replay the noise set and count false alarms. | More than one an hour means a higher limit. | half a day | Do; open: no alarm for voice without text found; a hanging recognizer is noticed |
| **C8.20** | Time each GPU phase in every decode without stopping the GPU | Measuring, helps delay | No test is needed. | – | half a day | Do; open: no GPU phase timer in core |
| **C8.34** | Claim the worst-case memory at start, and decide who fails first | Reliability | Log `mem_get_info()` at every new longest window in a 30-minute run. | If free memory never falls after warm-up, skip this. | half a day | Do; open: start-up warms two fixed lengths only |
| **C8.38** | Compare engines at the first different word piece, and allow a near tie | Reliability, testing | Measure the usual margin first and set the limit from it. Then break one kernel on purpose by skipping one row. | If the test misses it, drop it. | 1 day, 1.5 more for the switches | Do; open |
| **C8.39** | Count the work, not the seconds | Testing | Compare counts and seconds over your saved runs. | If they do not rise together, count something else. | half a day | Do; open: no such counters found |
| **C8.40** | A noise set and “words per minute of nothing”, with the detector forced open | Accuracy, testing | it costs GPU minutes. | If all settings give 0, keep it as a nightly check. | half a day; needs GPU | Do; open; an older noise test gave 0 invented lines in 300 s (ledger 145) |
| **C8.41** | Time kernels by the most common value, and stop when it is steady | Testing | compare a variant with itself ten times. | If your present scripts already call it equal each time, you don’t need this. | 2 hours | Do; open |
| **C8.47** | A report card for every rounded matrix | Accuracy, testing | Use the card to find outliers, then decide with word error and COMET. | If all matrices of both models lie within 3 dB, nothing needs care and you can forget it. | half a day | Do; open |
| **AS-06** | Keep the agreed prefix when a decode has no end token | Recognition errors; Cheap safety rule. Count how often it happens in saved decodes first | – | – | – | test first |
| **REC-16** | Test whether older or smaller Cohere models write the skipped turns | Shows if version 2.0 learned to stay silent when unsure; 18 turns | – | – | – | test first |
| **REC-75** | Send audio straight to the recognizer without the voice detector | The detector cost .25 points on one English set (4.98 to 5.23); check invented text | – | – | – | test first |
| **C8.10** | Cut the audio window at the quietest moment near the word end | Accuracy | In a replay, log the loudness at every cut and the words of the next 2 s. | If words after loud cuts are no worse than words after quiet ones, drop it. Count the three fixed cuts as well: under 1 per hour of audio means skip them, and under 5 per hour on the chaos set means low priority. | half a day | Test first; open: the cut is at a fixed time (core/components/transcription/cohere/worker.py:1018) |
| **C8.12** | Softer length scoring for short new tails | Accuracy | Replay the saved sets with both formulas. | If the winning text changes in under 0.5% of the decodes, forget it. | half a day, plus one replay | Test first; open: the score is divided by the plain length (core/components/transcription/cohere/fast_engine.py:730) |
| **C8.13** | Doubt per word: an exact formula, and the weakest piece counts | Accuracy | Log mean, minimum, margin and this value on the dev set, and compare how well each finds wrong words (area under the curve). | Less than .02 better than the margin: drop it. | 1 day with the comparison | Test first (log only); open |
| **C8.14** | Judge a word by how long it lasted | Accuracy | Run it on the 18 invented and 154 real lines of seq 74. | If it finds fewer than half of the invented ones at 2% false marks, drop it. | half a day | Test first (log only); open |
| **C8.15** | Force the second candidate to be a really different sentence | Accuracy | On saved decodes, compare the rate of wrong early releases where candidate 2 was a twin with the rate where it was different. | The same rate means no value. | 1 to 2 days | Test first; open |
| **C8.16** | Check the sentence end from the weakest word, not from the start | Delay | Compare the release decisions of both methods on saved audio. | If more than 1% differ, keep the full decode. | 1 to 2 days | Test first; open |
| **C8.19** | Do not decode the same sound twice at the end | Delay | Count closing calls with the same four values in a replay; under 20% means drop it. | in the test | half a day | Test first, by counting; open |
| **F4-f** | Reject text too long for the sound (about 2 + 9 syllables per second in Korean) | – | FT-6 | Same as F4-b | 1–2 days for the first version | open |
| **F4-h** | Live words in grey from about 0.8 s; count how often grey text disappears | Flicker | Count | – | 1–2 days for the first version | open |
| **F4-i** | Second version: CTC output, shifted second decode, small laugh and cough detector, one at a time | – | One test at a time | Only if the first version misses its target | needs GPU | open; the CTC head of block 8 is unreadable (ledger 204) and a poor doubt sign (ledger 214) |
| **F4-j** | Replace the notice: mark only a number, name or "not" with weak support | Notice on the wrong lines | Compare confidence with lines of the same length | On fewer than 3% of lines | – | open |
| **F4-l** | Decode once without sound to find invented text, as a check and not for writing | – | – | – | needs GPU | open |
| **AS-09** | Pass word confidence downstream | Recognition errors; Add how well the audio supports each word, not more decoder confidence | – | – | – | check: change 9 closed |
| **AS-14** | Normalize numbers and dates before translation | Recognition errors; Check the numbers; leave the transcript alone | – | – | – | check: change 1 closed |
| **HG-02** | Drop words outside detected speech | The timing heads are a finer test than voice detection | – | – | – | check: change 9 closed |
| **HG-04** | Detect repetition and wrong language | The rest is word-level labels | – | – | – | check: change 3 closed |
| **HG-05** | Likelihood-constrained reranking | Only useful with a second model's candidates | – | – | – | check: change 10 closed |
| **REC-9** | Score each word by how well the audio supports it | Could rescue 4–6 of 10 real lines muted per 154 (estimate) | – | – | – | check: change 9 closed |
| **REC-20** | Witness choice: Nemotron 3.5 streaming | 8.9% Korean error in the same test; tried once in September, outcome unknown | – | – | – | check: change 10 closed |
| **REC-21** | Witness choice: Korean streaming Zipformer | 7.5–8.3% on spontaneous Korean, one CPU thread; Korean only | – | – | – | check: change 10 closed |
| **REC-22** | Witness choice: Cohere Nano | Control only; it should repeat the big model's mistakes | – | – | – | check: change 10 closed |
| **REC-28** | Language model picks between two heard versions, never rewrites | Cloud only; small models made transcripts worse, 42.0 to 49.1 | – | – | – | check: change 10 closed |
| **REC-39** | Names: a remembered term proposes, unboosted audio decides | 0.6–0.9 points with a list; wrong names 3 to about 1 (estimates) | – | – | – | check: change 6 closed |
| **REC-40** | Find list names by similar sound, across Hangul and Latin | Needed because "Ji-eun" came out as "GN" | – | – | – | check: change 6 closed |
| **REC-42** | Retest name boosting at strength 2 on new recordings | Only as the proposing step; alone it repeats seq 190. Backlog 2 | – | – | – | check: change 6 closed |
| **REC-71** | Let Cohere itself score both heard versions first | Only close calls go to the language model | – | – | – | check: change 10 closed |
| **REC-72** | SenseVoice as trigger if the timing heads stay blank | Fallback for change #9; about 0.1 s of CPU per line | – | – | – | check: change 9 closed |
| **REC-11** | Forbid an empty answer once on a hole | Optional step inside change #9; never speak the result | – | – | – | later |
| **REC-24** | Witness choice: Fun-ASR multilingual Nano | 5.2% error at about 0.27 s, but the licence must be read first | – | – | – | later |
| **REC-26** | Witness choice: Moonshine Korean | Very small (70 MB), 8.1% error, Korean only | – | – | – | later |
| **REC-34** | Confucius4-R2T2, trained never to revise itself | 6.8–7.5% Korean error; targets waiting, separate licence, GPU full. Backlog 9 | – | – | – | later |
| **REC-43** | Spot names from the recognizer's middle layers | Rare names 27.7 to 35.6 without training; Japanese only | – | – | – | later |
| **REC-64** | Unusual speaking rate as an alarm | Best cheap sign of invented text, but weak alone (.68) | – | – | – | later |
| **REC-68** | Limit output length by speech length | Fixed an old deadlock in September; check that the new engine has no fixed cap | – | – | – | later |
| **REC-69** | Empty history and language at every turn | Advice for the old engine, where history raised error from 7.9 to 87–136 | – | – | – | later |
| **REC-73** | Block list of common invented phrases | Ten phrases made over half of Whisper's inventions; but people really say "thank you" | – | – | – | later |

#### When words and sentences are released (111)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C10.10** | A pretend translator whose right answer is always known | Reliability | Run it on your last three bug fixes in the release code, before the fix. | If it finds none of them, it looks at the wrong things. | 1 day | open: no such random test; related faults were found and repaired by replay (ledger 253, 254) |
| **CP-09** | Different policy per direction | Commit timing; Word order differs, so thresholds should | – | – | – | do |
| **COM-8** | Let every finished sentence label its own earlier drafts | Free labels in any language: 10,000 sentences take about 4.8 GPU hours (estimate) | – | – | – | do |
| **COM-9** | Compare all release signals on the same saved logs | A new signal must beat the old learned rule's inputs by .03 in separation, or stop | – | – | – | do |
| **COM-10** | Search about five rule settings against those free labels | One day once the labels exist; no model needed | – | – | One day once the labels exist | do |
| **COM-11** | Report bad releases, number errors and slowest delays beside COMET | 1–2 days. 300 releases without an error show a rate under 1% | – | – | 1–2 days | do |
| **COM-12** | Word lists for negation, questions and numbers, per language | Meaning vectors barely react to negation (a margin of .015), so a list must | – | – | – | do |
| **COM-13** | Fall back to today's rules in noise or overlap | Wrong words give misleading signals; reuse the existing confidence limit of -.25 | – | – | – | do |
| **HID-3** | Compare each released line with the finished sentence's meaning | Logging only; the built meaning score separated .9375 in its own test | – | – | – | do |
| **HID-4** | Train small heads on uncertainty, never on "was it right" | Carried over to new data 2–10 points better in print | – | – | – | do |
| **TIME-1** | Split each word's delay into heard, confirmed, translated, shown | Delay; Half a day; do it before any further delay work | – | – | Half a day | do |
| **TIME-75** | Always print lost words beside every delay number | Delay; A lost line has no delay, so losing speech looks fast | – | – | – | do |
| **C10.11** | Find the rules that never act | Simpler code | If every rule acts at least 3 times on the development sets, there is nothing to remove. | in the test | half a day | Do, before the overnight test; partly done: removals were tested (ledger 248, 252); no count of rules that never act found |
| **C10.12** | A delay number that can’t be fooled by a quick start | Honest measurement | Compute the gap for your last ten runs. | If all gaps are under 10, no decision changes. | 1 to 2 hours | Do; open: the second scorer is not called (bench/metrics/latency.py:5) |
| **CP-06** | Pause thresholds by speaking rate | Commit timing; Part of the per-speaker memory. Test on fast speakers only | – | – | – | test first |
| **CP-11** | Track which source words are covered | Commit timing; Good detector of dropped content. Run it offline as a metric first | – | – | – | test first |
| **LT-05** | Learned commit scorer | Training and commit ideas; Only with new signals. The last one gave 76 false full stops against 8 | – | – | – | test first |
| **COM-14** | Skip the second draft at clear Korean sentence ends | An ending such as -습니다 settles the meaning; up to 0.44 s on those lines (estimate) | – | – | – | test first |
| **COM-15** | Ask whether the translator itself would stop here | Raised a quality–delay score from 48.2 to 75.1 in print, without training. No Korean result | – | – | – | test first |
| **COM-16** | Use the recognizer's own full-stop odds, corrected for cut-off audio | Free, but overlaps the sure-sentence shortcut that already saves 353 ms | – | – | – | test first |
| **COM-17** | Hold back words only when timing or the translator is unsure | 30–80 ms (estimate), instead of always holding the last two word pieces | – | – | – | test first |
| **COM-18** | Compare local and cloud drafts by meaning, at the same moment | A second opinion without waiting; your built meaning score separated .9375 in its own test | – | – | – | test first |
| **COM-19** | Accept two drafts that differ in words but not in meaning | Needs the number check too; a looser published version was faster but lost quality | – | – | – | test first |
| **COM-20** | Ask the translator to mark the part that cannot change | Lab only: a similar prompt made translation 200 ms slower | – | – | – | test first |
| **COM-21** | Ready-made sentence splitter (Segment Any Text) as the baseline | Half a day; every smarter signal must beat it. Its Korean score was not seen | – | – | Half a day | test first |
| **COM-22** | Ask for Korean clause endings that can continue | Makes early cuts sound natural; a similar prompt raised English–Japanese from 50.2 to 55.3 BLEU | – | – | – | test first |
| **COM-23** | Hold when a speaker repeats or corrects themselves | The detector is built and raised 0 false alarms in 235 tries; only its prompt note is used | – | – | – | test first |
| **COM-24** | Adjust the release limit until delay meets a target | Delay can be measured without labels; errors still need their own cap | – | – | – | test first |
| **COM-25** | Skip a new draft when the meaning has not changed | Saves calls and GPU time; count on saved logs how often it happens | – | – | – | test first |
| **COM-26** | Pick between two differing drafts by closeness to the source's meaning | Comparing two candidates was right 81–99% in print; one fixed limit is unreliable | – | – | – | test first |
| **COM-27** | Shade captions by how settled they are | Honest display that changes no text. Your decision | – | – | – | test first |
| **HID-5** | Train it on how much sampled endings differ | Handles surprises better than using the real ending alone; costs offline model time. Do the simple version first | – | – | – | test first |
| **HID-6** | Meaning-vector movement, corrected for sentence length, as a baseline | Needed only to prove that the smarter model adds something | – | – | – | test first |
| **HID-7** | Restart the agreement count when the meaning suddenly shifts | Nearly free; must beat a plain list of negation and number words by 10 points | – | – | – | test first |
| **HID-8** | Scan the recognizer's layers for boundaries, language, noise and turn ends | In your old Qwen3 model the boundary separated .90 by layer 9. Cohere has not been probed | – | – | – | test first |
| **HID-9** | Detect a finished turn from the recognizer's hidden layers | Labels are free, but a similar model scored .589 on casual Korean, close to chance | – | – | – | test first |
| **HID-10** | Combine tone, ending and meaning for unclear Korean endings (-는데, -요) | Low hope: tone alone fixed 0 lines and broke 15 | – | – | – | test first |
| **HID-11** | Compare a word's internal state across repeated decodes | Log only; overlaps the certainty and attention checks that are already live | – | – | – | test first |
| **HID-12** | Compare the translator's certainty and half-way answer with its next draft | Log only. Must beat certainty alone by .02; may slow doubtful releases, never speed them up | – | – | – | test first |
| **HID-13** | Predict when the Korean or Japanese verb has arrived | Only as a reason to keep waiting; ending rules may be enough | – | – | – | test first |
| **HID-14** | Check with parallel sentences that "settled" means the same everywhere | Needs a public set of translated sentences; no number yet | – | – | – | test first |
| **TIME-14** | Remove the sure-word shortcuts, one at a time | Delay; Part of the 12-setting night; they overlap with other brakes | – | – | – | test first; = `nosure` of the 21 prepared runs (see 6.1) |
| **TIME-15** | Remove re-listening after gaps, once #9 works | Delay; Rested on 4 changed turns | – | – | – | test first; = `nogap` of the 21 prepared runs; change 9, meant to replace it, was rejected |
| **TIME-16** | Remove the 0.9 s backup request | Delay; Provider order came later; judge it on the slowest lines | – | – | – | test first |
| **TIME-17** | Remove merging of fragments up to four words | Delay; Added for the old, smaller recognizer | – | – | – | test first; = `nomerge` of the 21 prepared runs |
| **TIME-18** | Remove context turns for the cloud translator | Delay; Judge on wrong-person errors, not COMET | – | – | – | test first; `ctx4` of the 21 prepared runs tries 4 turns. 10 beat 2 (206), 20 gave no clear gain (264) |
| **TIME-53** | Hold the Korean main verb until the sentence ending | Delay; Clause rules may already do it; check with 100 negation sentences | – | – | – | test first |
| **TIME-54** | Never release half a Korean word | Delay; Cheap check of the existing rule | – | – | – | test first |
| **TIME-61** | Show a marked draft line on screen | Delay; Live draft translation is already wired in. Feels about 0.8 s faster, but bends your "no withdrawal" rule, so ask users | – | – | – | test first |
| **C10.2** | A table of repeats needed, by the number of words behind | Delay | If words with two others behind them still change in more than 1.5% of cases, stop. | in the test | half a day to count, half a day to build | Test first; open |
| **C10.4** | Two filters for sentence ends without punctuation | Delay | Repeat the count on one hour of demo logs and mark each cut right or wrong. | Under 85% right, drop it. | half a day on top of 10.3 | Test first; open: the rule is still there (core/utils/turns.py:36) |
| **C10.5** | Count spellings that sound the same as agreement | Accuracy, delay on flickering words | Count in saved step logs how often a word swaps between two spellings with one key. | Under 0.5% of words, keep only the flag, or nothing. | 1.5 days | Test first; open |
| **C10.6** | Do not count a spelling twin as doubt | Delay | Log the top 4 for a replay and count low-margin words whose runner-up is a twin. | Under 5%, drop it. | 1 day | Test first; open |
| **F17-s2** | Two drafts that differ only in wording count as agreement if numbers, "not" and questions match | Delay | Test inside F17-I | – | – | partly covered by ledger 226, check |
| **F17-s7** | Voice at 1.6 times plus shorter spoken text and trimmed silence | Voice falls behind | – | – | – | partly done: shorter wording (ledger 212) and speed up to 1.45 (ledger 225) |
| **TIME-4** | Remove the two held-back pieces, then the third matching decode | Delay; Five stacked brakes hold about .44 s; 50–150 ms may return. Test removal overnight | – | – | – | half done: the held-back pieces are gone (`mask_k: 0`, 276); the third matching decode is A-X5 |
| **F17-A2** | Optional last part: drop fillers inside a cut piece only | Delay | Part of F17-A | – | – | open |
| **F17-H** | One gate for doubtful lines, raw audio decides | Noisy lines | "Only louder", cleaned, judge alone, helper with judge | At least 3 lines repaired for every line damaged | +3 days on change 9; needs GPU | open; change 9's score and re-listening were rejected (ledger 204, 214); quiet leveling just missed its mark (211) |
| **F17-I** | Keep the draft, re-score it, veto by opposite endings | Delay, local and hybrid | Saved drafts, four versions | Stop if the gap to win is under 0.15 s | 4 days; needs GPU | mostly tested, no gain: re-scoring and four imagined endings gave 1 or 2 safe releases in 705 drafts (ledger 226); endings only as a veto not tested |
| **F17-s3** | A calm meaning vector plus "the Korean verb has arrived" | Delay | Offline only | – | – | related model rejected (ledger 221) |
| **F18-a** | Find why the glossary written by a language model lost .027 (seq 56) | Unknown cause | Read the record | Stands until someone finds the cause | – | open |
| **F16-f** | Repair the plan's own claims on seq 55, 107, 23, 84–86/134 and 53 before relying on them | Wrong premises in the plan | Read the ledger lines | – | – | open; both versions are kept here and marked "Conflict" |
| **F16-g** | Test every pair in four versions (today, each part alone, both), count errors instead of COMET, and leave out one recording at a time | Unclear which part helps | 100–300 cases | If the synergy is about zero, keep only the better part; fix the mark before the run | – | open; a method, not a feature |
| **F16-h** | One shared deadline after the last spoken word: 0.8 s, or 1.2 s for an open line | Delays add up | – | At most 0.4 s extra | – | open |
| **F17-B3** | Add the margin check and the three-word minimum to the early text release | Wrong early releases | Part of F17-B | in the test | part of F17-B | open; not rechecked in the code |
| **CP-04** | Pace commits to the voice queue | Commit timing; Belongs in the queue planner. Captions should not wait for the voice | – | – | – | check: change 2 closed |
| **CP-10** | Check source support before speaking | Commit timing; For numbers first. General checks by the same model share its errors | – | – | – | check: change 1 closed |
| **COM-1** | Never release a number without its unit | A half-heard number once came out as "two weeks" instead of "ten days" | – | – | – | check: change 1 closed |
| **CP-01** | Sentence, clause or sense unit | Commit timing; Clause is in. The open part is splitting long clauses safely | – | – | – | not tested |
| **COM-5** | List about twenty meaning-flipping endings per language | One offline request per language, checked by a speaker; carries the idea above to all 14 languages | – | – | – | not tested |
| **COM-6** | Release topic, time and place before the Korean verb | About 0.24 s faster if half the clauses allow it (estimate) | – | – | – | not tested |
| **CP-07** | Text end-of-turn model | Commit timing; Not stated | – | – | – | later |
| **CP-08** | Small language model as boundary judge | Commit timing; Use offline to make labels. Live it costs more than it saves | – | – | – | later |
| **LT-01** | Fine-tuned translator that continues a prefix | Training and commit ideas; The best training target if training is allowed: cut-off sentences that stop instead of guessing | – | – | – | later |
| **COM-28** | Four cutting rules by word order, instead of one per language | The 14 languages fall into four groups; adopt this when you add a language pair | – | – | – | later |
| **COM-29** | Set each language's release limit without labels | Match the release rate on 10–20 minutes of plain audio; needed from the third language on | – | – | Match the release rate on 10–20 minutes of plain audio | later |
| **COM-30** | Adjust the limit from releases that later proved wrong | Needs roughly 1–9 hours of speech to settle, so it cannot help within one conversation | – | – | Needs roughly 1–9 hours of speech to settle, so it cannot help within one conversation | later |
| **COM-31** | One simple model that combines all signals | Your learned rule promised 5% errors and gave 6.95%; it needs new signals first | – | – | – | later |
| **COM-32** | Decode sooner only when a sentence seems nearly finished | 80–250 ms at most (estimate); faster steps everywhere hurt accuracy | – | – | – | later |
| **COM-33** | Small CPU language model that judges punctuation | Only if the recognizer's own odds fail; 10–30 ms per word (estimate) | – | – | – | later |
| **COM-34** | Learn cut points from subtitle line breaks | Unpublished idea: free in many languages, but noisy, and licences need checking | – | – | – | later |
| **COM-35** | Learn cut points from interpreters' transcripts | Somebody has to find the data first | – | – | – | later |
| **COM-36** | Large model marks cut points, small text model learns them | 3–4 days and a few dollars (estimate); the free labels come first | – | – | 3–4 days and a few dollars (estimate | later |
| **COM-37** | Reuse last semester's SEG scoring prompt as an offline teacher | Already paid for; too slow for live use | – | – | – | later |
| **COM-38** | Learn each speaker's usual pause and clause length | Fits with the memory work; no number yet | – | – | – | later |
| **COM-39** | Use the grammar type of the last word | About two days; start with a short list of Korean endings | – | – | About two days | later |
| **COM-40** | Start with a neutral frame, such as "About tomorrow's meeting" | Sounds odd when overused | – | – | – | later |
| **COM-41** | Word-by-word release between Korean and Japanese | Up to 1 s faster (estimate), but no data and no need yet | – | – | – | later |
| **COM-43** | Uncertainty about the next word as a boundary | Log it only: in Korean it is high at sentence ends and also before an open verb | – | – | – | later |
| **HID-15** | Read settledness from the local translator's hidden states | 2–3 days and engine changes; only if the plain scores stay under .85 separation | – | – | 2–3 days and engine changes | later |
| **HID-16** | Watch how old audio frames change between decodes | Log only; it mostly shows missing sound at the edge | – | – | – | later |
| **HID-17** | Read the sentence's meaning from the recognizer before it writes | Recognizing and writing take only about 60 ms, so there is little to save | – | – | – | later |
| **HID-18** | Predict the full meaning and turn it back into text (SONAR) | Attractive, but probably too large for 6 GB | – | – | – | later |
| **HID-19** | Bigger sentence models (LaBSE, BGE-M3) | React better to negation, .023 and .041 against .015, but four to five times larger | – | – | – | later |
| **HID-20** | Copy settledness labels between languages through aligned text | Overlaps the free labels from finished sentences | – | – | – | later |
| **HID-21** | Treat hidden states that stop changing as certainty | Seen by title only; nobody has shown that the two mean the same | – | – | – | later |
| **HID-22** | Use the settled-meaning curve to place SEG labels offline | An automatic label source for 14 languages, once change #16 works | – | – | – | later |
| **HID-23** | Find topic changes across the whole conversation | For logs or memory; needs minutes of talk, so it is useless inside one sentence | – | – | – | later |
| **HID-24** | Detect invented text from the recognizer's hidden states | 88–93% right on Whisper; try the simpler audio-support score of change #9 first | – | – | – | later |
| **HID-25** | Match the meaning of the audio with that of the text | Unpublished way to catch invented lines; only if change #9 disappoints | – | – | – | later |
| **HID-26** | Language of very short pieces from the recognizer's middle layers | No figure found for language; change #3 comes first | – | – | – | later |
| **HID-27** | Noise and overlap meter from hidden states | Told clean from noisy 90% of the time on Whisper; could switch early release off | – | – | – | later |
| **HID-28** | Skip late voice lines that add little new meaning | No evidence yet; change #2 comes first | – | – | – | later |
| **HID-29** | Compare release points with where people feel a break | A nice angle for a paper, with no effect on the product | – | – | – | later |
| **TIME-26** | Decode at once when a pause starts | Delay; Saves at most part of one 0.5 s step; head start already hides much | – | – | – | later |
| **TIME-30** | Re-measure earlier confirmation on today's system | Delay; Perhaps 50–150 ms now; first repair references and decide the trade | – | – | – | later |
| **TIME-51** | Use the translator's stop-or-continue probability | Delay; Strong in print (48.2 to 75.1), untested on top of agreement; delay is near its floor | – | – | – | later |
| **TIME-64** | Use old SEG text as a soft hint | Delay; Text-side hint only, never a hard cut | – | – | – | later |
| **TIME-73** | Cut text with a sentence-splitting model (SaT) | Delay; Not read; clause rules already exist | – | – | – | later |
| **C10.8** | Check what the joining step throws away | Accuracy in profiles without prefix mode | First check whether any live profile runs without prefix mode. | If none does, delete the function instead. | half a day | Later, or delete the path; open (core/pipeline/commit_controller.py:164) |
| **C10.9** | A marker that travels with the sound | Reliability, honest measurement | List the places that wait a fixed time for text to arrive. | Fewer than three means that the simple message is enough. | 2 to 3 days | Later, or together with “speech ended”; open |

#### Cut words and word-level evidence (20)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **FI-W4** | Log the best 20 choices for the last word | Nothing else can be tuned without it | – | – | – | do |
| **FI-W8** | Use today’s early-confirmation guards at a pause too | They are skipped there now | – | – | – | test first |
| **FI-W10** | Mark gaps for the translator, with one rule | An “unfinished” note on every draft failed (seq 127). Marked lines only are new | – | – | – | test first |
| **F12-b, FI-W3** | Label every cut our own code makes with edge_cause | Knowing beats guessing | Part of F12-k | – | – | open |
| **F12-c, FI-W5** | Ask the model "may this word still go on?" | Almost free; blind when the piece is itself a word | F12-k | Same as F12-k | needs GPU | open |
| **F12-d, FI-W6** | Ask whether all endings share a stem; show the stem, hold the ending | Depends on how the tokens split | F12-k | Same as F12-k | needs GPU | open |
| **F12-e, FI-W7** | Blank the last syllable and decode again | Guessed words; Direct proof of “heard” or “guessed” | F12-k | Same as F12-k | needs GPU | open |
| **F12-f** | A decode that starts in mid-word: decode again with 0.3 s more sound | – | F12-k | – | needs GPU | open |
| **F12-g, FI-W13** | Complete a word only above 75% on screen, 90% in the voice, never endings, numbers, names or negation | Wrong completions; 3 to 10 per hour | Hit rate measured per language | – | – | open |
| **F12-j** | Word edge module with six states, only when a line closes | – | F12-k | Above 3 marks per 100 words show only lost words | needs GPU | open |
| **F13-a, FI-T1** | One shared record per word, as a log only | Every later check; Base for everything else | Rebuild the text from it | Equal to today's text, letter by letter | 2–3 days | open |
| **F13-g, FI-T8** | Hold a draft from its first weak word, not always two words | Delay; Replaces a fixed two-word hold | – | – | – | open |
| **F13-i** | Log language odds per word | Wrong language | – | – | – | open |
| **F13-j** | Count how many Korean tokens the recognizer uses per word | Unknown tokenization | The count | – | 10 minutes | open |
| **F13-k** | Runner-up word as a trigger for "say that again?" | Misheard words | – | – | – | open, later |
| **F13-l** | Stop rules for the token work: count wrong confirmed words, edge-gate delay and damage from wrong confirmations | Token work that brings nothing | See the source section | in the test | – | open |
| **FI-T2** | Repair the margin of rescued words | One hour | – | – | – | test queued, see FA-13 |
| **FI-T17** | One audio language model for both jobs | Doesn’t fit into 6 GB | – | – | – | open: Plan |
| **FI-W12** | Ask the speaker to repeat a lost number or “not” | After the marks are trusted | – | – | – | later |
| **FI-T9** | Recognizer and translator vote per word | 0.3 points in print; needs real alternatives | – | – | – | later |

#### Names, memory and context (84)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **MEMR-18** | Record a 15-minute talk with ten planted names | Today's 100-second scenes are too short to show what a memory can do | – | – | – | do |
| **MEMT-18** | Fifteen scripted safety tests for the memory | Covers wrong entries, look-alike names, spoken commands and wiping; needs no audio model | – | – | – | do |
| **MEMT-19** | Tidy the memory only when something recurs | 87% fewer tokens in print. Recurrence alone never confirms an entry | – | – | – | do |
| **MEMR-19** | Add up the evidence from several hearings of a name | Three hearings lift .70 to .82 (estimate), but only if the right spelling already leads | – | – | – | test first |
| **MEMR-20** | Play an earlier recording of the name before the audio | Pairs text with sound, which the rejected text prompt lacked. The model may echo the name | – | – | – | test first |
| **MEMR-21** | Search for remembered names directly in the sound | The best published method on real calls, name error 61 to 27%. Korean quality is unknown | – | – | – | test first |
| **MEMR-22** | Require sound under every raised word, using the attention check | Free proof that the audio supports the word; that check is already live | – | – | – | test first |
| **MEMR-23** | Plant fake names that should never appear | If one ever shows up, the memory pushes too hard. Needs no labels | – | – | – | test first |
| **MEMR-24** | General list of Korean given names, active after 씨 or 이름은 | About 2,000 spellings; they only suggest candidates and never raise odds | – | – | – | test first |
| **MEMR-25** | Text model lists words expected in this scene | As candidates only: related but unsaid words were no likelier, .062 against .077 | – | – | – | test first |
| **MEMR-26** | Voice Memory style text correction for saved notes | Mistakes can be undone there, unlike in live speech | – | – | – | test first |
| **MEMT-20** | Remember who is who: titles and where people come from | Would fix "back home" becoming "in Korea", and a job title read as "on my behalf" | – | – | – | test first |
| **MEMT-21** | Learn polite or plain speech from sentence endings | A wrong guess is rude, so polite stays the default | – | – | – | test first |
| **MEMT-22** | Confirm entries automatically, for spelling only | Only after the silent stage shows at least 90% right | – | – | – | test first |
| **MEMT-23** | Use the local translator's own style setting for polite Korean | A few hours of GPU time; no such test was found in the ledger | – | – | – | test first |
| **MEMT-24** | Use its background setting with one line about the scene | Probably fails: earlier context lowered its lab score from .7923 to .7545 | – | – | – | test first |
| **MEMT-25** | Use its preference setting for rules | Low hope: small models follow rules loosely | – | – | – | test first |
| **MEMT-26** | Let cloud translations teach the backup translator terms | Helps only during internet outages in the hybrid profile, which are rare | – | – | – | test first |
| **MEMT-27** | Known mishearings raise doubt instead of changing text | 이 차 may be 2차, but it can really mean "this car" | – | – | – | test first |
| **MEMT-28** | Notice "no, I said…" as a correction | The best natural evidence, but rare: 0–3 per ten minutes (estimate) | – | – | – | test first |
| **MEMT-29** | Improve correction rules offline with the Voice Memory paper's method | Labels exist there; its "do not change" rules alone took error from 7.66 to 7.52% | – | – | – | test first |
| **MEMT-30** | Tidy the memory when the room closes | No time pressure; suggests lasting entries for the user to tap | – | – | – | test first |
| **MEMT-31** | Ask on screen which of two names is right | At most one silent question every two minutes | – | – | At most one silent question every two minutes | test first |
| **MEMT-32** | Say the title or "they" when a name is uncertain | Suspended entries give the doubt signal that was missing | – | – | – | test first |
| **MEMT-33** | Let the memory lengthen a wait when it causes the agreement | The safe direction: hold if two drafts agree only because of an entry | – | – | – | test first |
| **MEMT-34** | Explain a food name only the first time | Helps guests and shortens the voice queue | – | – | – | test first |
| **MEMT-35** | Search the memory by meaning instead of spelling | Could link "back home" to France; about 0.5 ms for 10,000 entries plus 3–8 ms (estimates) | – | – | – | test first |
| **C11.3** | Match Korean names by how they are pronounced | Accuracy on names | Take all names that your recognizer got wrong in saved runs, and see whether the right name ranks first under both scorers. | – | 1 to 1.5 days with a test set | Test first, as the finder inside change 6; open, change 6 closed |
| **C11.5** | Read a name’s last letter from the particle after it | Accuracy of name repair | Take 30 misheard names from saved runs. | If the heard particle fits the wrong name in over half of them, drop the check and keep only the repair. | half a day | Test first; open, change 6 closed |
| **C11.6** | New names after one mention, with the ending cut off correctly | Feeds the name memory | Run it over saved transcripts and read the first 100 proposals. | Under 50 real names, drop it. | 1 day | Test first, after 10.3; open, change 6 closed |
| **C11.9** | Find the words that need help in the recognizer’s own word list | Accuracy for names that nobody typed | Then take your 102 sound-alike mistakes. The right word should be marked “needs help” at least twice as often as random words of the same lines. | If not, the signal is worthless. | 1 day | Test first; open, change 6 closed |
| **MEMR-2** | Swap in a sound-alike remembered term, then re-score it against the audio | No engine change, 5–10 ms on few steps (estimate). Good and bad swaps must separate at about .956 | – | – | – | check: change 6 closed |
| **MEMR-3** | Treat a renamed speaker label as a confirmed name | The purest evidence there is, and it needs no model | – | – | – | check: change 6 closed |
| **MEMR-4** | Let users tap a word to fix it, and remember the fix | A person vouched for it, and it also shows what not to write | – | – | – | check: change 6 closed |
| **MEMR-5** | Catch introductions and spelled-out names | One hearing is enough when someone says "my name is" | – | – | – | check: change 6 closed |
| **MEMR-6** | Use the other speaker's language as evidence for a name | Korean 지은 can repair English "GN"; reachable wrong terms rise from 2 to 4 of 13 | – | – | – | check: change 6 closed |
| **MEMR-7** | Text model suggests a misheard word, and the audio decides | The only route to words never heard right; reach rises from 4 to 8 of 13 | – | – | – | check: change 6 closed |
| **MEMR-8** | Group different spellings of one sound to find unknown names | "GN", "Jiyun" and "Jin" were one person. Half a day, as part of the count | – | – | Half a day, as part of the count | check: change 6 closed |
| **MEMR-9** | Let the translator choose between words that sound the same | 5 of 13 wrong terms sound identical, like 2차; only meaning can decide | – | – | – | check: change 6 closed |
| **MEMR-10** | Remember how each name was misheard | The next match is exact ("GN" means Ji-eun), but the audio still decides | – | – | – | check: change 6 closed |
| **MEMR-11** | Store alternative names and known wrong forms per entry | Two fields worth copying from a published memory; its links between facts add nothing here | – | – | – | check: change 6 closed |
| **MEMR-12** | Match names by sound, ignoring Korean endings | 지은이가 and 지은 must count as one name; under 1 ms (estimate) | – | – | – | check: change 6 closed |
| **MEMR-13** | Raise rare words more than common ones, with a fixed cap | The one variant with a firm published gain, 2.55 to 2.25% word error | – | – | – | check: change 6 closed |
| **MEMR-14** | Make recently heard words more likely (cache model) | Its logic is part of the swap above; alone it gave only 2.55 to 2.34% | – | – | – | check: change 6 closed |
| **MEMR-15** | Activate a term only when sound or text hints at it | Selected terms beat raising everything, 44.4 against 41.2 BLEU in a speech translator | – | – | – | check: change 6 closed |
| **MEMR-16** | Judge certainty without the memory's help | Otherwise a raised word looks sure, is fixed early and can never be repaired | – | – | – | check: change 6 closed |
| **MEMR-17** | Test every raised name against its nearest ordinary word | Aims at the 3 false names from the last boosting test | – | – | – | check: change 6 closed |
| **MEMT-1** | Remember numbers as a check, never inside the prompt | Otherwise "actually, make it four" may come out as the old number | – | – | – | check: change 1 closed |
| **MEMT-2** | Name table with one-tap confirmation | Two hearings make a name only about 33% certain (estimate); a tap settles it | – | – | – | check: change 6 closed |
| **MEMT-3** | One spelling per name in the cloud prompt | A published name record raised consistency from 82.5 to 86.4% | – | – | – | check: change 6 closed |
| **MEMT-4** | Correct earlier mentions in notes and context only | Released text cannot change, but every mention in the notes can be right | – | – | – | check: change 6 closed |
| **MEMT-5** | Collect evidence silently before the memory may act | Nothing takes effect until at least 90% of the would-be entries prove right | – | – | – | check: change 6 closed |
| **MEMT-6** | Count only hearings made without the memory's help | Removes a wrong entry within ten mentions 98% of the time, against 26% otherwise (estimate) | – | – | – | check: change 6 closed |
| **MEMT-7** | Count each kind of evidence only once | A recognizer repeats its mistakes: 45–47% of entries confirmed by two hearings were wrong (simulation) | – | – | – | check: change 6 closed |
| **MEMT-8** | Ignore names a guest may have read off the screen | Once "Jin" is shown, the guest may start saying "Jin" | – | – | – | check: change 6 closed |
| **MEMT-9** | Redo every line the memory changed, without the memory | About 60 ms on 5–10% of lines, outside the live path (estimate) | – | – | – | check: change 6 closed |
| **MEMT-10** | Block rejected entries, and stop learning after repeated failures | Two contradictions suspend an entry; a bad one is gone within five uses 81% of the time (estimate) | – | – | – | check: change 6 closed |
| **MEMT-11** | Freeze the memory for the length of a sentence | Otherwise two drafts differ only because the memory changed, and the release waits longer | – | – | – | check: change 6 closed |
| **MEMT-12** | Store short typed facts, never sentences | Keeps overheard speech from giving the translator instructions | – | – | – | check: change 6 closed |
| **MEMT-13** | Let unused entries fade, with at most 20 active | Names stay all session, numbers last 3 minutes, unproven entries 20 minutes | – | – | Names stay all session, numbers last 3 minutes, unproven entries 20 minutes | check: change 6 closed |
| **MEMT-14** | Show the memory as a list with a "forget everything" button | Wiped when the room closes, unless the owner chooses to keep it | – | – | – | check: change 6 closed |
| **MEMT-15** | Remember who asked whom, to choose between "I" and "you" | 30–50% fewer wrong-person errors (estimate); both speaker labels must be right | – | – | – | check: change 11 closed |
| **MEMR-27** | Let the memory raise the recognizer's odds automatically | Only once 90% of entries prove right; the last attempt made 4 good and 7 bad edits | – | – | – | later |
| **MEMR-28** | Second recognizer confirms new names | Truly independent: certainty rises from about 33 to 80% (estimate). Needs change #10 | – | – | – | later |
| **MEMR-29** | Stronger boost deeper into a name, with an end-of-text correction | Matters only if boosting inside the recognizer's search comes back | – | – | – | later |
| **MEMR-30** | Four candidates, only on lines with a possible name | Also matters only if boosting inside the search comes back | – | – | – | later |
| **MEMR-31** | Store the recognizer's internal states per name and match them | 19% fewer name errors in print, but the compiled engine must change | – | – | – | later |
| **MEMR-32** | Store the sound of a confirmed name and match later audio | Evidence that does not depend on spelling; 19 MB of RAM for 200 names (estimate) | – | – | – | later |
| **MEMR-33** | Synthetic voice of a suggested word as a sound template | Useful if searching the sound directly fails; your voice engine can make it | – | – | – | later |
| **MEMR-34** | Insert stored attention states from an earlier mention | Playing the earlier recording does the same without changing the engine | – | – | – | later |
| **MEMR-35** | Cache that stores model states instead of words | No better than the plain cache on speech, 2.43 against 2.34% error | – | – | – | later |
| **MEMR-36** | Combine both recognizer heads for all words | Belongs to change #9 first | – | – | – | later |
| **MEMR-37** | Learn how each speaker's words get misheard | Needs more talk than one dinner | – | – | – | later |
| **MEMT-36** | Let the memory end waits earlier | 22 ms at best (estimate), and the two drafts stop being independent | – | – | – | later |
| **MEMT-37** | Running totals, such as five people being three plus two | Rare, and likely to raise false alarms | – | – | – | later |
| **MEMT-39** | Raise listed words slightly inside the local translator | Try the prompt first; strength 2 was best in print, and 5 did harm | – | – | – | later |
| **MEMT-40** | Search the scene set for similar phrases at every word | Listing the matching terms in the prompt already does this | – | – | – | later |
| **MEMT-42** | Personal name list kept between sessions | Strongest for regular meetings; only if the user agrees, with a delete page | – | – | – | later |
| **MEMT-44** | Read a photo of the menu or a sign | Evidence that does not depend on hearing; would have supplied 참이슬 and 물냉 | – | – | – | later |
| **MEMT-45** | Names from the calendar or contacts | Good names, but also other people's private data | – | – | – | later |
| **MEMT-47** | Compare two memory versions, room by room | One decision needs about 7–10 rooms (estimate) | – | – | – | later |
| **C11.7** | Facts with a start and an end | Accuracy of saved notes | Look through ten saved talks for an entry whose meaning changed. | If there is none, leave it out. | half a day inside change 6 | Later, but choose the record format now; open, change 6 closed |
| **C11.8** | Names in every possible spelling of tokens | Accuracy on names with endings | Cut 100 Korean names with 10 endings each, using Cohere’s tokenizer, which takes about 10 minutes. | If more than 90% share the same first tokens as the bare name, drop this. | 1 day, only if change 6 is built | Later, count first; open, change 6 closed |
| **C11.10** | One memory job at a time, thrown away when outdated | Reliability | Test with two corrections during one running job. The last one must win. | – | half a day inside that work | Later, when the memory is built; open, change 6 closed |

#### Translation (64)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C12.32** | Six fake provider faults as a one-minute test | Reliability | If `_test_api.py` in your newer tree already covers the six cases, skip that part. | If the loop finds nothing new in voice and recognizer after one day, stop there. | half a day for the six faults, half a day per further module | Do; check: server/tests/test_translation_outage.py covers a slow, hung and failing translator, not the faults inside a provider stream |
| **MT-9** | Re-translate finished lines for saved notes | One day; +.005 to .010 COMET in notes. Your decision | – | – | One day | do |
| **MT-21, RF-02** | Check spoken lines in the background and only log | 1–2 days; counts critical errors you cannot see now; Repair of spoken errors; Log silently first. Do not speak corrections yet | – | – | 1–2 days | do |
| **MT-59** | Check which licence file came with Hy-MT2 | Apache 2.0 since 27 May 2026; an older copy may hold older terms | – | – | – | do |
| **C12.26** | Pick the CPU backup’s file format by which fast kernels exist | Delay of a backup line | Combine this with idea 12.27 and compare COMET. Run `llama-bench` on the laptop with both files. | Under 5% difference, keep Q4_K_M. | 2 hours | Do with change 20; open: the file is Q4_K_M (core/translator/cpu_hymt.py:24); change 20 is kept as second backup (ledger 228) |
| **C12.27** | Shrink the backup translator with your own conversations as the guide | Accuracy of the backup | Translate 200 held-out lines with and without the guide. | If COMET does not differ, use the plain file. | half a day plus an hour of computing | Do with change 20; open; change 20 is kept as second backup (ledger 228) |
| **C12.28** | Keep two prompts ready in the CPU backup, one per direction | Delay of a backup line | The server prints its prompt time, so compare 20 alternating lines with `-np 1` and with `-np 2`. | – | 1 hour | Do with change 20; open: one prompt slot (core/translator/cpu_hymt.py:63); change 20 is kept as second backup (ledger 228) |
| **C12.29** | Many cores to read, few to write, and never more threads than free cores | Delay and reliability of the backup | Time 50 backup lines while the recognizer and the voice run, with both settings. | – | 2 hours | Do with changes 18 and 20; open: one thread number for reading and writing (core/translator/cpu_hymt.py:63) |
| **C12.34** | Compare CPU backups at your prompt length, not at 512 pieces | A sound choice, no gain by itself | The same table decides: if ik_llama.cpp wins at 15 pieces too, take it. | in the test | 1 hour inside the planned test | Do with the backup translator (change 20); open; change 20 is kept as second backup (ledger 228) |
| **TR-06** | Detect and mirror speech level | Translation; Learn it from five or more endings. A wrong guess is rude, so default to polite | – | – | – | test first |
| **TR-08** | Return speak, hold or confidence | Translation; Ask for one marker after the safe part, in the lab only | – | – | – | test first |
| **HI-04, MT-22** | General word for an uncertain name | Voice backlog and delay; Change 6 finally gives the signal: the name's state is "uncertain"; Needs a doubt signal; wrong names sound confident today | – | – | – | test first |
| **PX-04** | Sample several drafts, pick by agreement | Parallel work; Only local: a batch of 4–8 costs almost the same time there | – | – | – | test first |
| **LOOP-2** | Offline check of Dory on 100 lines | Optional: closes the question in a day. Expect .03–.10 COMET below today's model (estimate) | – | – | – | test first |
| **LOOP-3** | Use the big RAM translator to check spoken lines | Only after change #22 works; a different, stronger model at no GPU cost | – | – | – | test first |
| **LOOP-4** | Try Hy-MT3 1.8B again on today's fast engine | It lost only .0056 COMET, within noise; the 619 ms may come from the engine. Read that log first | – | – | – | test first |
| **LOOP-6** | 7-billion-parameter translator squeezed to 2-bit, on the GPU | About 450 ms per line against 261, and nearly all free memory (estimates) | – | – | – | test first |
| **LOOP-7** | Local translator decides when, cloud translator decides what | Fewer cloud calls, but probably 100–350 ms slower (estimate). Replay it on saved transcripts | – | – | – | test first |
| **LOOP-8** | Run some middle translator layers twice, without training | A long shot: 10% chance of a gain (estimate). Half a day offline | – | – | Half a day offline | test first |
| **LOOP-9** | Skip two to four translator layers, without training | Half a day; shows whether cutting layers is worth it | – | – | Half a day | test first |
| **MT-12** | Use re-translated lines as context for the next ones | Could help or hurt; showing the model its own text hurt before (seq 49) | – | – | – | test first |
| **MT-13** | Stronger cloud model for finished lines only | People scored Gemini 3.1 Pro 83.5, DeepSeek V4 Pro 74.4, English to Korean | – | – | – | test first |
| **MT-58** | Short Korean clauses joined like an interpreter | A prompt style for English to Korean; no Korean number | – | – | – | test first |
| **C12.6** | Let the clouds compete on your own last ten answers | Delay | Only log for one week. | If the fixed first choice is best in 90% of hours, don’t build the switch. | half a day for the log, half a day for the switch | Test first (log now, switch later); open: the order of the clouds is fixed in the live pipeline file |
| **C12.14** | Let the translation guess catch up after a difference, and stop guessing when it fails | Delay, local profile | On saved draft pairs, count on paper the steps that both methods save, and charge 49 ms per check. | So a check must yield at least 5 pieces to pay. | 1 day on top of it | Test first, on paper with change 19; open in this form; change 19 was rejected, both marks missed (ledger 227) |
| **C12.16** | A politeness knob inside the local translator, without training | Accuracy of speech level | Take 100 lines at four strengths, count plain endings and compute COMET. | If COMET falls by more than .005 before the plain endings halve, stop. | 2 to 3 days with the test | Test first; open |
| **C12.21** | A second opinion on odd Korean, used only as a trigger | Accuracy | Score candidates 1 and 2 on saved lines where candidate 2 was right. | If Kiwi prefers it in under 65%, drop this. | half a day if Kiwi is in | Test first, by counting; open |
| **C12.22** | If the continuation starts to repeat itself, wait instead of cutting | Accuracy, fewer spoken repeats | Count how many repeats come from a line’s own released words. | Under 1 in 500 lines, skip it. | half a day | Test first; open |
| **C12.30** | Keep the rarely used backup awake, because locking its memory does not work here | Reliability of the first backup line | Start the backup, use the laptop for 30 minutes with a browser open, and time the first line against the second. | Under 50 ms difference, skip it. | 1 hour | Test first; open |
| **C12.7** | One decoding rule for every copy of Hy-MT2, and a trap in the CPU backup | Reliability, accuracy | Convert the model and print its `general.sampling.*` keys. | If there are none, the trap does not exist for this model. | 1 hour for the settings, half a day for the comparison | partly done: the CPU backup sends temperature 0 (core/translator/cpu_hymt.py:115); the comparison with the 1.05 penalty is not done |
| **C12.8** | A brake for runaway translations, and a cancel that reaches the GPU loop | Worst-case delay, reliability | In saved local outputs, count the lines over the limit and the calls that ran on after their timeout. | If both are 0 in several hours, skip (b) and keep only (a). | 1 day | partly done: a cancel reaches the GPU loop (core/translator/fast_hymt.py); no brake for runaway text found |
| **C12.17** | Preview text must pass the same cleaning as the final text | Reliability of the live preview | Replay a recording and count previews that contain one of the four marks. | Zero means skip it. | 2 hours | partly done: the preview filters only thinking marks (core/translator/local_translator.py, on_token) |
| **TR-04** | Pass recognition uncertainty | Translation; Needs a different recognizer's reading, not five from one model | – | – | – | check: change 10 closed |
| **TR-07** | Glossary built from earlier turns | Translation; Retry with proof rules. −.0015 is far below the noise, so it showed nothing | – | – | – | check: change 6 closed |
| **HI-02** | Drop fillers within a budget | Voice backlog and delay; For the voice only, after translation | – | – | – | check: change 2 closed |
| **HI-09** | Hold numbers and dates until complete | Voice backlog and delay; Extend to counters: 열 may become 열흘 | – | – | – | check: change 1 closed |
| **MT-7** | Write the missing pronoun into the source for Hy-MT2 | Needed because extra context makes this model worse | – | – | – | check: change 11 closed |
| **MT-10** | Re-translate lines whose voice has not played | Shares one call with the short spoken form. Your decision | – | – | – | check: change 2 closed |
| **MT-11** | Re-translate for English to Korean only | Backlog 3 as written; judges give no reason to exclude the other direction in notes | – | – | – | check: change 2 closed |
| **MT-14** | Politeness check on Korean output | One rule stops "you can" becoming 넌 할 수; one day | – | – | one day | check: change 2 closed |
| **MT-16** | Send both hearings to the translator on doubtful lines | About 7–8 of 50 meaning errors repaired (estimate); needs the second recognizer | – | – | – | check: change 10 closed |
| **MT-39** | Hand-checked phrase sets per scene for the local translator | 10–25% of local-only term errors (estimate); the conversation only picks the set | – | – | – | check: change 17 closed |
| **HI-05** | Korean to English openings that stay true | Voice backlog and delay; Release topic, time and place only | – | – | – | not tested |
| **HI-08** | English to Korean word-order reformulation | Voice backlog and delay; Ask for clause endings that can continue (-는데, -고) | – | – | – | not tested |
| **TR-03, MT-53** | Retrieved examples in the prompt | Translation; Past outputs are unchecked. Only user-corrected lines are safe examples; +0.2–0.8 in one 2026 system; not tried here | – | – | – | later |
| **RF-04** | Repair quietly in the next line | Repair of spoken errors; Can confuse; needs the same alarm as HI-07 | – | – | – | later |
| **PX-06** | Share one GPU | Parallel work; One job queue with priorities matters for two rooms | – | – | – | later |
| **LOOP-10** | Parallel-loop translator, where all loops share one read of the weights | Three loops may cost only 5–30% more time (estimate), but no multilingual model exists yet | – | – | – | later |
| **LOOP-11** | Choose the number of loops per line by certainty | Saves about a quarter of the work; needs a looped translator first | – | – | – | later |
| **LOOP-12** | Continue the draft's loops to make the final text | Saves about 31% (estimate), but only when the heard text did not change | – | – | – | later |
| **LOOP-13** | Agreement between loops as a release signal | Weaker than plain certainty on a toy task, .80–.87 against .98–1.00 | – | – | – | later |
| **LOOP-14** | One looped base with a small add-on per language pair | Reached 76 COMET for English–Chinese; pays only with many pairs on one card | – | – | – | later |
| **LOOP-15** | Looped model small enough to stay in the CPU's cache | Unpublished idea: about 50 million shared weights would fit in 36 MB. No such model exists | – | – | – | later |
| **LOOP-16** | Redo only the doubtful words of the last draft | Suits repeated translation, but no small Korean model exists | – | – | – | later |
| **LOOP-17** | Korean general models: Kanana, EXAONE, SEED, Mi:dm | No translation scores were found, and licences vary | – | – | – | later |
| **LOOP-18** | Cut a large expert-mix model down to Korean only | Seen by title only; could let a model like change #22 fit the GPU | – | – | – | later |
| **LOOP-19** | On-device recurrent recognizer from NeurIPS 2026 | Seen by title only; read it first if Cohere is ever replaced | – | – | – | later |
| **MT-3** | Flag a list item without its count | Would catch "삼겹살, 목살 둘"; add after the basic check | – | – | – | later |
| **MT-15** | Session settings for politeness and gender | Helps drift; never guess gender | – | – | – | later |
| **MT-20** | Hold the voice when two hearings differ in meaning | +0.5–1 s of voice delay on 5–10% of lines; needs change #10 | – | – | – | later |
| **MT-54** | Automatic prompt tuning (GEPA) | +.005–.015 COMET (estimate); needs 450 checked items | – | – | – | later |
| **C12.15** | Numbers on rails while the translation is being written | Accuracy on numbers, local profile | Run the check of change 1 on saved local output. | If under 1% of lines have a number error, asking once more is enough. | 2 to 3 days | Later, after change 1; open; the number check of change 1 is merged (ledger 202) |
| **C12.20** | Draft at the speed the translator can keep | Steadier delay under load | Replay two rooms on the laptop and compare the recognizer’s slowest decodes with and without the spacing. | – | half a day | Later, with several rooms; open |
| **C12.24** | Carry the recognizer’s doubt to the right word of the translation | Trust, not word errors | Take 50 known errors and check whether the wrong target word is the marked one. | Under half, drop it. | 2 days after 12.23 | Later; open |

#### Voice output (50)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **TT-01** | Spoken delay as the main metric | Voice output; Same as DS-05 | – | – | – | do |
| **VOICE-41** | Score voice similarity on your own scale | Half a day; .15–.38 means nothing without the scorer's name | – | – | Half a day | do |
| **C13.3** | Write foreign words in Korean letters before the Korean voice reads them | Accuracy | Count Latin words in the Korean output of your saved runs. | Under 1 in 100 lines, build only the fixed list. | 1 day, and 1 more for part 4 | Do (part 4: test first); partly done: letters and units only (ledger 261) |
| **C13.9** | Keep a map from the spoken words back to the shown words | Reliability | To see whether you need the map, run the echo check on 20 lines with numbers, spoken text against shown text. | – | half a day, or 2 days if built later | Do, together with 13.1; open, and it matters now: words are spoken differently from the shown text since ledger 261 |
| **C13.15** | Spread the voice threads over all sixteen slow cores | Speed | Check the core numbers with `lscpu -e` first. Then time ten clauses each way. | – | minutes | Do, if you use the slow cores; open: no fixed cores in the code; fixed cores were left undone in change 18 (ledger 203) |
| **VOICE-21, CPU-22** | Pokka Mini, small cloning voice on the CPU | 39.7 times real time on an Apple chip; no Korean-only number; Possibly four times cheaper (estimate); Korean quality is not measured | – | – | – | test first |
| **VOICE-22** | Pokka, larger version | 9.7 times real time; same doubts | – | – | – | test first |
| **VOICE-23** | Ullim, Korean–English cloning voice | 4.91% Korean error, its own figure; weakest on mixed sentences | – | – | – | test first |
| **S2S-5** | Whisper's built-in translation as an offline alarm | Shows lines where it heard something and you wrote nothing; no labels needed | – | – | – | test first |
| **C13.11** | A shelf of ready-made short replies | Delay, CPU load | Before you build it, count how many translated lines in your saved runs occur twice or more. | Under 5%, drop the idea. | 1 day | Test first; open; short listener replies were not built (ledger 244) |
| **C13.13** | Stop a voice line in the middle when it is no longer wanted | Delay, CPU load | Count on a saved long run how many clauses were dropped while they were being computed. | Under 1 in 100, skip it. | 1 day | Test first, then do; open |
| **C13.14** | Speak two waiting lines at the same time | Delay with several listeners | On the laptop, time six lines one by one with four threads, and two at a time with two threads each. | – | 1 to 2 days | Test first; open |
| **C13.16** | Check whether short bursts of work land on slow cores | Speed | the log is the test. | If fast and slow cores differ by less than 5 ms, stop. | 1 hour | Test first (the log only); open |
| **C13.18** | One fixed volume correction per voice | Comfort, echo | the measurement is the test. | If all voices lie within 2 dB, drop the idea. | half a day | Test first (measure the voices); open |
| **C13.19** | Speed up the voice while it plays, from the backlog of that moment | Delay | First log, for each spoken line, the backlog when it was requested and when it was played. | If they differ by less than 0.5 s in 95% of the lines, do not build it. | 2 days, web first | Test first (the log), then do; partly done: prepared sound is played faster when lines wait (ledger 225, mobile/src/services/speech/hurry-audio.ts); not while it plays |
| **C13.21** | Check that the next clause is ready before the last one ends | Comfort | Log the gaps between clauses of the same line for a day. | If none is above 100 ms, skip it. | half a day | Test first (the log); open |
| **TT-04** | Policy when someone talks over the voice | Voice output; Duck first, then pause | – | – | – | open, change 8 |
| **F2-b** | The voice belongs to a confirmed person, not to a label | Voice changes person | FT-5 | At most 0.3 unplanned changes per person in two minutes | 1–2 days for the group (step 6) | open; possibly partly covered by ledger 194 and 197, check |
| **F2-c** | One voice per line, from the first piece to the last | Voice changes inside a sentence | FT-5 | No line with two voices over 400 spoken lines | 1–2 days for the group (step 6) | first lines repaired (ledger 237); locking a line to one voice waits for the log to show a need |
| **F2-d** | Stock voice frozen for the session; one early correction, or a tap on "lower" or "higher" voice | Man becomes woman | FT-5 | No line in the wrong voice group after a person's third line | 1–2 days for the group (step 6) | one early correction built (ledger 237); tap for lower or higher voice open |
| **F2-h** | Admission rules for a sample piece: 1.5 s after trimming, clear text, confirmed speaker, no second voice, no own voice | Poor clone sample | – | – | – | open |
| **F7-b** | "Speak now" key plays the waiting lines | Voice is buried | FT-9 | Same as F7-a | 0.5 day | open |
| **F7-c** | Automatic waiting: start after 0.6 s of silence if the sentence looks finished | Voice is buried | FT-9 | Same as F7-a | 2–3 days | open |
| **F7-d** | Say why it is quiet: "2 translations waiting" | Feels late | – | – | – | open |
| **F7-f** | Normal voice speed in demo mode, not 1.15x | Hard to follow | – | – | – | open |
| **F7-h** | Rule: audible or silent, never half-loud; don't lower the voice by 6 dB | Voice is buried | Rank by the table in the chapter | At most 2 of 40 human lines lost | – | open; conflict C1 |
| **F7-j** | A clearly different stock voice for earphones | Two voices overlap | – | – | – | open; possibly covered by ledger 194 (distinct voices), check |
| **C13.5** | Run the voice model’s two passes side by side | Speed | Repeat the 25 rounds on the laptop, 2 times 2 threads against 1 times 4. | Below 10%, drop it. | half a day after 13.2 | open; the cut model file of ledger 279 computes the two halves as one batch |
| **C13.10** | The voice's own warning light, if you stay on three full steps | Reliability | Run the same 120 lines on your files. | – | 2 hours once the cut file of 13.2 exists | open; written for three steps, the voice now takes 4 full and 1 plain step (279) |
| **VOICE-2** | Leave fillers out of the voice | Safest thing to omit; the caption stays complete | – | – | – | check: change 2 closed |
| **VOICE-3** | Merge two or three old waiting lines | Part of the same lane; check facts with the number check | – | – | – | check: change 2 closed |
| **VOICE-4** | Trim silent edges, 120 ms between lines | Worth about 1.08 times speed | – | – | – | check: change 2 closed |
| **VOICE-6** | Predict clip length and plan the queue | Supertonic knows the length before making sound | – | – | – | check: change 2 closed |
| **VOICE-56** | Offline: leave out filler-only lines by rule | The local translator has no tested length control | – | – | – | check: change 2 closed |
| **TT-05** | Clause or word-level synthesis | Voice output; The queue, not synthesis time, is the delay | – | – | – | later |
| **VOICE-19** | Mix two preset voices to get more | Cheap trick, unproven | – | – | – | later |
| **VOICE-24** | Pocket TTS with community Korean | Korean version not opened; only 2.3–2.5 times real time on a server CPU | – | – | – | later |
| **VOICE-32** | Other small voices not read (Raon, Magpie, Kokoro, NeuTTS, ZONOS2) | No Korean evidence in hand | – | – | – | later |
| **VOICE-36** | Pick the cleanest 8–15 s as the voice sample | Needed only with cloning; 5.5 s gave .24 similarity, 7.7 s .35 | – | – | – | later |
| **VOICE-40** | Reduce the foreign accent of a clone | Accent signal down 73%, but +.25 s | – | – | – | later |
| **VOICE-43** | Re-transcribe 5% of voice lines nightly | Finds silent faults; costs idle CPU | – | – | – | later |
| **VOICE-44** | Retry once when a clip's length looks wrong | Finds 94.7% of failures, but half its alarms are false | – | – | – | later |
| **VOICE-48** | Copy emotion and stress | Only titles read; words and timing come first | – | – | – | later |
| **VOICE-50** | Keep 300–500 ms of voice that can still be cancelled | Useful for unplayed corrections in change #2 | – | – | – | later |
| **VOICE-58** | Talk over the live speaker only with earphones | Avoids echo and two voices in one room | – | – | – | later |
| **VOICE-59, MEMT-41** | Pronunciation list for names | Cheap; add with the 150-item reading test; Cheap, once the name table exists | – | – | – | later |
| **VOICE-62** | Supertonic in 8-bit for less CPU load | Seen by title only | – | – | – | later |
| **S2S-23** | Arabic test: direct model against your pipeline | Publishable gap, but Arabic is not a goal now | – | – | – | later |
| **S2S-24** | Study X-Translator's public code | Closest open copy of your design; the paper body could not be read | – | – | – | later |
| **C13.20** | Hide a late next clause by drawing out the last one | Comfort | Collect the lengths of the holes between clauses. | If most are above 150 ms, skip it. | 1 day after 13.19 | Later; open |

#### App and screen (14)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C2.3** | Keep one list row from first draft to finished line, and hold the first line still in the large view | Calmer screen | Film the large view for one minute and count how often the first line moves. | Skip this part if your redesign with steady lines already covers it. | 1 day | Do; open: the open line is still the list footer (mobile/src/features/conversation/components/talk-list.tsx) and the large view is still centred |
| **PROD-12** | Show the source caption and a "translating" sign early | Cheapest way to make waiting feel shorter; no study found | – | – | – | test first |
| **C2.5** | Tap a word to see what else the recognizer could have heard | Accuracy of saved lines and names | Take 50 words that you know were wrong and check if the true word is among the top four at that place. | Under 30%, drop the idea. | 3 days with the app | Test first; open |
| **F3-d** | Every message about a line carries the whole line, an id and a version | This family of faults | 10,000 random message orders | Same text on server and screen every time | 2–3 days | open |
| **F6-b** | A small "listening" sign within 0.2 s that follows the microphone level | Feels late | F6-f | Same as F6-a | 2 days with F8 marks (step 14) | possibly covered by commit 3343fc0b (says what is happening before anyone speaks), check |
| **F6-c** | Live Korean: confirmed words dark, last words grey; check it is easy to see | Feels late | Look | – | – | open |
| **F6-e** | "Translating…" only while a request is open, "failed, try again" after 3 s | Feels late | – | – | – | possibly covered by commit ff6e85e0, check |
| **F3-f** | Speak nothing that is not in the line record; if a spoken part is not on screen within 1 s, send the line again and count it | Spoken but not shown | 10,000 random message orders | Same text on server and screen every time | part of F3-d | open |
| **PROD-11** | Hold-to-talk buttons, one per language | Certain language and speaker in hard noise; 1–2 days | – | – | 1–2 days | later |
| **PROD-14** | Short tone when a translation fails | Otherwise silence looks like a crash | – | – | – | later |
| **PROD-15** | Login, session limit and spending cap before public use | Confirmed missing in September; check the new server first | – | – | – | later |
| **PROD-16** | Record cost per session | $3.19 of $5 was used at M14 | – | – | – | later |
| **PROD-19** | Right-to-left Arabic screen and Arabic voice | Only if Arabic returns | – | – | – | later |
| **C2.7** | Count how far the words move | Makes screen changes testable | Run it on today’s large view. | If it shows no movement, either the number is useless or the screen is fine. | 1 day | Later; open |

#### Rooms, several phones, server and network (28)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **SERVE-28** | Put background checks on the CPU | The GPU has about .6 GB free, only about .3 GB in alpha, and runs one job at a time | – | – | – | do |
| **C14.3** | Open a spare line at the first missed answer | Reliability | Switch Wi-Fi off 10 times while someone talks and log the time until the next caption. | – | 1.5 days | Do the first step, test the second; open; reconnecting itself is done (ledger 245, 246) |
| **C14.8** | Measure how late sound arrives without matching the clocks of phone and laptop | Honest delay numbers | On the laptop, add an artificial delay with `tc netem delay 50ms 100ms` and see if the number follows. | – | half a day | Do; open |
| **C14.10** | An alarm when the server’s main loop is blocked | Finds hidden delay | Run it for one hour. | If no stall passes 50 ms, remove it. | half a day | Do; open: no alarm for a blocked loop found |
| **C14.11** | Keep Python’s garbage collector off the start-up objects | Delay in the slowest moments | Run only the logging for 30 minutes. | If no pass takes over 20 ms, skip the freeze. | 1 hour | Do; open |
| **C14.15** | After the storm, measure how long healing takes | Reliability | Stop the provider for 10 s in the soak test. | If translation is back within 5 s, there is nothing to do. | half a day | Do; open |
| **C14.16** | Shuffle the order of waiting tasks | Finds races | Put the order fault of document 2, tab 3 back in, where the screen clears early pieces before the final line. | If 100 seeds don’t find it, stop. | half a day and 1 day | Do for the server, test first for the app; open |
| **C14.17** | Test the live server in simulated time | Reliability, speed of work | Port three existing tests that use real waits. | If they become neither faster nor steadier, stop. | 2 days, shared with idea 16.2 | Do; open; the talks of ledger 253 and 254 were replayed in simulated time, not the live server |
| **FI-R14** | Second phone only for doubtful lines | New sound, unlike the re-decoding that failed (seq 83, 87) | – | – | – | test first |
| **FI-R15** | Phone’s automatic gain off in rooms | Helps patterns, may hurt far voices | – | – | – | test first |
| **C14.9** | Choose the best phone with three clocks instead of one | Accuracy in rooms with several phones | Count switches per minute for both rules on the simulated rooms of tab 9. | – | half a day inside the “room ear” module | Test first; partly done: the clearest phone is chosen (ledger 269, core/components/mixer/clearest.py), by another rule |
| **SERVE-40** | Stop calling a failing provider for a minute | Backup request and local fallback already cover most of this | – | – | – | partly: two failures in a row switch to the local translator, a probe follows after 5 s (`breaker_failures`, `breaker_probe_sec`) |
| **C14.14** | Add drops, pauses, background and a leftover check to the random-event test | Finds lost and doubled text | First build the fix of document 2, tab 3. Then run 2,000 random lists of 20 actions. | If all pass, stop. | 2 days | partly done: a test with random room changes exists (server/tests/test_room_changes.py); drops and pauses in it not checked |
| **F9-c** | Stamp the sound: number samples, late sound to its real time, gaps become silence | Doubled sentences | Two fake phones, one stalled 2 s (2 h, no GPU) | No extra room time, no old sound next to new | 0.5 day (FA-5) | late sound repaired (ledger 236) |
| **F9-g, FI-R7** | At most two recognizer streams per room | GPU limit; Keeps remote people apart when both talk | – | – | part of F9-a; needs GPU | open |
| **F9-h, FI-R12** | Replace the open line's sound with the better phone's copy, keep confirmed words | Handover; Almost free here; must not disturb confirmed words | – | – | part of F9-a | open |
| **F9-n, FI-R9** | Show late visitors the last 10 lines, if the host allows it | Visitors start blind; If the host allows it | – | – | – | open |
| **F9-s, FI-L4** | Translate into each person's own language only | Translator load; Saves one translator per unusual pair | – | – | – | open |
| **SERVE-6** | Use the timing head's text as the guess | 4.4 times faster in print but 12% more errors; decoding is only 60 ms | – | – | – | later |
| **SERVE-10** | A faster translator, only for speed | Conflict: the plan says no, from 30–36 ms on ns. Other sets gained 200–258 ms | – | – | – | later |
| **SERVE-16** | Llama.cpp version of the recognizer for the CPU | 1.3 times real time on 4 old cores; fine for offline labels | – | – | – | later |
| **SERVE-27** | Fixed order on the GPU: final, live, translation, background | Matters with several rooms; then it stops stalls | – | – | – | later |
| **SERVE-29** | Cheaper decoding to serve more rooms | 60 ms of each 500 ms step; helps rooms, not delay | – | – | – | later |
| **SERVE-30** | Drop partial decodes, never audio, when overloaded | The soak fix already holds; add if rooms grow | – | – | – | later |
| **SERVE-31** | Watchdog that restarts a stuck engine | No such failure in the digest | – | – | – | later |
| **SERVE-34** | Switch to WebRTC transport | No speed gain measured; useful later on weak mobile networks | – | – | – | later |
| **FI-R16** | Array processing over phones | At most 2 to 4 dB with perfect timing; live picking was as good in print | – | – | – | later |
| **FI-R17** | Decode several phones and combine the words | 27 to 24% errors in print, but N times the GPU; fine for saved records | – | – | – | later |

#### Loud music and songs (20)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **FI-O1** | Remove double lines by comparing their text | Rooms; Only as a safety net; people do say the same short word together | – | – | – | do |
| **FI-O2** | Log the music score, the rise and the phone’s sound settings | Music; Nothing can be tuned without them | – | – | – | done for songs (ledger 259) |
| **FI-M6** | Repeated-line check | Good for choruses only | – | – | – | test first |
| **FI-M8** | End a line when nobody near talks | In music the pause never comes | – | – | – | test first |
| **FI-M9** | Turn music-only stretches into silence | Can lose quiet people | – | – | – | test first, last |
| **FI-O3** | Compare the level across all phones | Music; A song is everywhere, a person is near one phone. Useless with one phone | – | – | – | test first |
| **FI-O4** | Let people lock the languages while music plays | Music; Stops foreign lyrics, but not lyrics in the same language | – | – | – | test first |
| **FI-O8** | Recognizer’s second head checks the last syllable | A second witness that looks at sound only | – | – | – | test first |
| **FI-O12** | Compare letters without punctuation, not token numbers | Tokens; The edge gate needs it | – | – | – | test first |
| **FI-O15** | Code helper that learns rules and holds back early releases | Commit; The last step. Small and removable, but the gain is uncertain. All variants are in tab 19 | – | – | – | test first |
| **FA-16, F11-b, FI-M1** | Fault: a lyric can unlock a language or create a speaker | Lasting damage; Stops lasting damage | F11-a, play saved songs (1 h) | Under 5 lyric words per minute, skip the judge | 1–2 days | mostly done: songs are marked, enter no memory, unlock no language (259, 266). Left: a song can still create a speaker |
| **F11-e, FI-M4** | The judge: fold a run of words when two different signs agree | Lyrics as text; Right shape; limits unproven | Saved audio | 80% fewer lyric words, at most 1% of real lines folded | – | open |
| **F11-h, FI-M10** | Karaoke switch for the user | Lyrics as text; A choice, not a detection | – | – | – | open |
| **F11-i, SPK-22** | A tap "ignore this voice" for a DJ, announcer or TV | Background voices; Safer than muting background people automatically | – | – | – | open |
| **FI-M11** | Music feed from the venue | About 10 dB, but only with partners | – | – | – | later |
| **FI-M12** | Recognize the song offline | About 30 MB for 10,000 songs; rights are the real cost | – | – | – | later |
| **FI-M13** | Extract one known voice | No recognition result against singing found | – | – | – | later |
| **FI-O5** | Headset or clip-on microphone | Music; Brings the microphone close; people must carry it | – | – | – | later |
| **FI-O9** | A large model picks among three heard candidates | It may choose, never invent | – | – | – | later |
| **FI-O10** | Spread of all probabilities instead of the margin | Measure it beside the margin in the same test | – | – | – | later |

#### Situations, surprises and the controller (43)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **F14-S5** | Prices, 만, 억 | Surprise; how often and how bad (1 to 5): 4, 5 | Notice by: Number and currency | Answer: The plan’s number check (#1); show the source digits too | – | partly: number check (202), short amounts repaired (257) |
| **F14-c** | One silent tap "say that again", no spoken questions | Unsure lines | – | – | – | open |
| **F15-a, FI-S8** | Situation controller with six states; log first | Hard situations; Log first how often each occurs | Log how often each state occurs | Starts after 2 s, ends after 8 s; the stricter value wins | 2–3 days with alarm and check (step 12) | open |
| **F15-b, FI-S6** | Budget for extra GPU work: one job at a time, 100 ms per second | GPU limit; Two good ideas together can break the limit | Fault test 4 in F15-e | No extra work while a line waits | needs GPU | open |
| **F15-c, FI-S2** | Alarm when two groups of signs disagree, log only | Surprises nobody listed; Free | Compare marks with real errors | An odd line may lose its voice, never its text | 2–3 days (step 12) | open |
| **F15-g** | One line waits at most 0.5 s extra, whatever the reason | Delays add up | – | At most 0.5 s | – | open |
| **F15-h** | Load control: drop extra work first when the GPU falls behind | GPU limit | Fault test 4 in F15-e | No extra work while a line waits | none stated; needs GPU | open |
| **F15-i, FI-S3** | Count "what?", 뭐라고요? and repeated sentences as our own errors | Hidden failures; Real failures, at no cost | – | – | – | open |
| **F14-d, FI-S5** | Side-talk answer: a pause tap and "hide the last 30 s" | Side talk, privacy; Certain and private | – | – | – | open |
| **F14-e, FI-S9** | Replace card and resident numbers (13 to 16 digits) before the text leaves for the cloud | Privacy; Private; may hurt Korean counting words | – | – | – | open |
| **F14-P1** | Whispering | Surprise; how often and how bad (1 to 5): 2, 3 | Notice by: Low level, no pitch | Answer: No new speaker; “a bit louder” once | – | open |
| **F14-P2** | Shouting, excitement | Surprise; how often and how bad (1 to 5): 3, 2 | Notice by: Clipped sound, far above the person’s own level | Answer: No new speaker | – | open |
| **F14-P3** | Children | Surprise; how often and how bad (1 to 5): 2, 4 | Notice by: High pitch and many unsure words | Answer: Join the pieces on screen; show, don’t speak, when unsure | – | open |
| **F14-P4** | Older or slow speakers with long pauses | Surprise; how often and how bad (1 to 5): 3, 3 | Notice by: Several lines without a sentence end | Answer: Join the pieces on screen | – | open |
| **F14-P5** | Dialect, strong accent | Surprise; how often and how bad (1 to 5): 3, 4 | Notice by: Unsure words although the sound is clean | Answer: Show the original too; “say it another way” | – | open |
| **F14-P6** | Stutter or speech impairment | Surprise; how often and how bad (1 to 5): 2, 5 | Notice by: Repeats in the text and in the sound | Answer: Don’t treat it as a loop; offer hold to talk | – | open |
| **F14-P7** | Eating, mask, hand over the mouth | Surprise; how often and how bad (1 to 5): 3, 2 | Notice by: High sounds missing, normal level | Answer: One hint | – | open |
| **F14-P8** | Laughing while talking | Surprise; how often and how bad (1 to 5): 4, 3 | Notice by: Voice time without stable words | Answer: Drop laughter, keep words, no new speaker | – | open |
| **F14-S8** | Sarcasm, jokes, puns | Surprise; how often and how bad (1 to 5): 3, 2 | Notice by: No reliable sign | Answer: Translate plainly | – | open |
| **F14-S10** | Formal and casual Korean | Surprise; how often and how bad (1 to 5): 5, 2 | Notice by: Ending of the source | Answer: Keep the polite default; let people choose | – | open |
| **F14-L1** | Wind | Surprise; how often and how bad (1 to 5): 3, 3 | Notice by: Sudden energy below 150 Hz | Answer: “Turn away from the wind” | – | open |
| **F14-L2** | Car or bus | Surprise; how often and how bad (1 to 5): 3, 2 | Notice by: High, steady background | Answer: Show only, when unsure | – | open |
| **F14-L3** | Station announcement | Surprise; how often and how bad (1 to 5): 3, 3 | Notice by: New far voice, a chime | Answer: Show as “nearby voice”, don’t speak it | – | open |
| **F14-L4** | TV or another table | Surprise; how often and how bad (1 to 5): 4, 4 | Notice by: Far voice that never answers anyone | Answer: The same, plus “ignore this voice” | – | open |
| **F14-L5** | Large echoing hall | Surprise; how often and how bad (1 to 5): 2, 3 | Notice by: Sound fades slowly after speech | Answer: “Move closer” | – | open |
| **F14-L6** | Phone in a bag, or a hand on the microphone | Surprise; how often and how bad (1 to 5): 2, 4 | Notice by: High sounds suddenly gone | Answer: One clear message | – | open |
| **F14-L7** | Loud music | Surprise; how often and how bad (1 to 5): see tab 11 | Notice by: not stated | Answer: not stated | – | open |
| **F14-D1** | Bluetooth connects or drops | Surprise; how often and how bad (1 to 5): 4, 3 | Notice by: Change message from the phone | Answer: Switch mode, reset the echo guard | – | open |
| **F14-D2** | Incoming call | Surprise; how often and how bad (1 to 5): 3, 4 | Notice by: Interruption, or all zeros | Answer: “A call has the microphone”; go on by itself later | – | zero sound is noticed (ledger 232), the call itself needs a phone |
| **F14-D3** | App in the background | Surprise; how often and how bad (1 to 5): 4, 2 | Notice by: App state | Answer: Tell the others | – | open |
| **F14-D4** | Hot phone, low battery | Surprise; how often and how bad (1 to 5): 2, 3 | Notice by: Late sound | Answer: Voice off first | – | open |
| **F14-D5** | GPU hot, or shared with a game | Surprise; how often and how bad (1 to 5): 2, 5 | Notice by: Decode time, seconds behind | Answer: Drop extra work first, sound last | – | open |
| **F14-D6** | GPU memory full | Surprise; how often and how bad (1 to 5): 2, 5 | Notice by: Error text | Answer: Free memory, reopen the line | – | open |
| **F14-D9** | Two STiTy phones translating each other | Surprise; how often and how bad (1 to 5): 2, 5 | Notice by: A heard line equals one translated seconds ago | Answer: After two rounds, voice off for 30 s | – | open |
| **F14-M1** | Side talk, ordering coffee, talking to a pet | Surprise; how often and how bad (1 to 5): 5, 3 | Notice by: No reliable sign | Answer: A pause tap, and “hide the last 30 s” | – | open |
| **F14-M2** | A 10-minute talk without a pause | Surprise; how often and how bad (1 to 5): 2, 3 | Notice by: One speaker, no pause | Answer: Text first; voice waits for a pause | – | open |
| **F14-M3** | Reading a menu aloud | Surprise; how often and how bad (1 to 5): 3, 3 | Notice by: Short nouns and prices | Answer: Show a list | – | open |
| **F14-M4** | Someone reads the translation aloud | Surprise; how often and how bad (1 to 5): 3, 3 | Notice by: Equals text shown in the last 20 s | Answer: Show once in grey, don’t speak | – | open |
| **F14-M5** | Minutes of silence | Surprise; how often and how bad (1 to 5): 4, 1 | Notice by: No voice for 60 s | Answer: Stop extra work | – | open |
| **F14-M6** | “What?”, 뭐라고요?, or the same sentence again | Surprise; how often and how bad (1 to 5): 4, 4 | Notice by: Repair word within 6 s, or a repeat | Answer: Count it as our error; offer the second hearing | – | open |
| **F14-M9** | Card number, resident number | Surprise; how often and how bad (1 to 5): 2, 5 | Notice by: 13 to 16 digits | Answer: Replace the digits before the text leaves for the cloud | – | open |
| **F14-M10** | Recording without consent | Surprise; how often and how bad (1 to 5): 2, 5 | Notice by: Recording switch | Answer: A visible sign on every phone | – | open |
| **FI-S10** | Sound classifier for states | 5 to 10 s slow | – | – | – | later |

#### Records and privacy (3)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C15.8** | Saved monologues in paragraphs | Readability only | Take three saved long talks and let two people mark where they would break. Compare the model with them. | – | 1 to 2 days through the C interface | Later; open |
| **C15.9** | Every saved file and message says the oldest reader that may open it | Reliability | Put the question into your checklist for changes in `server/app/models/`. | If only one app build will ever exist per server, skip this. | half a day | Later, but before the first test with people outside the team; open: no such version number found |
| **C15.10** | A homework list for the time after the talk | Reliability | Stop the server by force during a job and start it again. The job must run once more and end well. | – | 1 day after 15.1 | Later, with the first job that needs it; open |

#### Speed: GPU and CPU (56)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **GPU-4** | Profile one decode step by step before writing more kernels | Nobody knows where the 60 ms per decode goes; about one day decides most rows below | – | – | about one day decides most rows below | do |
| **GPU-6** | Cut the wait before the local translator's first word | It takes 49 ms, but one pass needs only 9.4; about 25 ms per draft can go (estimate) | – | – | – | do |
| **GPU-8** | Release spare GPU memory that PyTorch holds but does not use | May return 0.1–0.4 GB (estimate); about two hours of work | – | – | about two hours of work | do |
| **GPU-9** | Record GPU power, clock speed and temperature during the long test | This laptop chip may run anywhere from 35 to 140 W, and nobody has checked | – | – | – | do |
| **GPU-10** | Run speed tests only after fifteen minutes of warm-up | Voice and speaker models heat the same laptop, so cold results look too good | – | – | – | do |
| **GPU-11** | Keep the recognizer's two small timing heads loaded | 38 MB; changes #9 and #21 depend on them. First check that the fast engine kept them | – | – | – | do |
| **CPU-10** | Turn off slow handling of near-zero numbers in audio code | Minutes of work; fading audio can otherwise slow filters many times over | – | – | – | do |
| **GPU-12** | Do word scoring, masks and boosts in one GPU step | Fewer stops per word: 2–15 ms per decode (estimate). Profile first | – | – | – | test first |
| **GPU-13** | Let several versions of the same moment's draft vote, in one batch | Could save 50–150 ms of waiting (estimate). Parallel cloud drafts queued for 7.3 s; local ones would not | – | – | – | test first |
| **GPU-14** | Nudge the translator toward its last draft so wording stops flipping | Flicker fell 33% in print, but two agreeing drafts then prove less | – | – | – | test first |
| **GPU-16** | Second recognizer on the GPU | Under 50 ms per line against about 280 ms on the CPU (estimates) | – | – | – | test first |
| **GPU-19** | One queue for all GPU work, with pauses between translated words | 0–5 ms for one room (estimate); it mainly protects the slowest lines and a second room | – | – | – | test first |
| **GPU-20** | Give the recognizer higher GPU priority | Only a hint to the GPU, not a guarantee; try it together with the single queue | – | – | – | test first |
| **GPU-21** | Run recognizer and translator inside one program | May free 0.2–0.5 GB (estimate); first check whether they already share one | – | – | – | test first |
| **GPU-22** | Stop the GPU from slowing down between decodes | 0–20 ms per decode for free, if spaced-out decodes turn out slower (estimate) | – | – | – | test first |
| **GPU-23** | Cap the top GPU speed for a cooler, quieter laptop | The translator loses little because memory limits it; the recognizer may lose 3–6 ms (estimate) | – | – | – | test first |
| **GPU-24** | Measure on battery; refuse the local profile if speed collapses | One measurement; no number exists yet | – | – | – | test first |
| **GPU-25** | Sample eight local translations and keep the most typical one | Nearly free in time, but a wider search found no gain before. Finished lines only, offline | – | – | – | test first |
| **CPU-13** | Compute the sound picture (spectrogram) only for new audio | 0–40 ms per decode (estimate). Time today's version first; skip this if it takes under 3 ms | – | – | – | test first |
| **CPU-14** | Compute the sound picture on the GPU instead | The alternative to the row above; trivial work there, but uses a little GPU memory | – | – | – | test first |
| **CPU-15** | Let a small streaming CPU recognizer confirm words earlier | 50–150 ms less waiting (estimate); uses the same test run as change #10 | – | – | – | test first |
| **CPU-16** | Use the CPU recognizer to spot speech the main one skipped | A free by-product of the change #10 test | – | – | – | test first |
| **CPU-17** | Use the CPU recognizer as an extra language vote | As a warning flag only: letting languages compete by score was right just 60% of the time | – | – | – | test first |
| **CPU-18** | Keep rare models in RAM and load them onto the GPU when needed | About 150 ms to load 1.9 GB (estimate); suits models you use rarely | – | – | – | test first |
| **CPU-19** | 2-bit local translator on the CPU | Could free 2 GB in the local profile at 260–500 ms per line (estimate). Test Korean quality first | – | – | – | test first |
| **CPU-20** | 1.25-bit local translator, only 440 MB | Small enough for the GPU, or for live CPU drafts; no Korean quality figure exists | – | – | – | test first |
| **CPU-21** | Faster voice build, then five synthesis steps instead of three | Five steps cost up to 1.67 times more; today's 32% speed-up already pays for part of it | – | – | – | test first; the voice already takes 4 full and 1 plain step (279) |
| **CPU-23** | Run the voice in its own program | Only if profiling shows the stages waiting for Python's lock | – | – | – | test first |
| **GPU-7** | Stop a draft once its usable part is done or newer speech arrives | The last two word pieces are thrown away anyway: about 21 ms per call (estimate) | – | – | – | partly: a finished line stops a draft of other words (254) |
| **CPU-4** | Give each CPU model fixed cores and stop idle threads from spinning | Each model may start 24 threads; could cut the slowest first-voice times by 100–300 ms (estimate) | – | – | – | partly: no more spinning (203); fixed cores not done |
| **CPU-1** | Look up and build the conversation memory on the CPU | Under 5 ms per step at 10,000 entries, and no GPU memory (estimate) | – | – | – | check: change 6 closed |
| **CPU-3** | Run that recognizer with sherpa-onnx or parakeet.cpp | Ready-made; parakeet.cpp ran a small model about 35 times faster than real time | – | – | – | check: change 10 closed |
| **CPU-5** | Reserve two fast cores for feeding the GPU | Protects decode time. Drop it if the slowest decodes change by less than 10% | – | – | – | check: change 18 closed |
| **CPU-7** | Start the backup translator after 0.7 s instead of 1.5 s | Late lines arrive about 0.6 s sooner; that is under 10% of lines (estimate) | – | – | – | not tested |
| **GPU-27** | Guess the newest words from an early recognizer layer | The old transcript cannot help with the last one to three words; saves only 3–12 ms (estimate) | – | – | – | later |
| **GPU-28** | Process a second audio view in the same recognizer pass | Helps re-listening and separated speakers, not delay; cheap only for windows under 6–10 s | – | – | – | later |
| **GPU-29** | Batch several rooms, or draft and final decodes, together | Two rooms should cost well under twice one (estimate); matters only when you serve rooms | – | – | – | later |
| **GPU-30** | Recompute only the last seconds of audio inside the recognizer | 3–20 ms on long windows (estimate), but small drift could make words flicker. Mostly for more rooms | – | – | – | later |
| **GPU-35** | Keep two candidate transcripts only where the recognizer is unsure | 2–5 ms (estimate); the second candidate earns quality today | – | – | – | later |
| **GPU-36** | Abandon a decode when newer audio is already waiting | Matters only under load, for the slowest lines | – | – | – | later |
| **GPU-37** | A 4-billion-parameter local translator in 4-bit | Needs 0.4 GB more (estimate), and the 4-billion models tried lost .022–.032 COMET | – | – | – | later |
| **GPU-39** | Run recognizer and translator at the same moment on purpose | About zero gain for one room (estimate) | – | – | – | later |
| **GPU-40** | Second GPU, or a GPU in another machine | Large gain, but audio must stay on your machine. Your decision | – | – | – | later |
| **CPU-24** | Raise the CPU power limit, or lower the GPU's | Both share one cooler; first measure how much they disturb each other | – | – | – | later |
| **CPU-25** | Move the local profile's main translator to the CPU in 4-bit | Frees 2 GB but adds 130–270 ms per line (estimate) | – | – | – | later |
| **CPU-27** | CPU copy of the recognizer's writing part to compare candidate words | 30–60 ms on the CPU against 5–10 on the idle GPU (estimates) | – | – | – | later |
| **CPU-28** | Run the recognizer's small timing head on the CPU | Saves 38 MB and takes under 1 ms (estimate); either place works | – | – | – | later |
| **CPU-30** | Small word-sequence language model on the CPU | About 0.1 ms per step (estimate); value unproven, and it may polish errors | – | – | – | later |
| **CPU-31** | Faster text comparison for echo, duplicates and name lookup | Saves up to 7 ms per echo check (estimate); do it when you next edit that code | – | – | – | later |
| **CPU-32** | GPU model drafts for the big translator in RAM | Only if change #22 is built; the paper was seen by title only | – | – | – | later |
| **CPU-33** | CPU translates the other direction while the language is unsure | Helps about 14% of segments at most; change #3 fixes the cause | – | – | – | later |
| **CPU-34** | Voice on the Intel graphics chip | Frees fast cores, but needs driver work and a check that it sounds the same | – | – | – | later |
| **CPU-35** | Second recognizer on the Intel graphics chip | 0.3–0.5 s per window (estimate); no measurement found for this chip | – | – | – | later |
| **CPU-36** | Move the state of idle rooms to RAM | 13 MB takes about 1 ms (estimate), but room state is not what limits rooms | – | – | – | later |
| **CPU-37** | CPU-only mode for laptops without an NVIDIA card | Should fit, with clearly lower quality; useful for demos | – | – | – | later |
| **CPU-38** | Buy a newer laptop or server processor | Would speed up 2-bit translation; outside this project | – | – | – | later |

#### Tests and the experiment loop (69)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **DS-01** | Two hours or more of real Korean–English talk | Test data and logs; Add 30–60 sealed minutes with new speakers. Nothing else can confirm small gains | – | – | – | do |
| **DS-02** | Slices for rare behaviours | Test data and logs; Add long fast speech and talks where names repeat. Both are missing today | – | – | – | do |
| **DS-05** | Spoken delay, voice backlog, time per stage | Test data and logs; The voice queue (3.2 s median) is longer than the caption delay. Measure it | – | – | – | do |
| **EVAL-9, RN-23** | About 150 yes/no key-fact questions | Sees wrong numbers and persons that COMET misses; the plan's merge gate needs it; 85 decided pairs detect a 65:35 preference | – | – | – | do |
| **EVAL-11** | Change the COMET limit from -.005 to -.010 | A true loss of .01 passes today about 30% of the time | – | – | – | do |
| **EVAL-12** | Compare with the v2 release every 10 merges | Catches slow loss that single tests miss | – | – | – | do |
| **EVAL-14** | Resample whole conversations, not lines | Ordinary intervals covered the truth 69% of the time in one simulation | – | – | – | do |
| **EVAL-37** | Feed the scorer fake systems with known answers | Half a day; finds silent scorer faults | – | – | Half a day | do |
| **EVAL-53** | Always compare turn models with plain silence | Only if a turn model is ever tested | – | – | – | do |
| **EVAL-55** | Accept both spellings of loanwords and numbers when scoring | Spelling alone was 4.9% of apparent error in one Korean–English set | – | – | – | do |
| **EVAL-56** | Report the worst direction first | Averages hid a 66% loss in one language in September | – | – | – | do |
| **IMP-4** | A merge must improve its own target or remove code | Simulation: 57–63 harmful changes slip in otherwise, against about 1 | – | – | – | do |
| **IMP-6** | Agent for code and diagnosis, plain search for thresholds | Settings alone reached .98 times the hand-tuned score; code changes 1.10 | – | – | – | do |
| **IMP-9** | Record failures with reason and smallest visible effect | "Not shown" must not be stored as "does not work" | – | – | – | do |
| **IMP-11** | Create the missing backlog file | Your prompt asks for it and it does not exist | – | – | – | do |
| **IMP-16** | Let the agent flag a problem to a person | Cut cheating from 54 to 9% in one test | – | – | – | do |
| **IMP-32** | A person sets the weekly goal and approves merges | Agents miss wrong settings that a person spots | – | – | – | do |
| **C16.4** | Break the live code on purpose and see which tests wake up | Reliability | Read ten of the unnoticed ones. | If nobody would mind any of them, drop the idea. | half a day | Do; open |
| **C16.5** | Stop a losing experiment early, without fooling yourself | Speed of experiments | Replay your saved `items.jsonl` of kept and reverted runs in random order. | The rule must stop no kept run. | half a day | Do; open: no stop rule found in bench |
| **C16.6** | Know when a saved recognizer tape is still valid, and which lines a change can touch | Speed of experiments | Run the same recognizer twice and compare the tapes. | If the text differs, a tape is one sample and not the truth. | 1 day each | Do the tape key, test first the line map; open |
| **C16.7** | A list of changes that must not matter, for recordings nobody has written down | Accuracy, reliability | On dev, compare the word error of lines that flip with that of lines that don’t. | If it is the same, the signal is worthless. | 1 day for the runner, about an hour per row | Do the rows marked “first”, test first the rest; open |
| **C16.8** | Shrink a bad recording to the shortest clip that still fails | Reliability | Take five known faults. | If the clips stay over 15 s, most faults need the full window and a fixed cut of 25 s does as well. | 1 day | Do, when you build the 40 clips; open |
| **C16.9** | Replay the network too, not only the sound | Reliability of every test about delay | Replay one good session with the campus trace. | If delay and words stay the same, network timing is not your problem. | 1 day | Do; open: sound is fed at an even pace (core/utils/audio.py:75) |
| **C16.10** | Build whole conversations with real pauses and exact truth about who spoke when | Accuracy of speakers, language and overlap | Build a copy of one real scene from its own lines. | If the error differs by more than a factor of 1.5, don’t trust it. | 1.5 days | Do; open |
| **C16.11** | Run both versions in turns, not one after the other | Trust in delay numbers | Run A against A, once in turns and once in blocks. | If the spread is the same, blocks are fine. | half a day | Do, for the final live check; open |
| **C16.13** | Read the lines first where repeats disagree | Better use of the agent’s effort and tokens | Take the last five merged fixes. | If their lines were not in the top 20 by gap, drop the idea. | 2 hours | Do; open |
| **C16.16** | A one-line index for the agent, long texts by reference | Fewer tokens per session | Count the tokens at the start of five sessions. | Under 10,000 means there is no problem to solve. | 2 hours | Do; open |
| **IMP-8** | Second model reviews each change for bugs first | 1.10 to 1.45 times in one campaign outside speech | – | – | – | test first |
| **C16.12** | More units for word errors: count between safe words | Speed of experiments | Compare A against A with two provider seeds and two kernels. | If it calls more than 5 in 100 “different”, it is too eager. | half a day | Test first; open |
| **C16.14** | Which rejected branch was best on which line? | Accuracy, from runs you already have | Make the same table with repeats of one pipeline only. | If “winners” appear there just as often, it is noise. | half a day | Test first; open |
| **A-S4** | Sort by cause: 26 wrong-language segments, 23 wrong-speaker lines, the unexplained 28% of noisy loss | Unknown causes | The sorting | – | 1 day | partly done: language ledger 205, speakers 223, remaining errors 219; the 28% not found, check |
| **A-X10** | Keep the -.005 COMET guard only with the translation cache, and watch counted errors | Misleading measure | – | – | – | partly done: cache merged (ledger 201) |
| **EVAL-13** | Run the same system against itself to learn the noise | Assumed spread values drive every sample size here | – | – | – | partly: chance measured by repeats (247, 252, see 3.5); no standing test |
| **A-S1, EVAL-4** | Repair references, starting with the 17 bad ones among the 80 worst lines | Gains can't be seen; Up to about .008 COMET of false error | – | Removes up to about .008 COMET of false error | 1–2 days | open |
| **A-S2, EVAL-5** | About 40 regression clips, one per row of the failures tab | Fixed failures come back; A fixed failure cannot return unseen; 1.5 days | – | A fixed failure can't come back unnoticed | 1.5 days | open |
| **A-X11, IMP-5** | Remove the old pipeline text in CLAUDE.md | Wrong instructions; The agent reads it | – | – | – | half done: the command list is new, but the opening text of CLAUDE.md still describes Qwen3-ASR |
| **A-K3** | Commit the benchmark scripts that exist on one machine only | Lost work | – | – | – | open: still true, about 100 files in agent/ are not in git |
| **A-G1, IMP-3** | Write down the five merge gates | Small harm goes unseen; The delay limit changed from 150 ms to about 1 s without one | – | As listed in the section | – | open, check |
| **A-W1, SERVE-39** | Watch without references: speech with no text, muted lines, language flips, queue wait, skips, stalls | Silent failures; Needs no reference texts | – | Alarm on speech seconds with no text | – | open |
| **EVAL-3** | Score a lost or unspoken line as zero | Otherwise deleting speech looks like progress | – | – | – | half done: agent/eval_split.py scores an empty translation as 0 (201); unspoken lines are not counted |
| **FS-1** | Read JAL-Turn and the 2026 paper on Korean consultation calls before building B or C | Missing evidence | – | – | – | open |
| **FS-2** | Look at the list "Not found" before searching again for the same evidence | Missing evidence | – | – | – | open |
| **TA-4** | Always send compressed sound (Opus) | Gaps on weak networks | Dev recordings to Opus and back, then the benchmark | Word errors at most 0.2 points higher | half a day, then 3–4 days; needs GPU | open; first see whether real phones have gaps |
| **CM-8** | Count worker restarts and reconnects per hour in your logs | Decides C1.1, C8.4, C8.9, C14.3, C14.5 | Count them in the logs | Your logs show under one drop per hour: then do only 15.1 (order of work, step 3) | 1 hour | open; C1.1 is built since (ledger 245, 246) |
| **EVAL-15** | Screen on few conversations, confirm on fresh ones | 14 to .2 false accepts per 40 ideas in simulation; needs more recordings | – | – | – | later |
| **EVAL-16** | Lines whose meaning arrives within 4 s as the main score | Quality at a deadline is already scored; planted facts and playback times are missing | – | – | – | later |
| **EVAL-17** | Replace one stage at a time with the truth | Seq 56 did part of it; a full ladder shows which stage loses what | – | – | – | later |
| **EVAL-29** | More meetings: rest of ES2011, NOTSOFAR, DiPCo | Needed before judging overlap work; an earlier download failed | – | – | – | later |
| **EVAL-31** | Newer real-world speech set (GigaSpeechBench) | One recognizer went from 4.5 to 12.9% Korean error on it | – | – | – | later |
| **EVAL-32** | Record dinner-style talk with close microphones as truth | The only true match for your use; about 11–12 days for the full plan | – | – | about 11–12 days for the full plan | later |
| **EVAL-33** | Front-end comparison table: noise, level, distance, echo | The first slice takes a day; fold it into the microphone check | – | – | – | later |
| **EVAL-34** | Mix your own dev lines into controlled overlaps | For finding faults, never for claiming gains | – | – | – | later |
| **EVAL-35** | Synthetic voices as test speech | Ranks systems well, but is 6–10 points too easy | – | – | – | later |
| **EVAL-40** | Test how much delay people accept | Same output at +0, +.5, +1 s; no study found | – | – | – | later |
| **EVAL-41** | Two-person tests counting facts understood | 8–10 pairs per release; 4–5 days | – | – | 4–5 days | later |
| **EVAL-49** | Simulated users | Never checked against real people; text only | – | – | – | later |
| **EVAL-54** | Find why local beats vela on dev but loses on scenes 3–4 | +.043 on dev, -.032 held out; only fresh recordings can tell | – | – | – | later |
| **EVAL-57** | Show chrF beside COMET; avoid BLEU for Korean | Catches garbage that COMET forgives | – | – | – | later |
| **IMP-7** | Automatic search over thresholds (Optuna) | Needs the cached replay first; at most about six settings | – | – | – | later |
| **IMP-10** | Block ideas that repeat a clear failure | One loop re-tried a banned setting six times | – | – | – | later |
| **IMP-12** | Update or drop the per-experiment HTML reports | Index last changed on 12-22; decide which rule is real | – | – | – | later |
| **IMP-13** | Break the scorer on purpose each week | Half a day to build; finds silent faults | – | – | Half a day to build | later |
| **IMP-14** | Stop after five failed tries in one stage | Gives most of a critic's benefit for free | – | – | – | later |
| **IMP-15** | Reserve final-test cost before starting | The old loop discarded final results twice | – | – | – | later |
| **IMP-17** | Test several unrelated changes together, then separate them | Saves about half the confirmation runs | – | – | – | later |
| **IMP-18** | Group failures automatically | Fixed tags are better until there are 1,000 failures | – | – | – | later |
| **IMP-20** | Run automatic tests on GitHub | Never run so far; pushing is not allowed now | – | – | – | later |
| **IMP-30** | Plant marker sentences in the sealed set | Shows if sealed text leaks into the agent's notes | – | – | – | later |
| **IMP-31** | Split effort: worst stage, worst failure, free exploration | 60/25/15% proposed; a rule of thumb | – | – | – | later |

#### Mixed, from the two research reports (23)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **NS-7** | Better evaluation | Key-fact questions are still missing | – | – | – | do |
| **NS-24** | Paper: a test set of 10–12 scenes | Also fixes the biggest weakness of the loop | – | – | – | do |
| **RN-12, LANG-6** | Pass the language for clips under 4 s | The recognizer's maker advises it when the language is known; The card reports +.90 points under 3 s; check what your engine sends | – | – | – | do |
| **RN-20** | Measure how often shown text changes | Free from logs; needed if grey text stays | – | – | – | do |
| **NS-21** | Ask "Did you mean…?" | On screen, at most once per two minutes, for names only | – | – | On screen, at most once per two minutes, for names only | test first |
| **RN-5, TIME-25** | Agreement counted in seconds, not matches | Lets decodes run at better moments without weaker evidence; Delay; The one untested variant of fast steps; try once on saved audio | – | – | – | test first |
| **RN-6** | Text end-of-sentence detector | Not stated | – | – | – | test first |
| **RN-8** | State flag for drafts | Ask for one marker; the unfinished-draft prompt cost 200 ms | – | – | – | test first |
| **RN-22** | Synthesize drafts early | Saves voice start time only. Play after release | – | – | – | test first |
| **NS-11** | Check words against sound timing | The timing heads make it cheap | – | – | – | check: change 9 closed |
| **NS-12** | Names matched by sound | It becomes the finder; audio decides | – | – | – | check: change 6 closed |
| **NS-19** | A "rough early ear" from encoder layer 8 of 48 | Use it to time decodes, not to write text | – | – | – | check: change 21 rejected (229) |
| **NS-20** | Two lengths per translation | The spoken-line lane | – | – | – | check: change 2 closed |
| **RN-15** | Extract a speaker only during overlap | Merged as separation; gate it | – | – | – | check: change 14 rejected (230) |
| **RN-21** | Backlog-driven speed of 1.0, 1.1 or 1.2× | Inside the queue planner | – | – | – | check: change 2 closed |
| **NS-18** | Hold numbers, negation and names longer | Hard rule, whatever the score says | – | – | – | not tested |
| **NS-22** | Guess the ending but never show it | Used only to test whether a piece is safe | – | – | – | not tested |
| **NS-8** | Speaker change as evidence | Use as a release hint, never a cut | – | – | – | later |
| **NS-15** | R2T2 swap test | It reports 6.8–7.5% Korean error; waiting is not the main loss | – | – | – | later |
| **NS-23** | Paper: a confirmation study | Your nine rejected variants are the data | – | – | – | later |
| **NS-25** | Paper: quality at a deadline | Pairs well with SEG without labels | – | – | – | later |
| **RN-2** | Faster ticks only while a sentence waits | The note hoped for .6–.75 s. Later tests suggest 80 ms or less | – | – | – | later |
| **RN-14** | Hallucination check on decoder states | F1 56–66 against 23.6 in English. Try the audio check first, it is simpler | – | – | – | later |

#### The commit helper made of code (F19, last step) (23)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **F19-v2** | Three separate answers instead of one score | 10.3% against 11.2% wrong in the simulation | – | – | – | do, inside the module |
| **F19-v3** | Search without a model before any model call | Free, and it shows whether the inputs hold anything new | – | – | – | do, inside the module |
| **F19-v4** | Script loop with one call per round | About 200 times fewer tokens | – | – | – | do, inside the module |
| **F19-v1** | Helper as a brake on early releases | Small, removable, can’t release anything by itself | – | – | – | test first, as the last step |
| **F19-v5** | Word types instead of the exception list | Could replace most of 57 entries | – | – | – | test first |
| **F19-e** | Drift check: run 30 minutes of saved audio once for real with the helper on | Stale replay | The run itself | 95 of 100 decisions match, otherwise stop | part of 1.5 days; needs GPU | open |
| **F19-f** | Use AMI meetings as English data, 100 hours | Test data | – | About a third is natural talk | – | open |
| **F19-h** | Keep the 8 YouTube excerpts of v3 out of anything that ships | Licences | – | 4 are cleared for internal research only | – | open; a rule to keep |
| **F19-i** | One shared brake for A's hold, B's risk score, a later SEG token and the helper; three answers instead of one score | Signals outvote each other | – | The 0.8 s pause and the finished sentence can't be stopped | – | open |
| **F19-j** | Removal test when the helper is added: delete folder and setting | Hidden changes | – | Output identical, letter by letter | – | open |
| **F19-s1** | Wait for the counts in tab 16 and the test of combination A | Code helper, step 1 | Go on if: At least 30 wrong early releases of any kind are left in the saved recordings | Otherwise: Stop. Nothing to win, or nothing to learn from | None | open |
| **F19-s2** | Save every decision with its inputs, drafts included | Code helper, step 2 | Go on if: The output is unchanged | Otherwise: Repair | 1 day | open |
| **F19-s3** | Replay and drift check | Code helper, step 3 | Go on if: 95 of 100 decisions match | Otherwise: Stop | 1.5 days | open |
| **F19-s5** | Round zero, no model | Code helper, step 5 | Go on if: It beats A’s list on recordings left out | Otherwise: Stop, keep A | 0.5 day | open |
| **F19-s6** | Learning rounds with the limits above | Code helper, step 6 | Go on if: New rules were kept | Otherwise: Stop, keep round zero | 0.5–1 day | open |
| **F19-s7** | Open the hidden part once | Code helper, step 7 | Go on if: Wrong releases fall by a third, and at most 1 in 20 good ones is held | Otherwise: Remove the module | 1 hour | open |
| **F19-s8** | `log` in real use | Code helper, step 8 | Go on if: Its votes match the replay | Otherwise: Stay in `log` | A few talks | open |
| **F19-s9** | `brake` | Code helper, step 9 | Go on if: No more delay than 0.05 s on average | Otherwise: Back to `log` | 0.5 day | open |
| **F19-s10** | `go`, a separate decision | Code helper, step 10 | Go on if: With a fresh hidden part: at most 1 wrong in 300 releases, which shows a true error under 2% | Otherwise: Stay a brake | After about 1,500 cases | open |
| **F19-v6** | Helper that releases early | Needs about 1,500 cases | – | – | – | later |
| **F19-v7** | Helper reads a SEG token or a latent score | Useful as inputs once they exist. Both answer “settled”, so one of them is enough | – | – | – | later; the latent score is rejected (ledger 221) |
| **F19-v8** | Pitch and last syllable | Weak in your own test | – | – | – | later |
| **F19-v9** | Same method for the translator check and the music judge | Try it there if it works here | – | – | – | later |

### 7.3 Needs the user, other people, a phone or other hardware

#### Decisions and questions for the user (22)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **A-D1, PROD-1** | Decision: does translated voice count as the product | Order of work; Captions only would drop change #2 to tenth and echo to last | – | If captions are enough, voice work drops | needs user | open |
| **A-D2** | Decision: may finished lines be corrected in saved notes and unplayed voice | Wrong lines | Confirm 39 to 14 with people | – | needs user | open |
| **A-D3** | Decision: may the system remember names after a room closes | Privacy | – | – | needs user | open |
| **A-D4, PROD-20** | Decision: accept about .002 more word error for speed | Delay; Today's sets cannot see that loss; repair references first | – | Would buy perhaps 0.05–0.15 s | needs user | open |
| **A-D5** | Decision: is a 24 GB card allowed | 6 GB limit | – | – | needs user | open |
| **A-D6** | Decision: is training on noisy audio acceptable as last resort | Noise | – | – | needs user | open |
| **A-D7** | Decision: who can rate Korean and English blind | Judging | Two raters, three hours each | – | needs user, people | open |
| **A-D8** | Decision: does the $5 API cap stay | Money | – | – | $3.19 spent when written; needs user, money | open |
| **F0-d2** | Decision: how the next visitors take part (one table, each from their own place, or both) | – | – | Decides how early step 10 comes | needs user | open |
| **F0-d3** | Decision: may a visitor's phone listen by default, or choose "Speak and read" / "Only read" | Rooms, consent | – | – | needs user | partly overtaken: guests now join without a microphone (commit bfc81d53) |
| **F0-d4** | Decision: who may change the languages in a room | – | – | – | needs user | open |
| **F0-d5** | Decision: which voice for demos (steady stock voice, or cloning) | Problem 2 | – | – | needs user | open; cloning is no longer in the code, so a yes would mean building it again |
| **F0-d6** | Decision: may the app ask "How many people?" at the start | Problem 1 | – | – | needs user | open |
| **F0-d7** | Decision: say "not clear" or stay silent after an unheard short reply | Problem 4 | – | – | needs user | open |
| **F0-d8** | Decision: may the app fold away lines that sound like lyrics | – | – | – | needs user | open |
| **F0-d9** | Decision: is the local translator used every day (then combination E comes before A) | Order of the combinations | – | – | needs user | yours: without a key it works but is clearly weaker (267) |
| **F0-q1** | Question: was the voice heard from a laptop speaker, earphones or a call | Problems 1, 2, 7 | Ask | – | needs teammates | open |
| **F0-q2** | Question: what kind of wrong language was seen (foreign letters, the wrong one of the two, or the wrong direction) | Problem 5 | Ask | – | needs teammates | open |
| **F0-q3** | Question: was the late part the text or the voice | Problem 6 | Ask | – | needs teammates | open |
| **CD-1** | Decision: who starts when? The source suggests 16.18 and the one-hour faults now, and kernels only after the running experiments | Order of work | – | – | needs user | open: needs the user |
| **CD-2** | Decision: is the local translator, Hy-MT2, used in daily talks? | Decides C12.10, C12.12 and the other ideas for the local translator | – | – | needs user | open: needs the user; it is the fallback in the one live setup (ledger 240) |
| **CD-3** | Decision: will people outside the team use it soon? | Decides C14.2, C14.6, C15.3, C15.4, C15.5 | – | – | needs user | open: needs the user |

#### Phones: faults in our own code that only a real device can confirm as repaired (10)
The code can be written here; the web ones (C1.2, C1.11, C3.11) can be tried in Chrome.

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C1.2** | Repair the web app’s microphone conversion from 48 to 16 kHz | Tidiness of the web app’s sound, no word gain expected | Play a 10 kHz tone into the web app and look for 6 kHz in the received sound. | For words, reduce 100 recordings both ways and compare: under 0.1 point of difference means it is only tidiness. | 2 hours | Do; fault confirmed (mobile/modules/stity-audio/src/StityAudioModule.web.ts:25): samples are only averaged |
| **C1.3** | Pin the iPhone’s own microphone, as Android already does | Accuracy of the partner’s speech | Ten minutes decide it: iPhone with AirPods, partner 1 m away, print the input name. | – | half a day; needs phone | Do; fault confirmed: mobile/modules/stity-audio/ios/AudioSessionController.swift never sets a preferred input; Android does |
| **C1.4** | Connect the voice first on the iPhone, and try ten times to start the sound | Reliability | Compare the recorded quality both ways. Then make 20 calls or Siri interruptions and count the recoveries. | – | half a day to 1 day | Do; open: the engine is stopped and started at the first voice (mobile/modules/stity-audio/ios/AudioCapture.swift:57) and a restart is tried once (:117) |
| **C1.5** | Let Android itself say when the microphone is muted, and when it is over | Reliability | Start STiTy, then a voice recorder on the same phone, and look at what the server receives. | – | half a day; needs phone | Do; partly covered: the app says the microphone is silent after 5 s of exact zeros (ledger 232); no Android recording callback in the code |
| **C1.6** | Rebuild the iPhone’s sound after the system’s audio service restarts | Reliability | On the iPhone open Settings, Developer, “Reset Media Services” during a conversation (menu name from memory). | If STiTy recovers today, drop it. | half a day, plus an iPhone; needs phone | Do; fault confirmed: nothing in mobile/modules/stity-audio/ios listens for the reset of the media services |
| **C1.11** | Choose the living channel of a two-channel microphone | Reliability with external microphones | print `input.length` with your devices, once with the processing off. | If it is always 1, skip this. | 2 hours | Do, together with change 4 of document 1; fault confirmed (mobile/modules/stity-audio/src/StityAudioModule.web.ts:22): only the first channel is read; change 4 browser part is merged (ledger 210) |
| **C3.1** | Clean the window twice: an echo canceller that is allowed to look ahead | Accuracy while our voice plays | Run one and two Speex passes over your 40-line echo set and decode with Cohere. | Keep two passes only if they save at least 20% of the lost lines. | half a day to test, 3 to 4 days to build | Test first; open; change 8 is the echo test on real phones |
| **C3.2** | Switch the iPhone’s voice processing off and on without stopping the microphone | Accuracy on the iPhone | Put the phone on a table, record 2 minutes with the flag flipping every 10 s, and look for clicks, gaps and level jumps. | – | 1 day plus a device test; needs phone | Test first; open: voice processing is only ever switched on (mobile/modules/stity-audio/ios/AudioCapture.swift) |
| **C3.11** | Ask the browser by name to remove our own voice | Reliability of the web app | Print `getSettings().echoCancellation` in the browsers you use, before and after. | If the answer is already `'all'`, there is nothing to do. | 1 hour for the request, half a day for the check | Do the print today; open: the web asks for echoCancellation true, not by name (mobile/modules/stity-audio/src/StityAudioModule.web.ts:135) |
| **C4.10** | A voice gate that opens backwards, and low enough for quiet people | Accuracy, reliability | Log one session on a real phone. | If normal voices are not muted, leave the limit. | 1 day; needs phone | Do the log and the lower limit, test the queue; open: the limit is still .065 (mobile/src/services/audio/speech-energy.ts:3); a blanked start is repaired another way (ledger 232) |

#### Privacy and safety of data (5)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C14.2** | Lock the sound before it enters the tunnel, with the key in the QR code | Privacy | To check the problem, run a logging proxy on your own machine where Cloudflare sits and hold one conversation with yourselves. | If Korean text or playable sound is visible, the problem is real. | 3 days | Do; open: no locking of the sound in mobile or server; the tunnel is used (scripts/server/install-cloudflared.sh) |
| **C14.6** | Meeting notes need a secret, not an id that the whole room knows | Privacy | Write one server test with two participants in which a request without the right token must get 404. | If that test already passes, your newer code has the fix. | 1 hour | Do; fault confirmed (server/app/api/v1/endpoints/conversation.py:100): the notes ask only for room code and participant id; notes are switched on today |
| **C15.3** | Seal each recording with its own key, and delete it by deleting the key | Privacy | First check if the laptop’s disk is already encrypted. | Then a stolen laptop is covered, and only “delete for good” is left as a reason. | 1.5 days | Later, but before you record anyone outside the team; open: no encryption of recordings in server/app/services/recording.py; recording is off unless allowed |
| **C15.4** | Old recordings and logs delete themselves | Privacy, disk space | Look at the age of the oldest file in that folder. | If nothing is old, somebody is already cleaning up by hand. | half a day | Do; fault confirmed: nothing in server/app deletes old recordings or logs |
| **C15.5** | One filter in front of every log, with nicknames instead of stars | Privacy | Search one week of logs for Hangul and for room codes. | If you find none, you don’t need this. | half a day | Do; open: no filter in front of the logs found |

#### Tests with people (plan FT of the field document) (15)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **FT-1** | Early text: One person says 20 long sentences, each with a full stop and a 1 s pause | – | – | Tells: Blank or cut rows: the missing-translation fault is there | 10 min; needs people, phone | open; the fault behind it is fixed in the app (ledger 220) |
| **FT-2** | One voice: One person talks in Korean only | – | – | Tells: More than one label: false speakers without any turn changes | 2 min; needs people, phone | open |
| **FT-3** | One voice, many moods: Same person: normal, laughing, loud, 2 m away, then English | – | – | Tells: Shows which change creates a new label | 4 min; needs people, phone | open |
| **FT-4** | Three people, quick turns: The same script with voice off, loudspeaker, earphones | – | – | Tells: More labels only on the loudspeaker: STiTy hears itself. Equal in all three: turn changes | 2 min × 3; needs people, phone | open |
| **FT-5** | Voice identity: Two men and a woman, including replies of 1 to 2 s, such as "네, 좋아요", after long sentences | – | – | Tells: Two voices in one line, a man in a female voice, or a clone that drops out | 5 min; needs people, phone | open |
| **FT-6** | Sounds: Laugh, cough, chair, keyboard, cup, and two minutes of silence | – | – | Tells: Any text is invented | 10 min; needs people, phone | open |
| **FT-7** | Short replies: 40 × 네, 응, 아니요, yes, no, okay, half of them after a question | – | – | Tells: How many are wrong, missing or marked | 5 min; needs people, phone | open |
| **FT-8** | Two languages: Korean with English words, fast answers in the other language | – | – | Tells: Foreign letters, Korean and English mixed up, or a mixed line translated the wrong way: three different repairs | 5 min; needs people, phone | open |
| **FT-9** | Loudspeaker demo: Once talking freely, once stopping after two sentences | – | – | Tells: How much of the voice listeners understood | 5 min; needs people, phone | open |
| **FT-10** | Talk button: Hold to talk, release in mid-sentence, wait 5 s, press again. 10 times | – | – | Tells: Line closes only after the next press: the fault in tab 12 | 5 min; needs people, phone | open |
| **FT-11** | Shared room: Three phones at one table, one person speaks. Then the same with one phone | – | – | Tells: Worse with three: the averaging in tab 9 | 10 min; needs people, phone | open |
| **FT-12** | Host phone: Lock the host’s phone during a talk | – | – | Tells: Everyone is thrown out: tab 9 | 2 min; needs people, phone | open |
| **FT-13** | Change of languages: Switch my language and the other one while someone speaks, 10 times | – | – | Tells: A line that never appears on that phone: tab 10 | 5 min; needs people, phone | open |
| **FT-14** | Song: One song alone, then while two people talk. Phone at 10 cm and at 1 m | – | – | Tells: Lyric words per minute, and how much distance helps: tab 11 | 15 min; needs people, phone | open |
| **FT-15** | Interruption: Two people read a dialogue and cut each other off at marked words | – | – | Tells: What is written for the cut word: tab 12 | 10 min; needs people, phone | open |

#### Everything else that names people, a phone, recordings or money (104)
Some need the person only for the last check; the "needs" words come from the ideas file.

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **A-X7, IMP-21** | Archive unconnected modules: intonation, risk policy, old echo fusion | Dead code; Intonation, risk rule, old echo fusion. Quiet leveling is now used in alpha, so test that one first | – | – | – | open; B wants the risk score as a brake in F17-B |
| **4, MIC-1, MIC-2** | Microphone-path check on phones | T1, T4 in noise: hidden noise removal by phone or browser; Your lab: denoised audio doubled the error, .243 to .489. Clean bench files would never show this; The likely fix if the check finds it on. Same minute recorded both ways decides | Record the same minute on an Android phone and an iPhone, call-mode and plain microphone, next to a computer playing the conversation | Wrong if both recordings score the same | 1 day, two phones; needs phone | partly done: browser part merged, see idea_results/04_microphone_path.md (ledger 210); phones not measured |
| **8, ECHO-1, ECHO-2, FE-04** | Echo: switch on the built check, then a gentle canceller and lowering the voice | Echo, invented text while the voice plays; At equal loudness, 17 to about 7 of 40 lines lost (estimate). Backlog 4; Alone, about 17 to 12 of 40 lines lost (estimate). Check first what today's unfinished echo branch already does; Front end; Switch the built check on and wait for your SC-5 result | Measure the real echo on a laptop and two phones | Wrong if the phone already leaves echo at -10 dB, or double-talk errors fall by less than 20% | 4.5 days; 16 ms; no GPU memory; needs phone | partly done: the check is on in the alpha profile (drop_echo, ledger 170, 196); measuring and canceller open. Conflict C1 on lowering the voice |
| **A-S3, ECHO-4** | Measure the real echo level on a laptop and two phones | Echo; Decides whether the canceller saves about 10 lines of 40 or only 1 | The measurement | See change 8 | 1 day; needs phone | open |
| **A-U2** | Measure or switch off quiet leveling (seq 149) | Live but unmeasured | Repeat on real quiet recordings | – | part of 1.5 days; needs recordings | tested: near miss, switched off in alpha 4 (ledger 211); repeat on real quiet recordings is open |
| **A-G2, IMP-2** | Keep the scorer and sealed audio out of the agent's reach | Scorer tampering; About half of agent runs tampered with an editable scorer in one study | – | – | needs user | open |
| **A-R1, EVAL-7, EVAL-8** | Record 30–60 sealed minutes with new speakers and scenes, write key-fact questions, then a blind human comparison | Small gains can't be trusted; 30 minutes show about .015 COMET, 60 minutes about .010; 85 decided pairs show a 65:35 preference | 85 decided pairs detect 65:35, 194 detect 60:40 | 30 minutes can show about .015 COMET, 60 about .010 | not counted in the 70 days; needs people, consent, people | open |
| **DS-04** | Failure tagger checked against 100 human labels | Test data and logs; Without human labels the tagger's errors are invisible. About a day for two bilinguals | – | – | needs people | do |
| **HI-07, MT-23** | Short spoken correction for critical errors | Voice backlog and delay; Needs a reliable alarm, then a listener test; Not built; only a tracker for speakers' own corrections exists. A false correction is worse than silence | – | – | needs people | later |
| **RF-03** | Test correction phrasing with listeners | Repair of spoken errors; Only if HI-07 goes ahead | – | – | needs people | later |
| **CX-05** | Names and relationship set at start | Context and names; Typed names are the purest evidence. Ask when a phone joins | – | – | needs phone | check: change 6 closed |
| **RN-19** | Half-duplex voice | Fallback for phones where cancelling fails | – | – | needs phone | later |
| **COM-42** | Let listeners tap bad cuts | Real labels, but very few of them | – | – | needs people | later |
| **MEMT-17** | Never store phone numbers, addresses, ID, health or money details | One of your test recordings contains a phone number read aloud | – | – | needs phone | do |
| **MEMT-38** | Speak a correction when an entry proves wrong | Needs a test with listeners first | – | – | needs people | later |
| **MEMT-43** | Share terms seen in three or more rooms, after a human check | Needs real users and their consent | – | – | needs people, consent | later |
| **MEMT-46** | Use the phone's location | Would help with station and place names; needs permission | – | – | needs phone | later |
| **MIC-4** | Use recognition mode with a headset, call mode only on loudspeaker | Worth 0 to 3 points of word error, depending on the phone | – | – | needs phone | test first |
| **MIC-5** | Tell iPhone users not to choose Voice Isolation | It may remove the second person. This is an inference, not measured | – | – | needs phone | test first |
| **MIC-35, GPU-18** | Send 20 ms audio pieces from the phone | Check the app first; the bench sends 200 ms pieces. At most about 90 ms; Some decodes may wait up to 100 ms for a piece (estimate). Check what the app sends first | – | – | needs phone | test first |
| **ECHO-5** | Tiny linear-only canceller (2.7 thousand parameters) | Least damage to speech; right if the phone already cancels part of it | – | – | needs phone | test first |
| **ECHO-23** | Three-second echo test on first use and after audio changes | Picks normal or listen-after mode per phone; wait for the echo measurement | – | – | needs phone | later |
| **ECHO-25** | Check that the phone's echo code is really in the app | In September the patch could be silently missing; the iPhone code was never compiled | – | – | needs phone | test first |
| **TURN-20** | Separate start and stop thresholds for speech | Used in one Korean–English phone system; no gain shown for your setup | – | – | needs phone | later |
| **LANG-31** | If speech is already in the listener's language, show only | Avoids translating back; no counted failure yet | – | – | needs people | later |
| **LANG-37** | With three languages, translate for every listener | Only when three languages share a table | – | – | needs people | later |
| **SPK-8** | Three-second "say hello" at the start | Most certain fix for regular users; needs consent | – | – | needs consent | later |
| **OVL-29** | During short overlaps, keep the main speaker and do not cut | 73% of sampled phone overlaps involve short agreement words | – | – | needs phone | later |
| **OVL-32** | Measure how much real users overlap | 3.8% of time on phones; about 20% of table words | – | – | needs phone | do |
| **VOICE-8** | Mark skipped lines on screen | Today the listener never knows | – | – | needs people | check: change 2 closed |
| **VOICE-31** | Arabic voices (Habibi, Piper Jordanian, phone voice) | Only if Arabic returns | – | – | needs phone | later |
| **VOICE-35** | Clone only with consent and a sure speaker label | Up to 14% of lines could otherwise use the wrong person's voice | – | – | needs consent | later |
| **VOICE-53** | Hidden mark inside generated audio | Notice and consent first; needed if audio is saved | – | – | needs consent | later |
| **VOICE-57** | Phone's stock voice as a backup when audio is late | Needs the voice on by default first | – | – | needs phone | later |
| **S2S-4** | Commercial systems as a yardstick (Qwen, GPT, Gemini) | About $20 per 10 hours against your $5 cap; consented test clips only | – | – | About $20 per 10 hours against your $5 cap; needs consent | later |
| **SERVE-35** | Voice detection, echo and audio buffer on the phone | Saves upload time; 1–2 days | – | – | 1–2 days; needs phone | later |
| **EVAL-30** | Korean phone conversations (MagicHub) | 5.2 hours, one channel, overlap tags; research use only | – | – | 5.2 hours, one channel, overlap tags; needs phone | test first |
| **EVAL-39** | Measure delay at the listener with a third recorder | Server logs missed 9–22% of real waiting elsewhere | – | – | needs people | later |
| **EVAL-58** | Ask listeners: clone, or distinct stock voices? | No study compares them; decides whether cloning is worth the work | – | – | needs people | later |
| **IMP-19** | Replay yesterday's sessions overnight | Needs consent and short storage | – | – | needs consent | later |
| **PROD-17** | Test on real phones, including iPhone | IPhone code was never compiled; loudspeaker echo is unproven | – | – | needs phone | do |
| **PROD-18** | Written consent for test recordings | Needed for sealed recordings; cloning as a separate tick | – | – | needs consent | do |
| **PROD-21** | Two phones, one per person | Separates voices by design; the September server had it, the app did not | – | – | needs phone | later |
| **F1-a** | Log one row per voice sample; run one script with voice off, loudspeaker, earphones | Too many speakers | The same script three ways | Table of causes in the chapter | 2 h for the log, 1 h for the runs; needs teammates | partly covered: every sample and decision was logged for the replay (ledger 223); the three runs are not done |
| **F1-c** | Three states: unsure, candidate, confirmed; a number only after two clean samples that agree | Too many speakers | Simulation in the chapter; then 20 recordings per case | One person: one label in 19 of 20. Three people: three labels in 14 of 20, never over four. Noise: none | 2–3 days (step 9); needs teammates | partly tested: "new speaker only after 2 samples" lost 5 lines, 3 samples 35 (ledger 223). Without the cut, the length rule or the states |
| **F1-h** | Headcount from the user: stronger proof above it (three samples, 6 s) | Too many speakers | – | Three people with a headcount: 18 of 20 right | needs user | open |
| **F2-e** | Doubt uses the nearest known person's voice or one neutral voice, never the female default | Man becomes woman | FT-5 | Same as F2-d | 1–2 days for the group (step 6); needs user for the choice of voice | open, needs your choice of a neutral voice |
| **F2-j** | Optional voice registration: a greeting of 8 to 10 s | Poor sample, unknown headcount | – | – | needs user | open |
| **F2-l** | Blind test: steady stock voice against the clone | Is cloning worth it | Blind listening | If the stock voice wins, make it the default | needs people | open; cloning is no longer in the code |
| **F4-k** | Unsure reply right after a question: show "Short answer, not clear" | Lost answers | FT-7 | After a question at most 2% of real answers vanish without a sign | 1–2 days for the first version; needs user | open |
| **F6-a** | Ask text or voice; film one 10 s sentence; log the longest time nothing changes on screen | Feels late | The film | First Korean word at about 0.8 s; the screen changes every 1.2 s in 95% of cases | needs teammates | measured without people: the screen changes within 1.2 s in 99.8% of cases (ledger 267); the question to testers stays |
| **F6-d** | Draft translation in grey ending in "…", up to the first English verb until the clause is complete | Feels late, opposite drafts | F6-f | Draft contradicts the final on a number, "not" or question in under 5% of lines | 2 days with F8 marks (step 14); needs people | open; released early pieces are shown since ledger 220, unreleased drafts not checked |
| **F6-f** | Display test: same clips with and without the grey draft | Feels late | 20 people | 15 of 20 on one side; translation quality and delay unchanged | needs people | open |
| **F7-a** | Three output modes chosen at the start: loudspeaker demo, earphones, text first | Voice is buried | FT-9 | 95% of the voice plays while nobody speaks; 85% of facts right; at most 2 of 40 lines lost | 0.5 day for the key, then 2–3 days; needs phone | open |
| **F7-e** | Prove on real devices that our own voice doesn't count as someone talking | Echo | One minute of our voice with nobody speaking | No new lines | needs phone | open |
| **F7-g** | Demo setup without code: headset microphone, separate loudspeaker, hand sign, worst seat | Voice is buried | Sit in the worst seat | The voice is about 10 dB above the speaker there | No code; needs user, equipment | open |
| **F9-i, FI-R6** | Remote person: the phone is the speaker's name | Too many speakers; The data is already sent | Three phones, three people | Right name on 85% of 100 lines | part of F9-a; needs phone | open; the app now marks lines this phone heard best as mine (commit 4dbbde1e) |
| **F9-j, FI-R13** | Table: loudness pattern over all phones as a speaker clue | Too many speakers; 74 to 98% in simulation; real movement unknown | Three phones, three people | Same as F9-i | part of F9-a; needs phone | open |
| **F9-k** | Two votes, voice print and phone; learn only when they agree | Too many speakers | Same | Same as F9-i | part of F9-a; needs phone | open |
| **F9-l, FI-R3** | Join as "Speak and read" or "Only read" | Silent phones weaken the speaker; Removes a phone from the problem | – | – | needs phone | partly done: a visitor joins without a microphone (commit bfc81d53); the host sees them as "microphone on" (live_talk_interface.md) |
| **F9-m** | Before a microphone opens say what happens to the speech, in the visitor's language | Consent | – | – | needs user | open |
| **F9-o** | Ask "Still there?" after 10 silent minutes, then close the microphone; check the Korean law | Consent | – | – | needs user | open |
| **F9-t, FI-R18** | Speaking aloud: one phone per group, the others ignored meanwhile plus 300 ms | Echo in rooms; Earphones first | – | – | needs phone | open |
| **F9-u, FI-R11** | First version of grouping: ask "Are you in the same room?" | Mixed rooms; Simple first version; people may ignore it | – | – | needs phone | open; phones are now grouped by loudness automatically (269) |
| **F11-c, FI-M2** | Offer hold to talk when it is loud | Buried voice and lyrics; Solves buried speech and lyrics together | – | – | needs phone | open; needs the button fix first |
| **F11-d, FI-M3** | Honest messages by the rise over the music: closer, hold the button, too loud | Buried voice; 30 to 10 cm is worth 9.5 dB; no model matches that | F11-g | – | needs phone | open; a loudness hint is live (ledger 218), this meter is not |
| **F11-g** | Distance test: loudspeaker at normal level, talker at 10, 30 and 100 cm | Buried voice | – | – | One evening; needs phone, teammates | open |
| **F11-j, FI-M7** | Test speech in music with the phone's noise suppression on and off | Buried voice; Its effect on speech in music is unknown | On and off | – | needs phone | open; the web app already has it off (ledger 210), not tested in music |
| **F11-k** | Record team members singing, with consent | Test data | – | – | needs teammates | open |
| **F12-h, FI-W9** | Link a proven restart to the broken line; drop its voice if not yet spoken | Interruptions; Honest; may make the screen nervous | FT-15 | – | needs teammates | open |
| **F13-f, FI-T7** | One "possibly misheard" line, final cloud lines only | Misheard facts; Small gain expected | Final lines with a doubtful name, number, verb or "not" | – | needs money | open |
| **F13-h, FI-T4** | Ask the cloud translator for its probabilities, log only | No doubt signal; Check each reply | Check every reply | – | needs money | open |
| **F14-a, FI-S1** | Trap: a Bluetooth headset connects later and the sound mode stays wrong | Devices; Large harm, small changes | Connect a headset during a talk | – | needs phone | open |
| **F15-d, FI-O14** | Case recorder: save the state of an odd line; three of a kind become a test | Surprises nobody listed; Turns each surprise into a test | – | – | part of step 12; needs consent | open |
| **F15-e** | Run the 12 fault tests, plus a room with one slow phone and a language added in mid-line | Crashes and silent loss | The tests themselves | Nothing crashes, every spoken line on screen, silence gives no text, broken microphone within 3 s, clean speech identical | needs phone, GPU | open |
| **F15-f, FI-S7** | 33 mixed test cases that cover every pair of conditions | Wide range; Same effort as testing one by one | The first 12 cover 74% of pairs | Same as F15-e | needs real speech | open |
| **F17-C** | Name boost + unboosted check + a reason to be in the room | Names | Replay the 11 edits of seq 190, then new recordings with 26 edits | At most 1 harmful edit in 5 | +2 days on change 6; needs new recordings | open; change 6 was not built, too few names go wrong (ledger 207, 217) |
| **F17-s1** | Local and cloud translator agree in meaning, only at a closed clause | Delay, hybrid | Log it in the hybrid profile | – | needs GPU, money | open |
| **F17-s4** | Re-translated lines only for voice not yet played, notes, English to Korean | Wrong lines | – | – | needs user | open |
| **F19-a** | Commit helper made of code: three answers, brake first, in its own folder | Wrong early releases | Steps F19-s1 to F19-s10 | Removing the folder leaves the text unchanged; 30 rounds, 500,000 tokens or $5 stop it | 5–6 days with exits; needs money, people | open, last step; the latent score it was to read is rejected (ledger 221) |
| **F19-b** | Korean analyser (Kiwi) for word types in place of the 57 exceptions | Clause cut list | CPU time and agreement with the list | – | needs user (an install) | open |
| **F19-c** | New recordings by the team, 2–3 hours, with a written yes | Test data | – | – | 2–3 hours of talk; needs teammates, consent | open |
| **F19-d** | Korean free conversation on AI Hub, about 4,000 hours | Test data | Ask there about use in a product | Only Korean nationals can apply | needs user, teammates | open |
| **F4-m** | Listen to the "바" line once: a real false start or an invention | – | Listen once | Build no rule that deletes single syllables | needs a recording of that line | open; no recording of that session was found |
| **F7-i** | If someone talks over the voice: under 0.7 s carry on, longer finish the phrase, fade and keep the rest as text; after 8 s text only, marked | Voice is buried | FT-9 | Same as F7-a | part of F7-c; needs phone | open |
| **F17-B2** | Hold open lines up to 1.2 s: changes the pause, so it needs its own decision | Cut-off sentences | Part of F17-B | in the test | part of F17-B; needs user | open; counted and not built in ledger 219 |
| **F19-g** | Ask two or three podcast makers for files instead of crawling YouTube; YODAS v3 only after legal advice | Test data | – | – | needs user | open |
| **F19-s4** | Mark 300 early releases. Split them by recording: two thirds visible, one third hidden | Code helper, step 4 | Go on if: Two people agree on 90 of 100 | Otherwise: Write a clearer marking rule | 2–3 hours; needs people | open |
| **TA-2** | Keep the sound of a connection gap and send it afterwards, instead of a recognizer on the phone | Lost sentences | A try on a real phone, and a rule for shared rooms | No word lost up to 20 s | needs phone | done for a phone used alone (ledger 245, 246); shared rooms open |
| **C1.10** | Count the microphone sound that never arrived | Reliability, tests | Run one hour on each test phone with the app under load. | If all stay at 0, drop it. | 1 day; needs phone | Do for web and Android; open: no count of lost microphone sound found |
| **C3.4** | Notice earphones by the missing echo | Accuracy for earphone users in browsers | Play 10 clips on a loudspeaker and 10 with earphones, and count how often `place()` finds them. | – | 1 day; needs phone | Test first; open |
| **C5.6** | A short pause counts once the next word has started | Delay | List all gaps over 0.45 s without punctuation in your saved word times and mark 100 by hand. | If under 85% are good cuts, drop it. | 1 day; needs people | Test first; open |
| **C5.11** | A ready exam for speech detectors, and its first result | Evaluation | the clips hold no Korean and no far microphone, so a detector that wins here still has to win on your own scenes. | – | 2 hours; needs phone | Do; open: no exam for speech detectors in bench/tools; the source's own first result is in Part C |
| **C9.3** | Ask for the language only from where the new person starts | Accuracy | Take the wrong lines with two speakers, set `keep` by hand and read the answer. | – | half a day after 7.1; needs people | Test first; open; change 13 was rejected (ledger 230) |
| **C10.3** | Korean clause cuts: one more word is enough, and helper verbs don’t count | Accuracy of cuts | Mark 100 cut points of both methods by hand. | If Kiwi’s are not clearly better, keep only the added exception. | 1.5 days; needs people | Test first, but add one word today; open: "그러니까" is not in the exception list (core/pipeline/commit_controller.py:16) |
| **C10.7** | Release a word only when its source words are confirmed | Accuracy, perhaps delay | Run Hy-MT2 in plain PyTorch on 100 Korean and English lines, record layer 9 head 5, and compare with word links made by hand. | Under about 0.6 agreement, stop. | 4 to 6 days; needs people | Test first, local profile only; open; only for the local translator, which now runs as fallback; separate setups no longer exist (ledger 240) |
| **C13.22** | Test the voice in the noise where it will be heard | Accuracy, a better test | Use the table to choose what people listen to. Let 5 people write down 20 sentences at two speeds with cafe noise. | – | half a day; needs people | Do; open |
| **C2.6** | Mark the word that is being spoken | Easier to follow | Compare the guess with word times marked by hand in 10 clauses. | A mean error above 300 ms will feel wrong. | 1.5 days; needs people | Later; open |
| **C14.1** | The voice waits for receipts, so captions always get through | Delay of captions on slow links | Put a phone on throttled data (1.5 Mbit/s) and log when captions arrive while a clause is sent. | If they never lag by more than 200 ms, skip the receipts. If they do, build this whenever phones play the server's voice. | 1.5 days for the pieces, 1.5 more for the receipts; needs phone | Test first; open |
| **C14.4** | Send the voice as plain bytes and switch off WebSocket compression | Delay | Run the server with and without the compression setting and log the longest pause of the main loop while three phones get the voice. | Under 5 ms, leave it as it is. | 1 day with both app versions supported; needs phone | Do; open: the voice goes as text inside JSON and no compression setting is given (server/app/__main__.py:38) |
| **C14.5** | Rooms that survive a server restart | Reliability | Restart the server during a test with three phones. | If nobody minds, skip this. | 1.5 days; needs phone | Test first; open: places in a room are kept in memory only |
| **C14.7** | Wait for a slow phone only as long as that phone usually needs | Delay in rooms with several phones | Log `arrived_at` per phone for one evening and compute the wait afterwards on paper. | – | 1 day, together with the “room ear” of document 2; needs phone | Do; open: fixed wait of 200 ms (server/app/models/audio.py:11); several phones now use the clearest one (ledger 269, 274) |
| **C15.6** | Search Korean by its letters, so typing finds things at once | Easier to use | Type slowly on a phone and watch if the list flickers. | If it doesn’t, leave it. | 2 hours for the app, 1 day more with an index; needs phone | Do the small version; open: plain text search only (mobile/src/features/records/model/records-model.ts:37) |
| **C15.7** | Saved conversations as proper subtitles | A new feature, no effect on live use | Ask five users if they want an export at all, before you write any code. | – | 1.5 days; needs people | Later; open |

### 7.4 Kernel work: skipped, because not confident. Needs the user

#### Kernels and number formats on the GPU or CPU (41)

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **C9.5** | Get the language answer from the main pass instead of an extra pass | Delay | Time `language_logprobs` alone on the laptop. Compare both sets of scores on 200 windows; they should match up to rounding. | Under 1 ms, do only point 5. | 1 day; needs GPU, user | Do, after timing it; open: the language is asked in an extra pass (core/components/transcription/cohere/fast_engine.py:595) if the recorded graph changes |
| **C8.21** | Read the weights once for many words, not once per word | Delay | Test: time `_prefill` for 1 to 16 rows and `_prefill_core` for 5, 40 and 100 rows with `torch.cuda.synchronize()`. | If time does not grow with rows, drop the idea. | half a day, then 2 to 4 days; needs GPU, user | Test first; kernel |
| **C8.22** | Round the encoder’s input once instead of three times | Delay | Time `encode` for 2, 5 and 10 s before and after, or look at one profile: if the card is over 90% busy inside the encoder at 5 s, the gain is not there. | in the test | half a day to 1 day; needs GPU, user | Do; open: only the decoder's projections are joined (core/components/transcription/cohere/fast_engine.py:66) |
| **C8.23** | Record the whole encoder, for lengths in steps of 64 frames | Delay | Take the one-hour profile first. | If the card is busy for more than 85% of the encoder time at 5 s, stop. | 1 hour for the test, then 3 to 4 days; needs GPU, user | Test first; kernel |
| **C8.24** | Convert the encoder’s pointwise convolutions to 8-bit too | Memory, delay | First print `sum(p.numel()*p.element_size())` by module type on the loaded 8-bit model. Then run 8.47 and a replay for word errors. | Under 100 MB in Conv1d: drop it. | 1 to 1.5 days; needs GPU, user | Do; open: only linear layers are converted (core/components/transcription/cohere/fast_engine.py:368) |
| **C8.25** | Join the gate, the multiplication and the 8-bit rounding in the encoder | Delay | Time both versions on a 250 x 7,680 input. | – | 1 to 2 days; needs GPU, user | Later; kernel |
| **C8.26** | One kernel for the middle of the convolution block | Delay | Time `CohereAsrV2EncoderConvolutionModule.forward` on 250 frames against the kernel. | – | 1 day, after 8.24; needs GPU, user | Test first; kernel |
| **C8.27** | Let the normalisation step write the 8-bit input itself | Delay | replace the 144 norms by identity, for timing only. The difference in encoder time is the most you can win. | – | 1 to 2 days, after 8.22; needs GPU, user | Later; kernel |
| **C8.28** | Cheaper rounding kernel: drop work the instruction already does | Delay (tiny) | Compare old and new output on one real layer. | – | 10 minutes and a check; needs GPU, user | Do; open: the limits are still applied in the kernel (core/components/transcription/cohere/fast_engine.py:201) |
| **C8.29** | Store the recognizer’s last layer in 8 bits but feed it in 16 | Memory | Run 100 lines. | If more than 3 texts change, or margins move by over .1 on average, undo it. | 1 hour and a replay; needs GPU, user | Test first; open: the last layer is left out of the 8-bit list (core/components/transcription/cohere/fast_engine.py:8) |
| **C8.30** | One-line test: walk both candidates together through the weights | Delay | Time 200 steps with two candidates, before and after. | – | 30 minutes; needs GPU, user | Later; kernel |
| **C8.31** | Both candidate transcripts read one shared copy of the sound memory | Memory | First print `sum(t.nbytes for t in eng.g_ck.values()) * 2`. Then compare the scores of old and new `_step_body` on random input. | Under 30 MB: skip it. | half a day; needs GPU, user | open: each window size holds both copies (core/components/transcription/cohere/fast_engine.py, near :513) |
| **C8.32** | One block of GPU memory for all four window sizes | Memory | Compare `torch.cuda.memory_reserved()` before and after `warmup()`. | – | half a day; needs GPU, user | Do; open: graphs are recorded without a shared pool (core/components/transcription/cohere/fast_engine.py:513) |
| **C8.33** | Cut the front convolution into time pieces to lower the memory peak | Memory | First read `torch.cuda.max_memory_allocated()` right after the subsampler and at the end of `encode` with 30 s of audio. | If the peak is elsewhere, drop the idea. | half a day; needs GPU, user | Test first; kernel |
| **C8.35** | Use one growing memory block for growing audio windows | Memory | Compare `memory_reserved - memory_allocated` after 30 minutes with and without it. | – | 1 hour and a long run; needs GPU, user | Test first; kernel |
| **C8.36** | Ask for a smaller scratch area for the 16-bit output matrix | Memory | Compare `memory_reserved()` after `warmup()` with and without. | – | 10 minutes; needs GPU, user | Test first; kernel |
| **C8.37** | When the two candidates swap places, swap their labels, not their memory | Delay (small) | Count the swaps per decode first. | Few swaps: leave it. | 2 hours; needs GPU, user | Later; kernel |
| **C8.43** | One read of the weights for both candidates | Delay | Time 200 replays of the two-candidate graph with both kernels. | Under .1 ms difference per step: the cache already does the job. | half a day; needs GPU, user | Test first; kernel |
| **C8.44** | Try eight stretches per weight row and keep the best | Accuracy (small) | Print the error per matrix of Hy-MT2 before and after. | Under .3 dB on average: leave it. | 1 hour; needs GPU, user | Do; open: one stretch per row (core/components/transcription/cohere/fast_engine.py:332) |
| **C8.45** | Reopened: the recognizer’s decoder in 8-bit whole numbers | Accuracy | Check yours with 8.47. Then compare the word margins of both 8-bit versions with the 16-bit engine on 100 lines. | The closer one wins. | half a day; needs GPU, user | Test first; kernel |
| **C8.46** | Fixed input stretch per layer instead of measuring every row again | Delay | Log the largest input per layer over all test sets. | If one layer grows more than 8 times between a calm and a chaotic set, drop it. | 2 days; needs GPU, user | Later; kernel |
| **C8.48** | Let the card choose its own kernel settings once, and remember them | Delay (small) | By hand first: give the recognizer’s kernel the translator’s settings. | Same time within 2%: skip the rest. | 1 day, 20 minutes for the hand test; needs GPU, people, user | Later; kernel |
| **C12.9** | Give the same draft the same arithmetic every time | Fewer draft changes | Translate 500 saved partial sentences twice, once with an empty cache and once after the previous partial. | If under 0.5% of the outputs differ, drop it. | 1 hour for the count, free once 8.21 is built; needs GPU, user | Test first; kernel |
| **C12.10** | Score only the target language’s words in the local translator | Delay, accuracy | On saved local translations, count pieces outside the allowed blocks. | Over 0.1% means that the blocks are wrong. Under 1 wrong-script line in 1,000 means that only the speed and step 4 are worth building. | 1 to 2 days; needs GPU, user | Test first; kernel |
| **C12.11** | Record the translator’s prompt pass for a few padded sizes | Delay of every local draft | Profile one `_prefill` of 16 tokens. | If the GPU is busy over 85% of the time, skip this. | 2 to 3 days; needs GPU, user | Test first, after 8.21; kernel |
| **C12.12** | Six whole-number bits for the local translator, with a size for every column | Delay, GPU memory | Wider models usually have larger columns, so print them first (idea 8.47). No kernel is needed for the test: round the real weights to 6 bits per 32, with and without column sizes, convert them back to 16-bit, and run your 50-line translation set. | If COMET falls by more than .005 against today’s 8 bits, stop. If the column sizes gain under 0.3 dB in the weakest tenth, leave them out. | half a day to test, 4 to 6 days to build, half a day more for the column sizes; needs GPU, user | Test first; kernel |
| **C12.13** | Read the last word while the next one is already being computed | Delay | Time the Python part between `item()` and the next `replay()`. | Under 0.5 ms, skip it. | 1 day; needs GPU, user | Test first; kernel |
| **C12.31** | Pin the “fused multiply-add” switch before Triton 3.10 flips it | Repeatable results | Search for `fma` in the cached kernel text before and after an update. | – | 15 minutes; needs GPU, user | Do; open: no Triton switch is set in core; a precaution, not a known fault |
| **C12.33** | Read only the upper half of the word table, then check 64 words exactly | Delay, local profile | On 500 saved lines, compute the rank of the chosen word with the upper 4 bits. | If it is ever over 32, drop it. | 3 days; needs GPU, user | Later, after 12.10; kernel |
| **C16.17** | Test the GPU kernels on any computer, without a GPU | Reliability, guard against silent slowdowns | The cheapest test already ran: 60 lines, about 20 s. | – | half a day; needs GPU, user | Do; kernel |
| **A-K1, GPU-15** | 4-bit version of the 8-bit matrix kernel for Hy-MT2 | Local speed and memory; Saves about 0.8 GB and 100 ms per call (estimates), but loses 0.8–2 points out of 100 | – | – | needs GPU | open |
| **A-K2, GPU-5** | Ten-minute check for the Triton rounding bug on Ada cards | Wrong sums; A ten-minute check. The hand-written kernels probably avoid it; only compiler-generated ones need a look | The check | – | 10 minutes; needs GPU | open |
| **GPU-17** | Use a faster, rougher sum in part of the recognizer | 1.65 times faster multiplication in print; realistically 3–8 ms, on long windows only (estimate) | – | – | – | test first |
| **GPU-31** | Store the recognizer in 4-bit, calculating in 8-bit | Frees 0.9 GB (estimate); a similar recognizer lost .17 to .43 points. Your old 4-bit build was replaced | – | – | – | later |
| **GPU-32** | Smarter 4-bit methods (AWQ, GPTQ) | Matter only if the recognizer ever goes to 4-bit; the method counts more than the bits | – | – | – | later |
| **GPU-33** | Merge more recognizer steps into single kernels | 3–7 ms for 5–7 days of work (estimates), and some steps are already merged | – | – | 3–7 ms for 5–7 days of work (estimates | later |
| **GPU-34** | Compute word-timing attention only in the layers that need it | 0–5 ms (estimate); half a day, only if profiling shows this step is slow | – | – | half a day, only if profiling shows this step is slow | later |
| **GPU-38** | Recognizer in 8-bit whole numbers instead of 8-bit decimals | At most 8 ms (estimate); a similar whole-number model went from 8.2 to 10.1% error | – | – | – | later |
| **LOOP-5** | Use 8-bit whole numbers if Hy-MT3 is retested | The vendor lost about 0.6 points this way, against up to 3.25 with 8-bit decimals | – | – | – | test first |
| **CPU-26** | Port published fast 2-bit kernels to this CPU | 5–10 days; only if the 2-bit quality test passes | – | – | 5–10 days | later |
| **CPU-29** | Hand-written vector code for matching names to sound | Only above about 5,000 names. A conversation has hundreds; a plain loop takes about 1 ms (estimate) | – | – | – | later |

### 7.5 Needs training or a bigger GPU

#### Blocked until the user allows a rented or bigger card (87)
The laptop card has 6 GB.

| ID | What to do | Why, expected effect | Cheapest test | Pass or stop rule | Effort, needs | State |
|---|---|---|---|---|---|---|
| **12, TRAIN-1** | Noise self-distillation of the recognizer, last resort | T1, T4 on noisy speech; 1.5–2 points on noisy chaos; rented GPU, last resort | A one-tenth run on 50 hours | Wrong if clean error rises over 0.3 points, or text appears on pure noise | 10 days, rented 24 GB card, 20–60 GPU hours; needs rented GPU, money, user | open |
| **A-R2, SERVE-32** | With a 24 GB card: live diarizer, full second recognizer, larger translator, large cloning voices, noise training | 6 GB limit; Opens live speaker labels, full second recognizer, real cloning. Your decision | – | – | needs bigger GPU, user, bigger GPU | blocked by D5 |
| **NS-16** | Fine-tune for stable text | $3–6 pilot by your report, but two ordinary LoRAs gained nothing | – | – | needs training, rented GPU | needs training |
| **RN-11** | StreamRevise fine-tune of Hy-MT2 | A public version exists; no Korean in it | – | – | needs training, rented GPU | needs training |
| **RN-16** | Same R2T2 recipe on Korean and English | Last resort | – | – | needs training, rented GPU | needs training |
| **RN-17** | Code-switch fine-tune | Mixed error 31.3 → 9.0, but Korean-only 3.4 → 6.0 | – | – | needs training, rented GPU | needs training |
| **GPU-41** | Trained draft heads for the translator (MTP, EAGLE, DFlash) | None published for your translator; about 50 ms per call for ten or more days (estimates) | – | – | needs training, rented GPU | needs training |
| **LOOP-20** | Train Dory for Korean translation | Untrained looped models scored near zero at translation, and the speed problem would remain | – | – | needs training, rented GPU | needs training |
| **LOOP-21** | Tiny looped recognizer as the CPU witness | 7.7 million weights and 4.6% English error; needs Korean training data | – | – | needs training, rented GPU | needs training |
| **LOOP-22** | Cut the local translator to 24 layers and retrain | 8–74 ms less live delay (estimate) | – | – | needs training, rented GPU | needs training |
| **LOOP-23** | 16-layer translator that drafts for the full one | Same output and faster | – | – | needs training, rented GPU | needs training |
| **LOOP-24** | Teach the local translator from a stronger one | +.006 to .02 COMET, in the local profile only (estimate) | – | – | needs training, rented GPU | needs training |
| **COM-44** | Small trained prompt that teaches the translator to stop | Less risky than tuning the whole model; only if the free signals fail | – | – | needs training, rented GPU | needs training |
| **COM-45** | Train the translator on cut-off sentences, taught by full ones | Best target if training is ever allowed; 4–7 points over the free certainty rule in print | – | – | needs training, rented GPU | needs training |
| **COM-46** | Trained "wait" and "write" signals in the translator | Last resort under your own rule | – | – | needs training, rented GPU | needs training |
| **COM-47** | Reward training with the SEG paper's score | Two weeks or more on a rented GPU, and the score can be gamed | – | – | needs training, rented GPU | needs training |
| **HID-30** | Train a small boundary head on the frozen recognizer | The right recipe if SEG must sit in the recognizer; a published one cut delay 240 to 180 ms | – | – | needs training, rented GPU | needs training |
| **HID-31** | Train a boundary detector on the recognizer's sound states | 38.6 ms per decision in print, but Japanese gained only above 3 s of delay | – | – | needs training, rented GPU | needs training |
| **MEMR-38** | Trained word-raising modules (CLAS, TCPGen, adapters, PARCO) | TCPGen cut name error 38.4 to 36.1%, but other words went from 13.6 to 14.6% | – | – | needs training, rented GPU | needs training |
| **MEMR-39** | Fine-tune the recognizer to use context | Name recall 76.8 to 87.8% in print, with a 30-billion-parameter model, in Chinese | – | – | needs training, rented GPU | needs training |
| **MEMT-48** | Small personal add-on for the translator, trained offline | Comes last, and needs corrected examples first | – | – | needs training, rented GPU | needs training |
| **MIC-22** | Train a denoiser together with the recognizer | Published gain 6.69 to 6.24, but it breaks with every recognizer swap | – | – | needs training, rented GPU | needs training |
| **REC-35** | Voxtral Realtime 4B | About 9 GB, and Korean word error 15.7% at 480 ms | – | – | needs bigger GPU | needs bigger gpu |
| **REC-38** | A larger recognizer | Possible only if a 24 GB card is allowed | – | – | needs bigger GPU | needs bigger gpu |
| **REC-44** | Trained module for names (PARCO type) | Name errors 9.6 to 1.6 with an exact list; Korean unproven | – | – | needs training, rented GPU | needs training |
| **TRAIN-2** | Mix light noise, room and phone effects into any training run | 10–20% fewer errors below 10 dB (estimate); part of change #12 | – | – | needs training, rented GPU | needs training |
| **TRAIN-3** | Teach "quiet" is not "silent" with very quiet real speech | Belongs in change #12; aims at the 18 skipped turns | – | – | needs training, rented GPU | needs training |
| **TRAIN-7** | Full Mega-ASR noise recipe | Real noise 7.5 to 6.1, but with about 11,000 hours of audio | – | – | 1, but with about 11,000 hours of audio; needs training, rented GPU | needs training |
| **TRAIN-9** | One joint Korean, English (and Arabic) run | Designed for the old recognizer; 30–50 GPU hours per try | – | – | needs training, rented GPU | needs training |
| **TRAIN-10** | Repeat about 10% old-language data in any run | Cheapest protection against forgetting | – | – | needs training, rented GPU | needs training |
| **TRAIN-11** | Average tuned weights back toward the original | Average error 29.3 to 23.2, as good as replaying old data | – | – | needs training, rented GPU | needs training |
| **TRAIN-12** | Merge separate language versions carefully (TIES) | .33 to .14 on mixed speech; only if such versions exist | – | – | – | later |
| **TRAIN-18** | Router that picks a clean or noisy model | The published router was 99.5% right, but you have no noise-trained model yet | – | – | – | later |
| **TRAIN-19** | Train only the text decoder | Forgot least, 15.7 to 18.3; but noise needs later encoder layers too | – | – | needs training, rented GPU | needs training |
| **TRAIN-20** | Also train the encoder slowly | Helped dialects in print; keep the early layers fixed for the timing heads | – | – | needs training, rented GPU | needs training |
| **TRAIN-21** | Reward-based training after normal training | Can fix loops, but raised lost words 2.13 to 3.50 | – | – | needs training, rented GPU | needs training |
| **TRAIN-22** | Train on audio cut mid-sentence | Aims at early stopping; adopt only within a larger run | – | – | needs training, rented GPU | needs training |
| **TRAIN-23** | Splice turns in different languages for training | Mixed-speech error 31.3 to 22.1 in print; good for whole-turn switches | – | – | needs training, rented GPU | needs training |
| **TRAIN-25** | Add synthetic voices to real recordings | 12.1 to 10.1 at 2–3 times the real data, then flat | – | – | needs training, rented GPU | needs training |
| **TRAIN-27** | Same writing style for all training labels | Free to do inside any run; missing full stops break commit rules | – | – | needs training, rented GPU | needs training |
| **TRAIN-28** | Strong language model cleans training labels offline | Useful only if training starts | – | – | – | later |
| **TRAIN-29** | Retrain so the model never revises itself (WAIT token) | R2T2 recipe; Korean error 4.2 to 6.8–7.5 | – | – | needs training, rented GPU | needs training |
| **TRAIN-30** | New streaming design (MoChA, Uni-ASR) | Chinese and English evidence only | – | – | needs training, rented GPU | needs training |
| **TRAIN-31** | Busan and other dialect training data | "넘어갔나?" was lost; no Korean dialect result found for any model | – | – | needs training, rented GPU | needs training |
| **TRAIN-33** | Train the recognizer to use earlier lines safely | Error 7.9 to about 5–5.7 in print; untrained use of history was disastrous | – | – | needs training, rented GPU | needs training |
| **TRAIN-34** | Collect Levantine Arabic recordings | The main Arabic data gap, if Arabic returns | – | – | – | later |
| **SPK-10** | Nemotron 3 Diarization, live | Estimated 1.1–3 times slower than real time on your CPU | – | – | needs bigger GPU | needs bigger gpu |
| **OVL-18** | Separator trained on real overlaps | Best systems still leave 47–64% errors on real overlap | – | – | needs training, rented GPU | needs training |
| **OVL-21** | Teach Cohere 2.0 to write two speakers | +1 to 3 points at the table (estimate); rented 24 GB GPU and new release rules | – | – | needs training, rented GPU | needs training |
| **OVL-22** | Small separator inside the frozen recognizer (Sidecar) | Trains few weights, but failed on a new language: 29–56% error | – | – | needs training, rented GPU | needs training |
| **TIME-62** | Recognizer writes a "translate now" token (SEG) | Delay; September: it mostly learned pauses and hurt other languages. Nothing was tried on Cohere. Change #15 needs no training | – | – | needs training, rented GPU | needs training |
| **TIME-63** | Small separate head predicts translation points | Delay; Cannot change the words. Old Qwen3 model: boundary separated .90 by layer 9. Change #16 tries text first | – | – | needs training, rented GPU | needs training |
| **TIME-65** | Translator trained with read and write tokens (EAST) | Delay; Best recipe if a local translator is ever tuned; no Korean test | – | – | needs training, rented GPU | needs training |
| **TIME-66** | Older wait-token translator (TransLLaMa) | Delay; Beaten by other systems at similar delay | – | – | needs training, rented GPU | needs training |
| **TIME-67** | Reward training for timing (SeqPO-SiMT, SimEvolve) | Delay; No Korean; COMET misses Korean subject errors | – | – | needs training, rented GPU | needs training |
| **TIME-68** | Train on prefixes that stay stable | Delay; Adds only 4–7 points over the free version | – | – | needs training, rented GPU | needs training |
| **TIME-70** | Endless-turn speech translator (InfiniSST) | Delay; 8-billion-parameter model, no Korean | – | – | needs bigger GPU | needs bigger gpu |
| **TIME-71** | Big audio model labels ideal release times (Babelfish) | Delay; 30-billion-parameter model, Chinese–English; useful only for labels | – | – | needs bigger GPU | needs bigger gpu |
| **TIME-74** | Language model tuned to choose cut points | Delay; Seen by title only | – | – | needs training, rented GPU | needs training |
| **MT-35** | Hy-MT2 7B | About 8 GB; on the CPU only for notes | – | – | needs bigger GPU | needs bigger gpu |
| **MT-40** | Tune the local translator on Korean chat | 35 to 68 on chat, but 65.5 to 53.2 on general text | – | – | needs training, rented GPU | needs training |
| **MT-41** | Train on interpreter-style sentences | 0.3–0.8 s less lag on long turns (estimate) | – | – | needs training, rented GPU | needs training |
| **MT-60** | Train the translator on recognizer-style mistakes | +2.6 to 5.7 COMET points as part of a bundle; no Korean | – | – | needs training, rented GPU | needs training |
| **MT-61** | Ready simultaneous translator for Chinese–English (Hy-SimulMT 30B) | No Korean, and far too large | – | – | needs bigger GPU | needs bigger gpu |
| **VOICE-25** | Qwen3-TTS cloning | About .6 GB is free; your samples have no scores | – | – | needs bigger GPU | bigger GPU; probed in 194: near real time only, 2.43 GB, copies room noise |
| **VOICE-26** | VoxCPM2 cloning | About 8 GB. Conflict: note 09 ranked it first for a 24 GB card | – | – | needs bigger GPU | needs bigger gpu |
| **VOICE-27** | CosyVoice 3 or Chatterbox cloning | No room on this laptop | – | – | needs bigger GPU | needs bigger gpu |
| **VOICE-28** | Very large voices (MOSS, Fish S2, Higgs) | MOSS needs about 14 GB; Fish ran 4.8 times slower than real time | – | – | needs bigger GPU | needs bigger gpu |
| **VOICE-30** | X-Voice or OmniVoice | Fast on an RTX 4090 (.07–.2); no laptop figure, details unread | – | – | needs bigger GPU | needs bigger gpu |
| **S2S-2** | LIVoice-Simul as a yardstick | 14 GB. Starts Korean to English after 4.4 s at .825 COMET | – | – | needs bigger GPU | needs bigger gpu |
| **S2S-6** | Gemma 4 listening to audio as an offline alarm | About 8–10 GB; catches missing lines, weaker on meaning | – | – | needs bigger GPU | needs bigger gpu |
| **S2S-7** | Direct model rescues lines the recognizer failed on | Helped weak-recognizer languages (11.0 to 17.6 BLEU), not Korean | – | – | needs bigger GPU | needs bigger gpu |
| **S2S-8** | Give the translator both audio and transcript | No published number read; the CPU is too slow | – | – | needs bigger GPU | needs bigger gpu |
| **S2S-9** | One language model writes transcript and translation | 20–30 days and 100–300 GPU hours for parity at best | – | – | 20–30 days and 100–300 GPU hours for parity at best; needs training, rented GPU | needs training |
| **S2S-13** | Shorten LIVoice's delay with a small add-on | 2.8 to 1.8 s in French–English; Korean word order limits it | – | – | needs training, rented GPU | needs training |
| **S2S-14** | Hikari, one retrained Whisper translator | 62,000 hours and 96 large GPUs; delay doubles for Japanese | – | – | 62,000 hours and 96 large GPUs; needs training, rented GPU | needs training |
| **S2S-19** | Qwen3-Omni 30B or Voxtral 24B | Too large even beside a 24 GB stack | – | – | needs bigger GPU | needs bigger gpu |
| **SERVE-33** | Second cheap GPU for the voice | The voice runs on the CPU today, so little reason now | – | – | needs bigger GPU | needs bigger gpu |
| **SERVE-41** | Run on your own RTX 4090 over the network | Possible only if audio may go to a machine you own. Your decision | – | – | needs bigger GPU | needs bigger gpu |
| **F17-s5** | Training with frozen punctuation plus own labels on noisy copies | Noisy lines | – | Last resort | needs rented GPU | open |
| **FI-R19** | Trained phone picker | Under one point better than a simple rule | – | – | needs training, rented GPU | needs training |
| **FI-M14** | Three-way separation with a retrained recognizer | Best number found, 81 to 16%, on artificial mixes | – | – | needs training, rented GPU | needs training |
| **FI-M15** | Songs in training data as “ignore this” | The natural long-term fix | – | – | needs training, rented GPU | needs training |
| **FI-W14** | Trained detector for cut words | Helped another recognizer with 100 h of speech | – | – | needs training, rented GPU | needs training |
| **FI-T10** | Recognizer’s inner values into the translator | New joint model | – | – | needs training, rented GPU | needs training |
| **FI-T11** | Shared sound tokens for recognizer and voice | The voice engine takes text only | – | – | needs training, rented GPU | needs training |
| **FI-O6** | Own small detector for speech against singing | Music; Needs recordings with consent | – | – | needs training, rented GPU | needs training |

## 8. Where everything is

### 8.1 Files

| What | Where |
|---|---|
| Ledger, one line per experiment | `agent/ledger.jsonl` (ends at 279) |
| Result of each idea | `agent/idea_results/` |
| All ideas with full text, 13,700 lines | `ideas/STiTy improvement plan.md` |
| Datasets, field loop, held-out rules | `agent/DATASETS.md`, `agent/FIELD_LOOP.md`, `agent/HELDOUT.md` |
| Older handoff; its history is not needed | `agent/HANDOFF.md` |
| The user's original rules for the loop | `agent/NEXT_AGENT_PROMPT.md`, `agent/NEXT_AGENT_PROMPT_IDEAS.md` (parts are out of date; section 1 here wins) |
| Runs and logs | `agent/runs/`, `agent/logs/`, both links to `/mnt/T7/skkai/moved/STiTy/agent/`. Experiment logs stay there |
| Which run is which | `agent/logs/one.runs`, `agent/logs/margin.runs`, `agent/logs/final.runs` (tag and folder). CAND = the version before the last repairs, SIMPLE = without the six settings, ALL = with them |
| Scratch, one folder per experiment | `/mnt/T7/skkai/scratch/`, pass marks inside |
| Rules to give a sub-agent | `/mnt/T7/skkai/scratch/agent_rules.md` (its integration branch `agent/x/night` is now `codeep`) |
| Voice test files and plans | `/mnt/T7/skkai/scratch/voice-quality/` |
| Translation cache | `/mnt/T7/skkai/cache/mt_exact.sqlite` |
| Generator and checker of this file | `/mnt/T7/skkai/scratch/handoff/` (`build.sh`, `verify.py`). After an idea is finished, update its index status, then run `bash /mnt/T7/skkai/scratch/handoff/build.sh`; edit sections 1 to 6 in `head.md` there |

About 100 scripts in `agent/` (most `run_*.sh` and `exp*.py`) are not in git and exist only on this computer (A-K3). Don't delete them.

### 8.2 Old worktrees

`git worktree list` shows 17 worktrees on the T7 drive. Their work is merged or rejected. Keep `speakers` until the release check is done (it is the comparison side). Before you remove one, check `git status` in it, count its `translation_usage.jsonl` into the spending, and keep the branch if it is not merged. The drive has 77 GB free.

### 8.3 First hour

1. `date; mountpoint -q /mnt/T7 && ls /mnt/T7/skkai/moved; df -h /mnt/T7 /home; nvidia-smi; tmux ls`
2. `cd $M && git branch --show-current` (must say `codeep`), `git status --short | grep -v '^??'`, `git log --oneline -5`
3. Read `CLAUDE.md`, `CLAUDE.local.md`, `.claude/rules/*.md`, and the last ten lines of `agent/ledger.jsonl`. If the ledger goes beyond 279, somebody worked after this file was written.
4. Run `make server-check` and the quick tests (3.2).
5. Add up the spending: `agent/spend.py` on the main checkout and on each worktree that has a usage file. They showed about $4.33 on 2 January; calls of test scripts such as ledger 260 ($0.60) log to their scratch folder, which makes about $5.
6. Tell the user in a few lines what you will do first. Then start the release check (6.1) in tmux.
7. While the GPU is busy, work on items that need none: C13.12, C12.1 to C12.4, C10.14, C11.4. Keep off the machine while a real-speed run measures delay.
