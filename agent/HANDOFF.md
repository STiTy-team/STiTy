# STiTy Autonomous Research Handoff (2026-12-17)

Use this document to resume work seamlessly on turn 1 without redoing discovery or re-running ruled-out experiments.

---

## 1. Current State & Mainline

- **Checked-out branch**: `agent/main` at `689504a7` (plus this handoff update).
- **In-progress experiment branch (ready to run on resume)**: `agent/x/CP-05` at `c13bb1d5` (`max_wait_words: 8` with dangling-tail trim implemented, 19/19 tests pass, planned report `reports/CP-05.html` rendered, runner `agent/cp05/run_dev.sh` ready — just `git switch agent/x/CP-05 && bash agent/cp05/run_dev.sh`).
- **All background jobs / `cohere-worker` processes**: stopped and verified idle.
- **Current mainline pipeline config**:
  `configs/pipelines/asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard_tmask.yml`
  Stack:
  - VAD: `silero` (`min_silence_ms: 800`)
  - ASR: `cohere`, `CohereLabs/cohere-transcribe-2.0` (2B, `quant: 4bit` NF4, ~1.5 GB VRAM), `endpoint_silence_sec: 0.0`, `detect_language: true`, `language_tail_sec: 3.0`, `min_commit_words: 4`, `script_language_guard: true`
  - Pipeline: `cascade:revise` (`agree_k: 2`, `mask_k: 2`, `min_src_words: 4`, `src_step_words: 2`, `min_emit_words: 3`, `clause_snap: true`, `force_prefix: true`, `tail_mask: true`)
  - MT: `local`, `tencent/Hy-MT2-1.8B` (`quant: 4bit` NF4, ~1.2 GB VRAM), `context_turns: 0`
  - Combined VRAM: **~2.7 GB** on RTX 1000 Ada 6 GB Laptop GPU (~3.2 GB headroom).

### Key Mainline Reference Runs (already in `agent/runs/`)
All runs below use `STITY_BENCH_PACE=fast` unless noted `-rt`:
- **Current mainline (`TAIL-MASK`, `agent/main@689504a7`)**:
  - `ns_dev` (`ko->en`): `agent/runs/1217-211951-TMASK-ns_dev-fast` — COMET `0.7452`, WER `0.1390`, LAAL **`3543.9 ms`** (`-49 ms better` vs LG), RTF `0.249`
  - `ns_kodev` (`en->ko`): `agent/runs/1217-212357-TMASK-ns_kodev-fast` — COMET `0.8113`, WER `0.1390`, LAAL **`3489.6 ms`** (`-149 ms better` vs LG), RTF `0.256`
  - `v3_devlong` (`ko->en`): `agent/runs/1217-205313-TMASK-v3_devlong-fast` — COMET `0.7749`, LongYAAL **`4716.9 ms`** (`-385 ms` vs LG, `-2141 ms` vs pre-CP02), WER `0.1338`, `lang_detect 0.9600`, RTF **`0.346`**
  - `v3_ko_devlong` (`en->ko`): `agent/runs/1217-203951-TMASK-v3_ko_devlong-fast` — COMET **`0.8314`** (`+0.0011`), LongYAAL **`4248.9 ms`** (`-263 ms` vs LG, `-589 ms` vs pre-CP02), WER `0.1338`, `lang_detect 0.9600`, RTF **`0.432`**
  - Held-out T3 `v3_en_testlong`: `agent/runs/1217-210359-TMASK-v3_en_testlong-fast` — COMET **`0.7093`** (`+0.0004`), LongYAAL **`3968.0 ms`** (`-175 ms` vs LG, `-655 ms` vs pre-CP02), WER `0.2093`, `lang_detect 0.9975`, RTF **`0.333`**
  - Held-out T3 `v3_ko_testlong`: `agent/runs/1217-211551-TMASK-v3_ko_testlong-fast` — COMET **`0.7936`** (`+0.0004`), LongYAAL **`3827.1 ms`** (`-221 ms` vs LG, `-254 ms` vs pre-CP02), WER `0.2093`, `lang_detect 0.9975`, RTF **`0.393`**
- **Previous mainline real-time (`CP-02d`, `agent/main@db8fb789`)**:
  - `ns_devlong-rt`: `agent/runs/1217-083916-CP02d-cand-ns_devlong-rt` — LongYAAL_CA `4722 ms`, TTS backlog p90 `15.54 s`, RTF `0.366`.

---

## 2. Work Completed & Merged into `agent/main` (2026-12-17)

1. **`FRAG-MERGE` (`f37c4b0d`, `agent/kept/SB2`/main, `reports/FRAG-MERGE.html`)**:
   - Deferred dot commits shorter than `min_commit_words: 4`.
   - Pooled dev COMET `+0.0008 [+0.0001, +0.0016]` (`en->ko +0.0010`), T3 `v3_test` false breaks `86 -> 63` (-27%), WER `0.0`.
   - Wrapped up SB2: reverted 6 other ideas (`AGREE-3`, `SRC-HINT`, `FILLER-STRIP`, `CTX-SHORT`, `WINDOW`, and `VAD-SIL` which reversed on T3 held-out).
2. **`ASR-2B-Q4` (`52defc15`, `agent/kept/ASR-2B-Q4`, `reports/ASR-2B-Q4.html`)**:
   - Installed `bitsandbytes==0.51.0` + `accelerate==1.16.0` in `bench/` and `core/components/transcription/cohere/` (user-approved).
   - Added opt-in `quant` (`4bit`/`8bit`, skipping `["lm_head", "proj_out", "alignment_head"]`) to `CohereTranscriber`/`worker.py`.
   - Fit **Cohere Transcribe 2.0 (2B, 4-bit)** + **Hy-MT2-1.8B (4-bit)** together on 6 GB GPU (~2.7 GB total, RTF 0.21–0.28, translate p50 ~0.4 s vs 5.0 s CPU).
   - Dev pooled `ko->en` COMET **`+0.0166 [+0.0063, +0.0268]` better**, Korean WER **`-0.0860` (`0.284 -> 0.198`, -30% rel)** on `ns_dev` and **`-0.0382` (`0.200 -> 0.162`)** on `v3_dev`, `v3_devlong` COMET **`+0.0098 [+0.0006, +0.0197]` better**; T3 `v3_test` COMET `+0.0074 / +0.0058`, `meaning_asr 10->5`, `omission 8->4`, `wrong_script 2->0`, `empty 1->0`.
3. **`TR-02` (`0e3c4fca`, `agent/rejected/TR-02`, `reports/TR-02.html`)**:
   - Tested 3 local 4B 4-bit models alongside Cohere 2.0 4-bit (`gemma-3-4b-it-bnb-4bit`, `Qwen3-4B-Instruct-2507-bnb-4bit`, `Infomaniak-AI/vllm-translategemma-4b-it`). All 3 lost to `Hy-MT2-1.8B` 4-bit on `ns_kodev` (`en->ko` by `-0.0225` to `-0.0324` COMET). Reverted.
4. **`CP-02` (`db8fb789`, `agent/kept/CP-02`, `reports/CP-02.html`)**:
   - Implemented opt-in hard assistant-prefix forcing (`prefix=""`, `TR-09`) in `core/translator/local_translator.py` and `core/components/translation/local.py`.
   - Implemented `RevisingCascadePipeline` (`@pipelines.register("cascade:revise")`) in `core/pipeline/revise.py` + 7 unit tests in `core/pipeline/_test_revise.py`: re-translates open ASR-confirmed clause on +2 word hops with forced spoken prefix and commits clause-snapped LCP-2 prefixes (`mask_k=2, min_emit_words=3, clause_snap=true, force_prefix=true`).
   - `v3_devlong` LongYAAL **`6858 -> 5102 ms (-1756 ms)`** (COMET `-0.0022` n.d.); `v3_ko_devlong` **`4838 -> 4507 ms (-331 ms)`** (COMET `-0.0016` n.d.); T3 `v3_en_testlong` **`4623 -> 4143 ms (-480 ms)`** (COMET `-0.0004` n.d.); T3 `v3_ko_testlong` **`4081 -> 4048 ms (-33 ms)`** (COMET `+0.0003` n.d.); real-time `ns_devlong-rt` LongYAAL_CA **`4771 -> 4722 ms (-49 ms)`**, TTS backlog p90 **`17.54 -> 15.54 s (-2.00 s)`**, RTF `0.366`.
5. **`LANG-GUARD` (`2f0f26b2`, `agent/kept/LANG-GUARD`, `reports/LANG-GUARD.html`)**:
   - Added opt-in `script_language_guard: true` to `CohereTranscriber.commit_language` & `RevisingCascadePipeline._open_language`, plus weighted majority-script `guess_lang_code` + `_needs_mixed_translation` in `local_translator.py` (preserving verbatim Korean sentences with short acronyms like `PPT`/`KTX`/`SRT`).
   - `v3_ko_devlong` COMET **`+0.0048 [+0.0012, +0.0098]` better (`0.8256 -> 0.8304`)**, `lang_detect_accuracy` **`0.9475 -> 0.9600`**, fixed all 7 untranslated English/code-switched commits + `ns_121` + `ns_029`; T3 `v3_ko_testlong` COMET `+0.0015 [0.0000, +0.0037]`, `lang_detect_accuracy` **`0.9951 -> 0.9975`**.
6. **`AS-15` (`e6d40a44`, `agent/rejected/AS-15`, `reports/AS-15.html`)**:
   - Reverted on T1 screen (`ns_kodev` COMET `-0.0022` n.d., LAAL `+45 ms`, only 3 dev hits).
7. **`TAIL-MASK` (`689504a7`, `agent/kept/TAIL-MASK`, `reports/TAIL-MASK.html`)**:
   - Added opt-in `tail_mask: true` in `core/pipeline/revise.py`: `safe_len = min(lcp_length(window), len(latest) - mask_k)` instead of `lcp_length - mask_k` (so `mask_k` protects the live tail of `latest` without hiding agreed clause boundaries already `>= mask_k` words behind it).
   - **Unanimous 6/6 split latency & RTF win**: `v3_devlong` `-385 ms` (`5102->4717`), `v3_ko_devlong` `-263 ms` (`4511->4249`, COMET `+0.0011`), `ns_dev` `-49 ms better`, `ns_kodev` `-149 ms better`; **T3 held-out** `v3_en_testlong` `-175 ms -> 3968 ms` (`+0.0004` COMET, RTF `0.333`), `v3_ko_testlong` `-221 ms -> 3827 ms` (`+0.0004` COMET, RTF `0.393`), boundary 3-gram dups `11->10` / `3->3`.

---

## 3. Already Ruled Out (Do NOT Re-Test)

- **MT model swaps on 6 GB GPU (`TR-02`)**: `gemma-3-4b-it-bnb-4bit`, `Qwen3-4B-Instruct-2507-bnb-4bit`, and `vllm-translategemma-4b-it` (4-bit) all lose to `Hy-MT2-1.8B` 4-bit by `-0.023` to `-0.032` on `en->ko`.
- **`Hy-MT2-1.8B` BF16 & chrF-MBR5 (`agent/scratch/probe_hymt.py`, 2026-12-17)**:
  Probed on all 89 `northstar` dev items (`50 ko->en + 39 en->ko`):
  - `4bit_greedy`: COMET `0.7759` (`ko->en 0.7475`, `en->ko 0.8124`), `348 ms/call`, `1232 MiB` load / `1724 MiB` peak.
  - `bf16_greedy`: COMET `0.7667` (`-0.009` worse!), `430 ms/call` (slower!), `4184 MiB` load / `4656 MiB` peak (OOMs alongside 1.5 GB Cohere 2.0).
  - `bf16_mbr5` (1 greedy + 4 sampled at `T=0.7, top_p=0.6, top_k=20`): COMET `0.7671` (`+0.0004` over `bf16_greedy`), `906 ms/call` (2.1× slower).
- **Earlier SB1/SB2 dead ends**: `HYMT-DECODE` (beam 4), `FINAL-REDECODE`, `ASR-CTX`, `ASR-CLEAN`, `ASR-BEAM`, `AGREE-3`, `SRC-HINT`, `FILLER-STRIP`, `CTX-SHORT`, `WINDOW` (30/10, 12/4), `VAD-SIL` (500/1200/1500), `TR-CTX` (`context_turns > 0` on Hy-MT2 causes duplicates).
- **Noise/hallucination slices**: `/home/hyoungjoojin/Desktop/skkai/datasets/augment/` has NO `.wav` files installed (only `northstar-260928` and `northstar-v3` are installed; user priority 2026-12-15: no new data). Audit of `LANG-GUARD` dev runs confirmed Cohere 2.0 4-bit has virtually zero silence hallucinations or decode loops on clean/real conversation (flagged repetitions are genuine speaker stutters).

---

## 4. Critical Environment, Rules & Gotchas

1. **After reboot, check `/mnt/T7` is mounted first!**
   `~/.cache/huggingface -> /mnt/T7/tts/cache/huggingface` holds all downloaded models (`Cohere 2.0`, `Hy-MT2-1.8B`, `wmt22-comet-da`, etc.). Verify `ls ~/.cache/huggingface/hub` works before running anything; if unmounted, ask the user to mount `/mnt/T7`.
2. **Hard constraints (NEVER violate)**:
   - **$0 API budget**, local models only, no finetuning (R4).
   - **Nothing leaves the machine**: NO `git push`, NO S3, NO Discord, NO `make configs-push`. Every bench run MUST go through `agent/bench_local.sh` with `STITY_DATA_ROOT=/home/hyoungjoojin/Desktop/skkai/datasets`.
   - **Held-out hygiene**: NEVER read transcripts, translations, or failure lists of `northstar-v3` test splits (`2VYaFU_jUQk`, `Fa9WJMrQLvw`, `UTWFBdPI6m4`, `hawZXivP9aE`) or `northstar-260928` scenes 3–4 — aggregate numbers (`compare.py`) only.
   - **One change per experiment** on `agent/x/<ID>`, squash-merged to `agent/main` on a clear win (`agent/kept/<ID>`), rejected renamed `agent/rejected/<ID>` with report copied to `agent/main`. Every experiment gets `reports/specs/<ID>.json` + `reports/<ID>.html`, `reports/index.md`, `agent/ledger.jsonl` (next seq = **38**), `agent/JOURNAL.md`.
   - **Repo conventions**: No comments/docstrings in `core/components/` or `core/pipeline/`; new behavior behind an opt-in setting (off by default); never edit `core/`, `bench/`, or `Qwen3-ASR/` while a bench run is active; one GPU job at a time.
3. **Machine quirks**:
   - **NVML mismatch** (`620.70.06` kernel vs `620.85` NVML): `nvidia-smi` fails, PyTorch CUDA works fine. **DO NOT** set `PYTORCH_ALLOC_CONF=expandable_segments:True` (causes `PeerToPeerAccess.cpp:83` crash).
   - **Unit tests**: Do NOT use system `pytest` (resolves to Python 3.14 and fails MKL `import torch`). Run unittest via `uv run --project bench python -m unittest core/translator/test_local_translator.py core/pipeline/_test_revise.py`, and `core/components/transcription/cohere/test_language.py` via `uv run --project bench python -c "..."` (and name new test modules `_test_*.py` so `core/components/registry.py:discover` skips them).
   - **Sandbox**: `.git` writes, reading `$STITY_DATA_ROOT` / `/mnt/T7`, and `bench` runs (binds TCP 8767) require `BypassSandbox: true`; local Python scripts (`compare.py`, `diagnose.py`, `make_report.py`, `unittest`) work sandboxed.

---

## 5. Prioritized Next Steps

### Step 1: Run & Evaluate `CP-05` (ALREADY IMPLEMENTED & COMMITTED on `agent/x/CP-05@c13bb1d5`)
- **What's already done**:
  - Opt-in `max_wait_words: 8` with `DANGLING_TAIL` function-word trim implemented in `core/pipeline/revise.py`, 19/19 unit tests passing (`_test_revise.py` + `test_local_translator.py`), planned report `reports/CP-05.html`, config `configs/pipelines/asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard_tmask_mw8.yml`, runner script `agent/cp05/run_dev.sh`.
  - Targets the 24 remaining unpunctuated long emits (`>=14` words, first punct at `>=8`w) on `v3_devlong` and 11 on `v3_ko_devlong` (e.g. 26-word `Ux-TMWnmntM@360.8s`, 22-word `iYlfxC9AubA@447.0s`).
- **What to do on resume**:
  - `git switch agent/x/CP-05 && bash agent/cp05/run_dev.sh` (~26 min for `v3_devlong` + `v3_ko_devlong`), compare against `TAIL-MASK` runs (`1217-205313-TMASK-v3_devlong-fast`, `1217-203951-TMASK-v3_ko_devlong-fast`); if clean latency win with no COMET/dup loss, run T3 `v3_en_testlong` + `v3_ko_testlong` and merge.

### Step 2: **`PX-01` — Non-Blocking Async Speculative MT in `cascade:revise`** (HIGHEST REAL-TIME LATENCY & RTF LEVER)
- **Evidence**:
  - In `core/pipeline/revise.py:listen()` (lines 164–170), `await self._maybe_revise()` runs **synchronously on the audio ingestion path**, stalling ASR intake for ~350–450 ms on every speculative hop! That is why on real-time `ns_devlong-rt`, `LongYAAL_CA` only dropped `-49 ms` while audio-clock LongYAAL dropped `-331..-1756 ms`, and `RTF` rose `0.324 -> 0.366`.
- **Concrete design** (`async_revise: bool = False`, opt-in):
  - Maintain at most 1 in-flight `self._revise_task: asyncio.Task | None` (coalesced — never queue stale hops).
  - On `listen(audio)`: (1) harvest `self._revise_task` if `.done()`; (2) run `stages.hear(...)`; (3) if a hard `Transcribed` arrives, await any in-flight `self._revise_task` first (so draft cache & `spoken_tokens` stay consistent and reusable!) then run `_translated`; (4) if no task is running and `open_src` meets hop threshold, spawn `asyncio.create_task(...)` and return immediately without blocking ASR.
  - Validate on **real-time** `ns_devlong-rt` and `v3_devlong2-rt` (expect big drop in `LongYAAL_CA`, `TTS backlog p90`, and `RTF`!).

### Step 4: Further High-Leverage Ideas & Final Milestone Check
- **`CP-04`** (TTS-queue-paced commit controller): track estimated spoken TTS queue end-time; commit eagerly (smaller `min_emit`) when queue is empty, hold for cleaner/larger clauses when TTS is still playing.
- **`AS-08` / `AS-07`**: hold back live-tail words within 250–400 ms of audio end, or periodic free re-decode without forced ASR prefix (check if forced-prefix lock-ins still appear in Cohere 2.0 `v3_devlong` WER failures).
- **Final end-to-end milestone report**: compare final `agent/main` against initial `B0-P` (`asr.cohere-nano+mt.hy-mt2-1.8b.yml`) and pre-session mainline (`_lid_ctx0_ep0`) on quality (`COMET`, `WER`, `lang_detect`, failure counts), held-out T3 (`v3_test` + `v3_testlong`), and real-time latency (`LongYAAL_CA`, `TTS backlog p90`, `RTF`).
