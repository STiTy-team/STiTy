# STiTy Autonomous Research Handoff (2026-12-17)

Use this document to resume work seamlessly on turn 1 without redoing discovery or re-running ruled-out experiments.

---

## 1. Current State & Mainline

- **Checked-out branch**: `agent/main` at `2f0f26b2` (clean working tree for tracked files).
- **In-progress experiment branch (paused cleanly for shutdown)**: `agent/x/AS-15` at `ce47f909` (see §5.1).
- **All background jobs / `cohere-worker` processes**: stopped and verified idle.
- **Current mainline pipeline config**:
  `configs/pipelines/asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard.yml`
  Stack:
  - VAD: `silero` (`min_silence_ms: 800`)
  - ASR: `cohere`, `CohereLabs/cohere-transcribe-2.0` (2B, `quant: 4bit` NF4, ~1.5 GB VRAM), `endpoint_silence_sec: 0.0`, `detect_language: true`, `language_tail_sec: 3.0`, `min_commit_words: 4`, `script_language_guard: true`
  - Pipeline: `cascade:revise` (`agree_k: 2`, `mask_k: 2`, `min_src_words: 4`, `src_step_words: 2`, `min_emit_words: 3`, `clause_snap: true`, `force_prefix: true`)
  - MT: `local`, `tencent/Hy-MT2-1.8B` (`quant: 4bit` NF4, ~1.2 GB VRAM), `context_turns: 0`
  - Combined VRAM: **~2.7 GB** on RTX 1000 Ada 6 GB Laptop GPU (~3.2 GB headroom).

### Key Mainline Reference Runs (already in `agent/runs/`)
All runs below use `STITY_BENCH_PACE=fast` unless noted `-rt`:
- **Current mainline (`LANG-GUARD`, `agent/main@2f0f26b2`)**:
  - `ns_dev` (`ko->en`): `agent/runs/1217-085006-LG-ns_dev-fast` — COMET `0.7475`, WER `0.1390`, LAAL `3592 ms`, `lang_detect 0.9366`
  - `ns_kodev` (`en->ko`): `agent/runs/1217-085412-LG-ns_kodev-fast` — COMET `0.8136`, WER `0.1390`, LAAL `3639 ms`, `lang_detect 0.9366`
  - `v3_devlong` (`ko->en`): `agent/runs/1217-090756-LG-v3_devlong-fast` — COMET `0.7767`, LongYAAL `5102 ms`, WER `0.1338`, `lang_detect 0.9600`, RTF `0.357`
  - `v3_ko_devlong` (`en->ko`): `agent/runs/1217-092451-LG-v3_ko_devlong-fast` — COMET `0.8304`, LongYAAL `4511 ms`, WER `0.1338`, `lang_detect 0.9600`, RTF `0.445`
  - Held-out T3 `v3_en_testlong`: `agent/runs/1217-093613-LG-v3_en_testlong-fast` — COMET `0.7470`, LongYAAL `4143 ms`, WER `0.2093`, `lang_detect 0.9975`, RTF `0.346`
  - Held-out T3 `v3_ko_testlong`: `agent/runs/1217-094809-LG-v3_ko_testlong-fast` — COMET `0.7932`, LongYAAL `4048 ms`, WER `0.2093`, `lang_detect 0.9975`, RTF `0.395`
- **Previous mainline real-time (`CP-02d`, `agent/main@db8fb789`)**:
  - `ns_devlong-rt`: `agent/runs/1217-083916-CP02d-cand-ns_devlong-rt` — LongYAAL_CA `4722 ms` (-49 ms vs `ASR-2B-Q4`), TTS backlog p90 `15.54 s` (-2.00 s), RTF `0.366`.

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
   - **One change per experiment** on `agent/x/<ID>`, squash-merged to `agent/main` on a clear win (`agent/kept/<ID>`), rejected renamed `agent/rejected/<ID>` with report copied to `agent/main`. Every experiment gets `reports/specs/<ID>.json` + `reports/<ID>.html`, `reports/index.md`, `agent/ledger.jsonl` (next seq = **36**), `agent/JOURNAL.md`.
   - **Repo conventions**: No comments/docstrings in `core/components/` or `core/pipeline/`; new behavior behind an opt-in setting (off by default); never edit `core/`, `bench/`, or `Qwen3-ASR/` while a bench run is active; one GPU job at a time.
3. **Machine quirks**:
   - **NVML mismatch** (`620.70.06` kernel vs `620.85` NVML): `nvidia-smi` fails, PyTorch CUDA works fine. **DO NOT** set `PYTORCH_ALLOC_CONF=expandable_segments:True` (causes `PeerToPeerAccess.cpp:83` crash).
   - **Unit tests**: Do NOT use system `pytest` (resolves to Python 3.14 and fails MKL `import torch`). Run unittest via `uv run --project bench python -m unittest core/translator/test_local_translator.py core/pipeline/_test_revise.py`, and `core/components/transcription/cohere/test_language.py` via `uv run --project bench python -c "..."` (and name new test modules `_test_*.py` so `core/components/registry.py:discover` skips them).
   - **Sandbox**: `.git` writes, reading `$STITY_DATA_ROOT` / `/mnt/T7`, and `bench` runs (binds TCP 8767) require `BypassSandbox: true`; local Python scripts (`compare.py`, `diagnose.py`, `make_report.py`, `unittest`) work sandboxed.

---

## 5. Prioritized Next Steps

### Step 1: Finish / Decide `AS-15` (already coded & half-evaluated on `agent/x/AS-15@ce47f909`)
- **What's already done**:
  - Opt-in `safe_sentence_end: true` in `core/components/transcription/cohere/transcriber.py` (skips `..`/`…` ellipses and title abbreviations `Mr./Mrs./Ms./Dr./Prof./Sr./Jr./St./vs./etc./e.g./i.e.` on dot commits); 17/17 tests pass; planned report `reports/AS-15.html`; config `configs/pipelines/asr.cohere-2b-4bit+mt.hy-mt2-1.8b-4bit_lid_ctx0_ep0_fm4_revise-prefix_sguard_sdot.yml`.
  - `AS15-ns_kodev` ALREADY completed at `agent/runs/1217-100309-AS15-ns_kodev-fast`:
    - Fixed `ns_108` (`"네, 선생님." + "김, 오늘 밤은 우리가 부담이야."` -> `"네, 킴 씨, 오늘 밤은 우리가 부담입니다."`) and `ns_117` (`"오, 정말 감사합니다, 킴 씨."`).
    - However, merging `ns_010` (`"Mild is... mild is good."`) caused Hy-MT2 to transliterate `Mild` as `미들/마일드`, giving overall `ns_kodev` COMET `-0.0022 [-0.0068, +0.0004]` n.d., BLEU `+0.039`, `laal_ms +45 ms`.
- **What to do**:
  - Either test **abbreviations-only** (without suppressing `...`, which only hurt `ns_010` while `Mr.` clearly fixed `ns_108` + `ns_117`!) OR run `v3_devlong` + `v3_ko_devlong` / close `AS-15` quickly (reverted or kept) so you don't spend too long on a ~3-item edge case before tackling the huge levers below.

### Step 2: **`CP-09` + `CP-05` — Direction-Aware Korean Clause-Snap + Bounded Max-Wait Commit Controller** (HIGHEST LATENCY LEVER)
- **Evidence from our `LANG-GUARD` audit**:
  - `CP-02d` slashed `v3_devlong` (`ko->en`) LongYAAL by `-1756 ms` (`6858 -> 5102 ms`) and `v3_en_testlong` by `-480 ms`, **BUT**:
    1. On `v3_ko_devlong` (`en->ko`), `lcp` fired only **34 times** (vs 77 on `ko->en`), cutting only `-331 ms` (and `-33 ms` on held-out `v3_ko_testlong`). Why? Korean is agglutinative (~0.65 어절 per English word), so `min_emit_words: 3` + `mask_k: 2` demands 5 agreed Korean 어절 (~9–10 English words) before a comma, AND Korean clauses frequently end in connective endings (`요`, `죠`, `다`, `까`, `는데`, `지만`, `니까`, `면서`, `해서`, `하고`, `하면`, `거든`, `잖아`) without commas!
    2. On BOTH directions, comma-free monologues wait **14+ seconds** (`Ux-TMWnmntM@360.8s`, `8oL03cm1kMc@14.0s`; 87 non-LCP emits >=12 words on `v3_devlong`, 60 on `v3_ko_devlong`) because `clause_snap=True` refuses to emit without `[,;:.?!]`.
- **Concrete design** in `core/pipeline/revise.py` (opt-in settings, default off):
  - `ko_clause_snap: true` (`CP-09`): when `target == "ko"`, treat Korean clause-ending suffixes (`요|죠|다|까|는데|지만|니까|면서|해서|하고|하면|거든|잖아` on words len >= 2) as valid clause-snap boundaries alongside `[,;:.?!]`, and scale `min_emit` to `max(2, min_emit - 1)` + `mask_k=1` when snapped to a boundary.
  - `max_wait_words: int = 0` (`CP-05`, e.g., `10` for `en` / `7` for `ko`): when `safe_len - len(spoken) >= max_wait_words` and no clause punctuation/ending exists, emit `agreed[:-mask_k]` trimmed back past any dangling English function words (`the, a, an, to, of, in, on, at, for, with, by, from, and, but, or, so, that, which, who, is, are, was, were, be, have, has, had, do, does, did, will, would, can, could, should, my, your, his, her, their, our, not, as, if, when, while, because, into, about, like, very, really, just, i, we, they, he, she, it, you`).
  - Because `force_prefix: true` (`TR-09`) is active, Hy-MT2 continues seamlessly from the emitted tokens with zero duplication/rewriting.
  - Test as two clean separate experiments (or one knob at a time: `CP-09` first, then `CP-05`) on `v3_devlong` + `v3_ko_devlong`, confirm on T3 `v3_en_testlong` + `v3_ko_testlong` + real-time `ns_devlong-rt`.

### Step 3: **`PX-01` — Non-Blocking Async Speculative MT in `cascade:revise`** (HIGHEST REAL-TIME LATENCY & RTF LEVER)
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
