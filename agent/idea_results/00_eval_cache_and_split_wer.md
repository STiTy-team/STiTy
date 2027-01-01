# Idea 0: Exact-Request Translation Replay Cache & Split WER / Unspoken Scorer

- **Commit:** `bafbbfcb` on `codeep` (ledger Seq 201)
- **Status:** Merged & verified (Claude Opus 5.6 code review + 5/5 unit tests + real `bench/runs` validation)

## What Was Built
1. **`core/components/translation/replay_cache.py` + `ApiTranslation` wiring:**
   - Opt-in (`STITY_MT_CACHE_PATH`, off by default in production) thread-safe SQLite WAL exact-request cache keyed by SHA-256 of canonical JSON `(model, messages, max_tokens, reasoning_effort, semantic_extra_body, allow_empty)`.
   - Excludes non-semantic routing metadata (`provider`, `usage`, `stream`, `stream_options`) so identical translation requests hit deterministically at `$0.00` API cost and `0` variance on unchanged lines.
   - Claude Opus 5.6 code review caught and fixed 5 real edge cases before merge:
     - Never caches `fallback_model` replies under `self.model`'s cache key.
     - Runs SQLite lookups/writes off the asyncio event loop via `asyncio.to_thread`.
     - Fails open on any serialization or SQLite error so live translation can never crash.
     - Resolves canonical DB path via `.expanduser().resolve()` and evicts closed handles from the process registry.
2. **`agent/eval_split.py`:**
   - Decomposes ASR WER into exact **`missing` (deletions)**, **`misheard` (substitutions)**, and **`added` (insertions)** rates and word counts using the repo's exact `bench/metrics` normalizers.
   - Reports `lost_items`, `unspoken_items`, `empty_mt_sents`, `unclear_records`, and `COMET raw` vs `COMET penalized (empty=0)` with strict `len(scores) == len(inputs)` alignment verification and unique row keying.

## Empirical Validation
- **`northstar-v3` devlong (`5,236` ref words):** `WER = 0.1197` decomposes into **`missing = 0.0124 (65)`**, **`misheard = 0.0271 (142)`**, and **`added = 0.0802 (420)`** — confirming **67% of all counted v3 WER errors are insertions/fillers**, not dropped or misheard speech.
- **`northstar-chaos` open-en devlong (`3,644` ref words):** `WER = 0.2184` flips to **`missing = 0.0779 (284)`**, **`misheard = 0.1029 (375)`**, `added = 0.0376 (137)`, with `empty_mt = 3` and `unclear_recs = 29`.

## Follow-Up Experiments Unlocked
- Every subsequent idea (`#1`, `#2`, `#3`, `#15`, `#17`, `#18`, leave-one-out pruning) can now be replayed with `STITY_MT_CACHE_PATH=/mnt/T7/skkai/cache/mt_exact.sqlite` to cut API variance on unchanged lines and track `Δmissing + Δmisheard` separately from harmless filler `Δadded`.
