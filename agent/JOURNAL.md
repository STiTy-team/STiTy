# Agent journal (newest on top)

## 2026-12-14 — DS-06 fast screening pacing

Preflight: GPU idle (137 MiB), one job at a time, $0.

Looked at: bench/__main__.py, core/utils/audio.py, core/pipeline/cascade.py + stages.py, the Cohere transcriber
and worker, silero VAD, the local Hy-MT2 translator. Believed: the real-time sleep only adds waiting. Found:
the bench awaits each 200 ms chunk (VAD, Cohere request/reply, inline translation) before the next; Cohere's
hop/poll/endpoint and silero's windows count samples; no timeouts or time-based polling in the path. Only
`timing.elapsed` (committed/translated_elapsed_sec) reads the wall clock, so only `*_ca_ms`, `avg_fsl_sec`
and wall time depend on pacing.

Change: `STITY_BENCH_PACE=fast` (default `realtime`) skips the sleep; `summary.json` `pacing.pace` records
it; bench_local.sh appends `-fast` to the tag. Unit test core/utils/test_audio.py.

Ran: `agent/runs/1214-205902-DS-06-gpu-dev30-fast` vs `1214-202158-B0-P-dev30-en`: 0/30 items differ
(originals, translations, commit reasons, decision audio times, 53 segments, per-item WER/CER, 17 COMET
sentences). laal_ms/yaal_ms/token_emission_ms identical; laal_ca_ms -1105 (meaningless). Wall 287 s -> 59 s.
Device variants (fast): Cohere CPU fp32 + Hy-MT2 GPU 135 s, both CPU 282 s, both also 0/30 differing.
GPU for both is fastest; the CPU configs are timing records, not baselines.

Now believe: quality screens can run fast; latency claims need real-time runs on both sides. Next: AS-02.

## 2026-12-14 — v0-full, B0-P dev30 x2, AS-01 audit

Preflight: GPU idle (137 MiB) before each job; one GPU job at a time; $0 spent.

v0-full (`agent/runs/1214-201530-v0-full-B0-P-items-en`, 120 items): status ok, COMET 0.707 (ko items
only; en→en is skipped), WER 0.199 (en 0.131, ko 0.268). diagnose.py and compare.py ran as written; I
added `--ids` to diagnose.py so the held-out items never reach its output (`agent/diag/v0-full-items-en.json`
is dev only). make_report.py gained an optional `tables` list.

B0-P dev30 (`agent/runs/1214-202158-B0-P-dev30-en`, r2 `agent/runs/1214-202643-B0-P-dev30-en-r2`): COMET
0.7354, WER 0.238 (ko 0.306, en 0.170), CER 0.123, 1.77 segments per item, commits dot 88.7% / vad 11.3% /
finish 0, laal_ca_ms 3612, RTF 0.17, peak 4.66 GB, wall 287 s per run. Noise floor: the two runs are
text-identical (greedy decoding); laal_ca_ms +3 ms [-4, +10]. compare.py calls avg_fsl_sec (+3 ms) and
token_emission_ca_ms (+6 ms) "worse" between identical runs, so wall-clock deltas under ~20 ms are noise.

AS-01 (`reports/AS-01.html`): offline Nano decode of every dev item span (`agent/offline_cohere.py`,
`agent/as01/offline_dev.jsonl`) plus a replay of the worker's LocalAgreementStream at the run's VAD flush
times; the replay equals the bench transcript on 89/89 items, so the replay's step log stands in for the
missing worker events. What I believed: words are lost between confirmations. What came out: they are
not, at item level. Streaming vs offline: 4 of 979 words differ as losses, none from agreement; trims,
hard cuts and [DEGENERATE] drops never fire (items < 20 s). The real problems:
- `<|unklang|>` decoding also hits item-level runs: bench passes [ko, en] to every item, so
  `start()` sets language "". 6 of 50 ko items come out in Japanese, Chinese or Vietnamese script
  (16 words), and the translator turns them into content never said ("Ah, it's a tail."). Decoding
  with the item's language fixes all 6 offline. (Correction to my earlier note that this only shows
  in longform runs.)
- Item spans: ns_030 starts inside 사백오십 (aligned at 0.00 s); with 1 s of earlier audio Nano hears
  "450명이면". 7 words over 6 items lost to item boundaries, plus 2 items carrying the previous item's
  tail. A dataset issue; it disappears in longform.
- Leading fillers (음, 아, oh, um) dropped in 17 items, offline too: model, low harm.
- Not loss but splitting: 24 of 86 dot-commit boundaries are not sentence ends in the offline decode,
  21 of them from endpoint steps, which accept every word (half of all words skip agreement) including
  a period the model writes at a pause. Fragments ("부정님 이거 절대 안." | "지세요.") are mistranslated
  or replaced by a repeat of the previous sentence (ASK #1).
- Nano returns nothing for a 10.5 s span that opens with 2.8 s of silence (ns_001, offline). The stream
  avoided it but misheard the first word; offline from VAD start gets it right.

Missing log fields: the worker reports no per-step events (endpoint firing, trim, hard cut, degenerate
drop) and /tmp/cohere-worker.log has no timestamps or item ids, so none of these can be attributed from
a bench run alone; the replay script is the workaround.

Next: AS-02, language-constrained decoding when several languages are configured (6 items / 16 words on
dev). Then endpoint false breaks (21). A longform audit for trim and hard-cut paths.

## 2026-12-14 — T0 smoke

Run `agent/runs/1214-195558-t0-B0-P-smoke` (pipeline `asr.cohere-nano+mt.hy-mt2-1.8b@v2`; v1 failed: the
bench env has no bitsandbytes and `local` defaults to 4-bit, so v2 sets `quant: none`). Peak GPU 4.8 GB of
6 GB, RTF 0.22. COMET 0.742, WER 0.083 on 3 items. Gate: no errors or empty outputs, CER ok, length gate
fails on ns_030 (0.62: "사백오십 명이면" never confirmed, so the number 450 is lost). ns_001: first word
misheard ("어 재우세요"), and the second commit's translation repeats the earlier sentences because `local`
always passes one previous turn as Hy-MT2 background (agent/ASK.md #1). Item-level runs set the language
per item, so the empty-language weak spot only shows on longform/mixed runs.

Next: full item-level baseline (running), split by scene, AS-01 audit.

## 2026-12-14 — bring-up

Preflight: branch `agent/main` from `experiment/loop` @ `28e5e8e` (the commit the prompt was written
against, so its repo facts hold). GPU idle, 51 GB free on /home (at the 50 GB floor; prune runs early).
Settings in `agent/SETTINGS.md`.

Looked at: `core/components/transcription/cohere/{transcriber,worker}.py` in full. Weak spots the prompt
lists are visible in code: `start()` sets `language=""` when both ko and en are configured, so the worker
decodes with `<|unklang|>` and every `Transcribed`/`Partial` has an empty language; hard cut at
`min(window+10, 34)` s re-decodes the head without the forced prefix; endpoint is an energy test relative
to the window's own 10th percentile.

Ran: T0 smoke, B0-P (`asr.cohere-nano+mt.hy-mt2-1.8b`) on `northstar_ko+en-en_smoke` (ns_001, ns_002, ns_030).

Next: T0 gate, then item-level baseline over all 120 items to split by scene (6.2), then the AS-01 audit.
