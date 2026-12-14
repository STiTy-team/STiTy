# Agent journal (newest on top)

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
