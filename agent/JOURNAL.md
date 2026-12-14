# Agent journal (newest on top)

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
