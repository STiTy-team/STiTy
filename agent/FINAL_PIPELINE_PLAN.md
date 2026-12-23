# Final pipeline plan (user decision, 2026-12-23)

Protected: experiment loops read this file but do not edit, move or delete it. Only the user changes the plan.

## Decision
- The server (`server/`) and the mobile app (`mobile/`) stay as they are while the experiment loop runs.
- When the loop is finished and its result clearly beats the baseline by a large margin, the user creates one single
  pipeline, which is used for the final presentation.
- Until then the loop keeps improving performance as much as possible.

## To do at that point, not before
1. Confirm with the user which baseline counts and what margin is "large". Candidates: the first agent baseline
   `asr.cohere-nano+mt.hy-mt2-1.8b`, or the team's shipped `asr.qwen-seg-en+mt.qwen3.5-4b`.
2. Compare that baseline and the final candidate on the same data, held-out sets included, with intervals.
3. The user makes the single final pipeline from the winning settings.
4. Server and app support for unclear lines: the pipeline marks a doubtful line with `unclear: true`. Suggested handling:
   show it in a lighter style and do not speak it. Neither the server nor the app reads the mark today, so such lines
   would be spoken like any other.

## Where the current best is
`agent/HANDOFF.md` section 1 names the current mainline, `agent/ledger.jsonl` holds every result.
