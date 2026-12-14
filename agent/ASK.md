# Open questions for the team

## 1. `local` translator always sends one previous turn as context (possible effect on past `noctx` results)

Evidence: `core/pipeline/cascade.py` passes `said_so_far` to every translate call; `LocalTranslation`
(`core/components/translation/local.py`) has no `context_turns` setting; `LLMTranslator.context_window`
defaults to 1, and `HyMTTranslator` then uses the model card's `[Background Information]` prompt.
So configs described as "no context" with `translation: local` + Hy-MT2 (e.g.
`asr.qwen-seg-koen+mt.hy-mt2-1.8b_seg-noctx`) still give the model one earlier turn (except when the
text looks like a fragment).

Observed harm (T0, `agent/runs/1214-195558-t0-B0-P-smoke`, ns_001): the commit "네, 이쪽으로 앉으세요."
was translated as "Yes, please sit here. How many people are there? There are five people. We have
made a reservation for Kim Tae-ho." — the 1.8B model translated the background too, so earlier
content would be spoken twice.

Recommended answer: add a `context_turns` setting to `local` (default unchanged, so old runs stay
comparable), run it as its own experiment, and re-check any past `noctx` + Hy-MT2 conclusion. I have not
changed anything.
