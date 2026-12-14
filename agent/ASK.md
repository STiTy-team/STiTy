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

## 2. TR-CTX: switch the local translator to no context? (needs your call)

`context_turns: 0` (branch `agent/rejected/TR-CTX`, config `asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0`) removes every
unit where Hy-MT2 1.8B re-spoke the earlier turn (dev 6 -> 0 items, 5 -> 0 longform; held-out longform 2 -> 0) and
raises COMET on dev (+0.011 items, +0.028 longform, both significant), no latency or WER cost. It failed the held-out
rule on one axis: test item COMET -0.008 [-0.015, -0.001] on 22 sentences (held-out longform +0.034, n.s.); scenes 3-4
are already contaminated. Options: (a) accept 0 now, (b) wait for a fresh v3 held-out, (c) try a selective rule first.
Report: reports/TR-CTX.html. Past `noctx` + Hy-MT2 conclusions (ASK #1) were in fact 1-turn runs.

Update 2026-12-15 (T3-V3): on the clean v3 held-out videos TR-CTX passes 6.4.4 (no axis worse, duplicates 7->1 items, 14->1 longform, COMET +0.001 to +0.004 n.d. both directions); the keep stands, nothing to decide. Report: reports/T3-V3.html.

## 3. AS-EP: turn off the Cohere energy endpoint? (quality vs latency, needs your call)

`endpoint_silence_sec: 0` (config `asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0`, branch `agent/rejected/AS-EP`) stops the
stream from cutting sentences into fragments: false sentence breaks 18 -> 2 (northstar dev), 308 -> 28 (v3 dev); COMET
v3 dev ko->en +0.006 [+0.002, +0.010], en->ko +0.042 [+0.030, +0.053]. It costs latency: real time laal_ca +632 ms
[357, 972] (dev30), longyaal_ca +223 ms (two v3 videos), so rule 6.4.2 (+150 ms) fails. Options: (a) accept the delay
for fewer invented fragments, (b) keep 0.6 s and first try to win the latency back (hop 0.5 s with the endpoint off),
(c) keep as is. Report: reports/AS-EP.html.
