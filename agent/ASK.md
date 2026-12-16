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

## 3. AS-EP: turn off the Cohere energy endpoint? (answered 2026-12-15: yes, quality first; adopted, see bottom)

`endpoint_silence_sec: 0` (config `asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0`, branch `agent/rejected/AS-EP`) stops the
stream from cutting sentences into fragments: false sentence breaks 18 -> 2 (northstar dev), 308 -> 28 (v3 dev); COMET
v3 dev ko->en +0.006 [+0.002, +0.010], en->ko +0.042 [+0.030, +0.053]. It costs latency: real time laal_ca +632 ms
[357, 972] (dev30), longyaal_ca +223 ms (two v3 videos), so rule 6.4.2 (+150 ms) fails. Options: (a) accept the delay
for fewer invented fragments, (b) keep 0.6 s and first try to win the latency back (hop 0.5 s with the endpoint off),
(c) keep as is. Report: reports/AS-EP.html.

Update 2026-12-15 (AS-03, quality-latency curves, reports/AS-03.html): the latency cannot be won back for free with a
shorter hop. Curve B (endpoint off, hop 1.0 / 0.7 / 0.5 / 0.3) against the mainline, fast audio clock + real time on an idle machine:

| point | real-time laal_ca vs main (ko->en / en->ko, dev30) | v3 breaks/min | COMET v3 ko->en / v3 en->ko / northstar / v3 longform |
|---|---|---|---|
| main (endpoint 0.6 s, hop 1.0) | 0 / 0 | 9.1 | 0.762 / 0.819 / 0.736 / 0.764 |
| off, hop 1.0 | +557 / +553 ms worse | 0.8 | +0.006 / +0.042 / +0.000 / +0.005 |
| off, hop 0.7 | +73 / +175 ms n.d. | 2.1 | -0.002 / +0.043 / -0.013 worse / -0.011 worse |
| off, hop 0.5 | -476 / -623 ms | 5.6 | -0.018 / +0.037 / -0.035 / -0.036 (worse except en->ko) |

Short hops bring the breaks back: two decodes inside one pause agree on the period the model writes there. At matched
latency curve B is at or above the mainline on v3 (+0.002 ko->en, +0.009 en->ko, 4-6x fewer breaks) but below it on the
northstar recording (-0.018). No point meets all of 6.4, so nothing is merged. My recommendation: keep (c) for now and let
AS-04 (do not let agreement confirm a sentence-final mark at the hypothesis tail until a later word or a VAD flush) try to
get hop 0.5-0.7 latency without pause breaks; if you prefer fewer invented fragments today, (a) off + hop 1.0 costs ~+0.55 s.

Update 2026-12-15 (AS-04, reports/AS-04.html): holding a sentence-final mark at the hypothesis tail until a later word or a
VAD flush (setting `hold_sentence_end`, branch `agent/rejected/AS-04`) removes the pause breaks at any hop, but does not
win the latency back:

| point | audio-clock laal vs main (v3 ko->en / en->ko / northstar) | real time dev30 laal_ca (ko->en / en->ko) | v3 breaks/min | COMET v3 ko->en / en->ko / northstar / v3 longform | RTF (rt) |
|---|---|---|---|---|---|
| main | 0 / 0 / 0 | 0 / 0 | 9.1 | 0.762 / 0.819 / 0.736 / 0.764 | 0.147 |
| hold, off, hop 0.5 | +734 / +1483 / +166 n.d. | +247 / +224 n.d. | 0.47 | +0.010 / +0.043 / -0.031 worse / +0.007 n.d. | 0.227 |
| hold, off, hop 0.7 | +884 / +1547 / +334 | - | 0.41 | +0.008 / +0.039 / -0.012 n.d. / +0.009 | - |
| hold, off, hop 1.0 | +1103 / +1611 / +669 | - | 0.38 | +0.009 / +0.041 / -0.004 n.d. / +0.010 | - |
| hold, endpoint 0.6, hop 1.0 | +1097 / +1476 / +672 | - | 0.50 | +0.010 / +0.041 / -0.006 n.d. / +0.010 | - |

Given more audio, Nano drops most of its own sentence-final marks, so commits move to the VAD flush (fewer, longer units).
Where latencies overlap the hold points sit at or below curve B. My recommendation is unchanged: keep (c) for now; if
you prefer fewer fragments today, (a) endpoint off + hop 1.0 (~+0.55 s) is still the cheapest way. Next I would try a
bounded hold (AS-05: a held mark becomes final after surviving k more decodes), which spans the line between B and AS-04.

Update 2026-12-15 (user decision, quality first): adopted. T3 on v3 test (fast, items): COMET ko->en +0.019 [+0.010, +0.028]
better, en->ko +0.000 [-0.009, +0.009] n.d.; WER en -0.035, ko -0.035 (both better); wrong script 2->2, duplicates 1->1,
false breaks 145->86; audio-clock laal +647 ms (ko->en) / +352 ms (en->ko); one empty item (0->1). Mainline is now
`asr.cohere-nano+mt.hy-mt2-1.8b_lid_ctx0_ep0`.

## 4. ASR-2B: Cohere Transcribe 2.0 (2B) needs more GPU or an API (resolved 2026-12-17 via 4-bit NF4 quantization)

Cohere 2.0 instead of Nano is the clearest quality win of the screening batch: v3 dev COMET ko->en +0.016 [+0.006, +0.027]
better, Korean WER -0.036 [-0.058, -0.017] (v3) and -0.086 [-0.155, -0.034] (northstar) better, meaning_asr items 12->5,
fixes 부장님 -> 부당님. On the 6 GB card it only fits with Hy-MT2 on the CPU, where a translation takes 5.0 s median
(9.1 s p90; GPU 0.29 s), about +4-5 s computation-aware delay. 2.0 on the CPU with Hy-MT2 on the GPU is slower still
(3.3 s per 20 s window at hop 1.0, cannot keep up). Options: (a) an API key for translation (or ASR) so 2.0 keeps the
GPU, (b) a larger GPU, (c) keep Nano. Report: reports/ASR-2B.html.

Update 2026-12-17 (user approved installing `bitsandbytes`, kept $0 budget): solved via 4-bit NF4 quantization (`ASR-2B-Q4`).
Cohere 2.0 4-bit (1.5 GB) + Hy-MT2 1.8B 4-bit (1.2 GB) fit together in ~2.7 GB VRAM on the 6 GB GPU (RTF 0.21-0.28, translate p50 ~0.4 s)
and deliver +0.0166 pooled dev ko->en COMET, -0.086 / -0.038 ko WER, +0.0098 v3 devlong COMET, and clean T3 confirmation (wrong_script 2->0,
meaning_asr 10->5, omission 8->4, empty 1->0). Adopted as new mainline (`reports/ASR-2B-Q4.html`).

