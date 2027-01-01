# Idea 10: a second recognizer

**Result: rejected as a second reader. Disagreement between recognizers is a strong sign of a wrong line, and that is being tested separately.**

391 turns of northstar dev and chaos dev, exact boundaries, language given. Upper limit first, so models larger than the CPU ones in the plan.

| | Cohere | Qwen3-ASR-0.6B | Whisper large-v3-turbo |
|---|---|---|---|
| Letter errors, northstar / chaos | .091 / .132 | .110 / .185 | .163 / .208 |
| Turns read (20% errors or less) of the 38 Cohere fails (over 50%) | | 0 | 0 |
| Right word, of 140 words Cohere gets wrong on northstar | | 26 | 17 |
| Where they differ: second better / Cohere better | | 69 / 161 | 66 / 173 |

The mark was 6 of 38 turns or a quarter of the words. Qwen3-ASR-1.7B did not fit on the GPU and was not run.

Telling right lines from wrong ones in Korean and English (AUC): confidence .741, agreement with Qwen 0.6B .907, with Whisper .950. This was found while scoring, not planned.

Material: `/mnt/T7/skkai/scratch/idea10/`.
