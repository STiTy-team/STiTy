# Idea 10: a second recognizer

**Result: rejected, as a second reader and as a sign of doubt.**

391 turns of northstar dev and chaos dev, exact boundaries, language given. Upper limit first, so models larger than the CPU ones in the plan.

| | Cohere | Qwen3-ASR-0.6B | Whisper large-v3-turbo |
|---|---|---|---|
| Letter errors, northstar / chaos | .091 / .132 | .110 / .185 | .163 / .208 |
| Turns read (20% errors or less) of the 38 Cohere fails (over 50%) | | 0 | 0 |
| Right word, of 140 words Cohere gets wrong on northstar | | 26 | 17 |
| Where they differ: second better / Cohere better | | 69 / 161 | 66 / 173 |

The mark was 6 of 38 turns or a quarter of the words. Qwen3-ASR-1.7B did not fit on the GPU and was not run.

## As a sign of doubt

Does disagreement between two recognizers reveal a wrong line better than the confidence the pipeline already has? No. AUC for telling right lines (20% letter errors or less) from wrong ones (over 50%), Korean and English:

| | Northstar + chaos dev | V3 dev, clean and with cafe noise |
|---|---|---|
| Confidence, as in the pipeline | .944 | .948 |
| Agreement with SenseVoice small (CPU, 9 of 10 turns within 0.27 s) | .941 | .939 |
| Agreement with Whisper large-v3-turbo | .950 | |
| Agreement with Qwen3-ASR-0.6B | .907 | |
| Confidence and SenseVoice added up | .956 | .945 |

None of the gains is clear of chance. The present limit for an unclear line (-0.25) finds 20 of 31 wrong turns on northstar and chaos and 14 of 18 on V3, with 2 right turns flagged in each.

An earlier version of this note and ledger 213 gave confidence .741. That was an error in the test script: it averaged token counts into the score.

Material: `/mnt/T7/skkai/scratch/idea10/`.
