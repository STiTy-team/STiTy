# Idea 21: decode when a word ends

**Result: rejected.** Nothing was built. Even with perfect knowledge of where words end, the gain is under the mark.

400 s of speech from northstar scenes 2 and 5 and two V3 dev talks. Word ends came from aligning the whole segment afterwards, and were "seen" 0.1 s after the word ended, which is better than any live detector.

| Clock | Decodes | Words confirmed, against today | Word errors, same scale |
|---|---|---|---|
| Every 0.5 s (today) | 822 | | 813 |
| The same, shifted by 0.25 s | +1% | .002 s earlier | 807 |
| Word ends, 0.3 to 0.8 s apart | −5% | .075 s earlier | 805 |
| Word ends, 0.4 to 0.7 s apart | −10% | .059 s later | 807 |
| Word ends, 0.4 to 0.9 s apart | −18% | .153 s later | 805 |

The mark was .08 s at the same number of decodes. The third row misses it by little, but it is the best case and a live detector would lose part of it.

The last column counts all 1,507 reference words, including those in speech segments the test left out, so only the differences between rows mean something.

A side result: decoding at word ends with 18% fewer decodes costs .15 s and no words. That could matter on a machine whose GPU can't keep up.

Material: `/mnt/T7/skkai/scratch/idea21/`.
