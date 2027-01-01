# Idea 16: a small sentence model that says when the meaning is settled

**Result: rejected.** The model can tell how much of a sentence is still missing, but that does not say which early translation is safe to speak.

- **Candidates:** 705 drafts of Korean lines (northstar and V3 dev), each without its last two words, before anything of the line was released. 47% of them are how the finished line really starts.
- **New signal:** multilingual-e5-small reads the unfinished line. A small layer, trained on 5,000 film subtitles and not on these recordings, predicts how far the finished sentence still is. On unseen subtitles the prediction fits well (correlation .78). Reading a line takes 2.5 ms on the CPU.

| Signals | AUC |
|---|---|
| Agreement of two drafts, length, hearing confidence, kind of ending | .657 |
| The same and the sentence model | .651 |
| The sentence model alone | .532 to .542 |

The mark was +.03. "Safe" here means the same words as in the finished line. A different but equally good wording counts as unsafe, so the numbers say nothing about harm, only about predicting the wording.

Material: `/mnt/T7/skkai/scratch/idea16/settled.py`.
