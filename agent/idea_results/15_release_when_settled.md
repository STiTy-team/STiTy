# Idea 15: release a translation when its meaning has settled

**Result: closed.** There is about 1 s to win per piece, but nothing tested can tell the safe early translations from the others.

1. **Room to win:** yes. The finished wording is on record about 1.0 s before it is released (stop mark: 0.15 s).
2. **Simple earlier rules:** the pieces start differently from the finished line in 9% to 67% of cases.
3. **Re-scoring with Hy-MT2:** how likely the held translation stays under the newest words and under four imagined endings. 705 drafts of Korean lines, 47% good, model never trained on the recording it is tested on:

| Signals | AUC | Released with at most 5% wrong | with at most 10% wrong |
|---|---|---|---|
| Agreement, length, hearing confidence | .533 | 0 | 0 |
| and four imagined endings | .677 | 2 | 10 |
| everything, with the newest words | .733 | 1 | 1 |

The mark was +.03 AUC and more releases at 5% wrong. The signals are real, but 1 or 2 releases in 705 are of no use.

4. **Patience rule:** after 3 s, speak two thirds of what two drafts agree on. 25 of 311 lines start earlier, 3 of them wrong, .15 s on average over all lines. The pieces are openers such as "But, uh, I also".

"Wrong" means other words than in the finished line. Many differences are harmless rewordings, so a rule judged by meaning could release more. That needs labels from a judge and is not tested.

Not tested: telling the translator to put topic, time and place first, and clause endings that can continue in Korean.

Material: `/mnt/T7/skkai/scratch/idea15/`.
