# Idea 1: number check by rule

**Kept.** On in the alpha profile (`number_check: true`), off everywhere else. Ledger 202.

## What it does
- `core/components/translation/number_check.py` reads the source strictly (only quantities it is sure of) and the translation generously (any value it could mean). A line fails when a sure source quantity has no counterpart.
- On a failure the line is translated once more with its numbers written as digits (물냉셋 비냉 둘 -> 물냉 3 비냉 2). This worked better than telling the model which number it lost, and it also works for Hy-MT2, which takes no notes.
- The check runs on every draft before any of it is spoken. An unrepaired draft is held. Each missing number gets two tries per line, 1.5 s each at most, then the line goes out as it was. Nothing is ever appended to the text.
- A bug in the check can never block a line.

## Numbers
| Test | Result | Pass mark |
|---|---|---|
| False alarms on human reference pairs, unseen half (437 lines) | 2 (0.46%) | 2% of lines |
| One number changed on purpose, unseen half | 43 of 51 caught (84%) | 80% |
| Replay of saved recognizer output, 226 lines | lines that lost a number 4 -> 1 | |
| Extra translation calls in that replay | 10 on 1,065 (+0.9%) | |
| Correct lines changed in that replay | 0 | 0 |
| Blind judge without context, 4 changed pairs | 4 of 4 for the checked version | |

The unseen half was scored more than once while later defects were fixed. Its text was never read.

The first version flagged 32 of 134 correct reference lines with numbers and read 만 오천 as 5,000. In the older saved runs 13 of 20 flagged lines had already been partly spoken, so a check on the final line alone is too late.

## Known limits
- Swapped numbers pass (2 kids, 3 dogs -> 3 kids, 2 dogs).
- A number spoken before the next one was heard cannot be taken back ("one or four months").
- A number the recognizer misheard is kept as heard.
- Only the server path has the check. The benchmark's own draft loop in `revise.py` ignores the setting; measure with `agent/replay_numbers.py`.
- Gains are small in number: 3 lines in the 226 replayed.
- One short live run of the alpha server: the order 물냉 셋, 비냉 둘 was played twice, caught and repaired both times before it was spoken. The repaired wording is still loose (the second time both dishes were called "cold noodles" apart from the broth).

## Next
- Compare each number with the noun it belongs to, to catch swaps.
- Use the same check on short spoken forms (Idea 2).
