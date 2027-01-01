# Idea 11: fewer wrong-person translations

**Result: show the translator 10 earlier turns instead of 2. A note about Korean grammar did not help.**

Two judges without context read 311 Korean lines of dev output: 39 serious errors, 18 of them the wrong person. One wrong guess ("so he was an expert") enters the context of the next line and is repeated.

All rounds: same saved source lines, DeepSeek, blind judges, order shuffled, pass mark written before each round (`/mnt/T7/skkai/scratch/idea11/PASS_MARK.md`).

| Round | Arm against 2 turns | Better : worse | Serious errors |
|---|---|---|---|
| 1, dev, Korean to English | Korean note | 18 : 15 | 27 to 25 |
| | 6 turns | 40 : 16 | 27 to 12 |
| | note and 6 turns | 41 : 13 | 27 to 15 |
| 2, chaos, Korean to English | 6 turns | 28 : 11 | 22 to 17 |
| | 10 turns | 34 : 10 | 22 to 11 |
| 2, dev, English to Korean | 6 turns | 22 : 8 | 9 to 8 |
| | 10 turns | 25 : 11 | 9 to 4 |
| 3, held-out, Korean to English | 10 turns | 31 : 15 | 13 to 8 |
| 3, held-out, English to Korean | 10 turns | 34 : 16 | 14 to 7 |
| 4, whole live pipeline, dev, Korean to English | 10 turns | 35 : 14 | 16 to 14 |

- Reply time is the same: p50 0.42 s, p90 0.63 s.
- Price per call doubles: $0.0093 to $0.0189 for 539 lines.
- The chaos clips repeat the dialogue of round 1, so round 2 into English was not independent. Round 3 is.
- Rounds 1 to 3 translate finished lines. Round 4 is the alpha bench run: lines spoken early 17 : 8, whole lines 18 : 6, word errors and delay unchanged, COMET .7900 to .7957 (ns) and .7892 to .7957 (v3).
- **Wrong-person errors are not solved.** They fell from 14 to 5 in round 1, but rose from 4 to 8 in the live run. The gain is in translation quality overall.
- A first live sheet was thrown away: the script that built it dropped pieces marked `early`, so some lines looked empty.
- The Korean note was one fixed paragraph in the instructions.
- The cue per line (who the left-out subject is, guessed from the ending and the turn before) is rejected: right on 24 of 35 lines where it speaks (69%, needed 85%), and it speaks on 23% of the 152 lines without a subject (needed a third).
- No other number of turns was tried on held-out.

## 20 turns, and "keep the person open" (2 January)

**Result: neither goes in; 10 turns stay.** Finished lines of the open field recordings, blind judges.

| Round | Arm against 10 turns | Better : worse | Serious errors | Wrong person |
|---|---|---|---|---|
| 1, 300 lines into English | 20 turns | 22 : 10 | 19 to 15 | 11 to 8 |
| | 10 turns and the sentence "keep the person open if the talk does not show who is meant" | 13 : 15 | 19 to 23 | 11 to 11 |
| 2, 360 new lines into English | 20 turns | 24 : 20 | 13 to 16 | 4 to 7 |
| 2, 170 of the 387 changed lines into Korean | 20 turns | 33 : 24 | 4 to 6 | 0 to 1 |

Round 1 met its mark with small counts, so round 2 was asked for before any change. It did not hold.
Material: `/mnt/T7/skkai/scratch/who/`.
