# Additions: sentences nobody said after early pieces

**Result: no change. A better request removes the sentences the translator makes up, but two of the four marks are missed by a little.**

## How often

Replay of the recorded recognizer output (northstar, V3 and chaos dev, field dev) with the real cloud translator. 875 foreign lines had early pieces. Blind judges without context read each line twice, in different batches: as shown with pieces, and as a plain translation of the whole line.

| | with pieces | plain |
|---|---|---|
| says something the source does not | 31 (3.5%) | 1 (0.1%) |
| says something twice | 38 | 0 |
| leaves something out | 10 | 0 |

So the early pieces cause it, not the translator as such.

## Why (the 31 lines, read by hand)

| Cause | Lines |
|---|---|
| Nothing was left to say: the clause was already spoken, and the translator was asked what comes next. It nearly always answers with a new clause instead of "-". | 12 |
| The phrase was unfinished, and the translator guessed its end. | 5 |
| The piece was right for the words heard then; the recognizer took those words back later. | 14 |

The three cases from the field run:

- `DK7Phwxgago` 109 s: nothing left. The whole line had been spoken; the finishing request still got a new sentence.
- `eBTWD7Zh-AA` 26.6 s: nothing left. The clause "crecí en el lado mexicano," had been spoken, and a draft asked for its continuation.
- `vS68UfVEe5U` 24 s: unfinished phrase. The draft ended in "lo que en ese momento era una"; the guess was spoken, and the line was then cut before those words.

## What was tried

| Request | Outcome |
|---|---|
| Spoken part given as the start of the model's own answer | Unusable: the provider returns unrelated text. |
| "Write the whole translation, beginning with exactly these words" | Removes the made-up clauses; about 40 ms slower per request with pieces. Full replay; not judged. |
| "Write only the end of the whole translation, beginning with its last words (three)" | Removes them too; 7 ms slower (median), 20 ms (mean), 115 timed pairs. Judged below. |
| Finish without asking when a spoken clause covers the line | Applies to 2 of 877 lines. Not worth the code. |

## The last-three-words request against the marks

374 lines with pieces: all of chaos and northstar dev, parts of field and V3 dev. The replay stopped at the spending limit, so lines after a talk's first unanswered request are left out.

| Mark | Before | After | |
|---|---|---|---|
| Invented content at least halved | 11 | 6 (-45%) | missed by one line |
| No more missing content (A/B, 237 changed lines: which one leaves out more) | 11 | 4 | met |
| COMET not lower by more than .005, northstar | .7959 | .7920 | met |
| COMET, V3 dev | | not measured | open |
| Requests at most +5% | 2,321 | 2,327 | met |
| Average delay not higher | 147 ms | 151 ms | missed by about 4 ms |

- Said twice: 15 to 6. Lines preferred by the judges: 54 after, 48 before, 135 equal.
- All six lines that remain are words the recognizer took back. No request can cure those.
- 11 against 6 lines is few: only 7 lines got better and 2 worse (p = .18).
- The whole-translation request on complete talks: northstar COMET .7959 to .8024, V3 dev (2 of 4 talks) .7871 to .7835.

## If this is taken up again

About half of all invented content comes from words that are spoken before the recognizer is sure of them. That part needs a rule about when a piece may be spoken, which costs delay.

Spending: $0.498, 17,000 requests.
