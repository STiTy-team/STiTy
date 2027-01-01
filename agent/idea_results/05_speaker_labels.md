# Idea 5: better speaker labels

**Result: none of the tested changes passed, so nothing changed.** Switching off overlap detection (ledger 222) was the only change that helped: 438 of 575 lines now have the right speaker, up from 428.

## How it was tested

A run of alpha without overlap detection wrote down every voice sample and every decision. Replaying that log gives the same label on all 3,481 labelled steps, so variants can be compared without the GPU. After matching words to lines, the replay has 440 right lines of 576, and the real run 438.

Mark, set before any result: at least 8 more right lines, at most 2 broken per 8 won, the unseen half of chaos not worse, no more mixed labels. Variants were to be chosen on northstar and half of chaos (403 lines) and checked on the other half (173 lines).

| Change | Right, first part | Right, unseen part | Won / broken |
|---|---|---|---|
| Replay as shipped | 319 | 121 | |
| Keep the last label when a sample gives none | 322 | 126 | 14 / 6 |
| The same, and a new speaker only under .30 likeness | 325 | 130 | 30 / 15 |
| The same, match from .42 | 329 | 125 | 35 / 21 |
| The same, and the label from 1.5 s after the word was first heard | 330 | 125 | 44 / 29 |
| New speaker only after 2 samples | 315 | 120 | 43 / 48 |
| New speaker only after 3 samples | 295 | 110 | 50 / 85 |
| Merge speakers more alike than .6 | 314 | 126 | 18 / 18 |

## What it says

- Several changes add 8 to 15 right lines, but each breaks one line for every two it wins. On this little data that can be chance, and about 35 variants were tried, so the best one looks better than it is.
- Waiting for a second sample is worse. Short turns are common, and a new person's first line then gets someone else's label or none.
- Keeping the last label is the mildest change and the first to retry when more labelled recordings exist.

## Not tested

- Giving the voice model only stretches with one clear voice. That needs overlap detection, which costs more right lines than it has won so far.
- A separate voice profile per language.

Material: `/mnt/T7/skkai/scratch/idea5/` (`exact.py`, `exact2.py`, `trace_*`).
