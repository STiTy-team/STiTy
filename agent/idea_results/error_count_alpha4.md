# What still goes wrong in alpha 4

Ledger 219. One blind reader (Claude, no knowledge of the project) read all 682 lines told to an English listener on northstar dev and V3 dev, next to what was really said.

**38 of 682 lines mislead the listener (5.6%), 9 of them seriously.** 39 more lose something small.

| Where it arose | Lines |
|---|---|
| Already misheard by the recognizer | 28 |
| Heard right, translated wrongly | 5 |
| Cut at a bad place | 5 |

| What kind | Lines |
|---|---|
| Meaning | 13 |
| Names and Korean terms (Ji-eun 5 lines, SRT, T-money, Paris Baguette, 태국어) | 11 |
| Wrong person | 4 |
| Invented | 4 |
| Question or statement swapped | 3 |
| Number | 2 |
| Negation | 1 |

- No important line was missing altogether.
- Better translation can reach about 5 lines, better cutting about 5. The other 28 need better hearing.
- Names: lists for the translator (ideas 6, 17) and for the recognizer (seq 190) were tried and not kept. Most of these names are in English lines, which an English reader gets without any translator.
- Waiting when a line closes on an unfinished Korean ending ("하게 돼서.", "말고는.") was counted and not built. It happened in 20 of 318 Korean lines; about 5 went on, the other 15 were natural ends and would have come about 3 s later.
- Limits: one reader; the line between "misleads" and "minor" is a judgement; a few reference lines look wrong themselves.

Table of all 77 lines: `/mnt/T7/skkai/scratch/judge-v4/findings.tsv`.
