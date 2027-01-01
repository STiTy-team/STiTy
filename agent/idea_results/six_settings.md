# Six settings that change nothing

**Each of the six can go: removing it alone leaves the word errors identical on both dev sets.** The joint run without all six decides.

| Removed | northstar word errors | COMET | V3 word errors | COMET |
|---|---|---|---|---|
| nothing (alpha 4) | 0.1149 | 0.7987 | 0.1383 | 0.7999 |
| Cuts at unmarked sentence ends | 0.1149 | 0.7912 | 0.1383 | 0.8057 |
| Second hearing of unsure lines | 0.1149 | 0.7883 | 0.1383 | 0.8023 |
| Cuts at Korean linking words | 0.1149 | 0.7883 | 0.1383 | 0.8054 |
| Holding back the last two words | 0.1149 | 0.7863 | 0.1383 | 0.8016 |
| Release after four waiting words | 0.1149 | 0.7933 | 0.1383 | 0.8034 |
| Speaker names in the translator's context | 0.1149 | 0.7869 | 0.1383 | 0.8060 |

- COMET moves by up to .012 between runs in both directions, without a pattern: lower on northstar, higher on V3.
- **Speaker names** were meant to prevent wrong persons, which COMET barely notices. In 46 of 197 sentences the person words differed. A blind judge without any background found 2 wrong persons with the names and 2 without.
- Without the cuts at linking words three very long Korean lines appear on V3, from people who talk without a pause.
- All runs fed the sound fast, so they say nothing about delay. The joint run has a real-time part for that (`/mnt/T7/skkai/scratch/simpler/PASS_MARK.md`).
- Older experiment configs still use these settings, so their code stays until those configs are retired.
