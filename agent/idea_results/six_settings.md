# Settings that change nothing

**Five settings can go: removing each alone leaves the word errors identical on both dev sets.** The joint run decides. The sixth, speaker names, was not really tested.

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
- **Speaker names: this test was void** (ledger 252). The benchmark ignored the setting, so both runs were the same system. They show chance instead: COMET differs by up to .012 and 115 of 501 translations are worded differently. The real test: `/mnt/T7/skkai/scratch/speakers/PASS_MARK.md`.
- Without the cuts at linking words three very long Korean lines appear on V3, from people who talk without a pause.
- All runs fed the sound fast, so they say nothing about delay. The joint run has a real-time part for that (`/mnt/T7/skkai/scratch/simpler/PASS_MARK.md`).
- Older experiment configs still use these settings, so their code stays until those configs are retired.
