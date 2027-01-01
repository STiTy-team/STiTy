# Alpha profile checked against hybrid

**Result: two features switched off in alpha (version 4): overlap recovery and quiet leveling.** The code stays; `overlap_recovery: true` or `quiet_leveling: true` under `transcription` switches them on.

Alpha failed its pass mark: it was to be no worse than hybrid. Word errors / translation score (COMET), one run each:

| Data | Hybrid | Alpha | Alpha without overlap recovery | Alpha without quiet leveling |
|---|---|---|---|---|
| Northstar dev | .1149 / .7958 | .1178 / .7900 | | |
| V3 dev | .1383 / .7933 | .1410 / .7892 | | |
| Chaos dev | .2200 / .8114 | .2296 / .8099 | .2261 / .8118 | .2268 / .7943 |

These ran before the change to 10 context turns.

**Overlap recovery.** On chaos it added 15 lines: 5 real, 1 repeat, 9 wrong or invented. Computing time per second of audio falls from .41 to .28 without it. Its own test (ledger 195) still stands: on Korean and English mixed at the same loudness it raised recovered words from 49% to 88%. It is worth switching on only where people really talk over each other for whole sentences. Interrupting the app's own voice uses the same separator, loads it when first needed (0.06 s) and still works.

**Quiet leveling.** Northstar dev made 18 dB softer, with pink noise at -60 dBFS, alpha without overlap recovery, 10 context turns:

| | Word errors | Letter errors | COMET |
|---|---|---|---|
| On | .1264 | .0745 | .7965 |
| Off | .1331 | .0809 | .7768 |

The mark was 1 point fewer word errors and the gain is 0.7, over four scenes, so it is off. This is a near miss in its favour, not evidence of harm: test it again on real quiet recordings before removing any code.

## Version 4 as a whole

| Data | | Word errors | COMET | Computing time per second of audio | Lines with the right speaker |
|---|---|---|---|---|---|
| Northstar dev | hybrid / alpha 4 | .1149 / .1149 | .7958 / .7987 | .27 / .32 | 80.5% / 79.2% |
| V3 dev | hybrid / alpha 4 | .1383 / .1383 | .7933 / .7999 | .32 / .32 | |
| Chaos dev | hybrid / alpha 4 | .2200 / .2200 | .8114 / .8157 | .29 / .25 | 74.2% / 72.5% |

Word errors are the same as hybrid to four digits on all three sets, so version 4 passes the mark. The hybrid runs used 2 earlier turns in the translator and alpha 4 used 10, which hybrid now has too; that explains a better COMET, not the profile.

Speaker labels are 10 lines of about 575 worse. The cause is `overlap_detection`: with it off, word errors stay identical (.1149 and .2200), COMET is .7991 and .8169, and 438 of 575 lines have the right speaker instead of 428, the same as hybrid. The mark was 8 more lines, so alpha 5 switches it off. It also saves computing time (.32 to .28 on northstar). Runs: `agent/logs/nodet.runs`.

Runs: `agent/logs/alpha_recheck*`, `agent/logs/alpha_ablation.runs`, `agent/logs/quiet.runs`. Version 4: `agent/logs/alpha_v4.runs`.
