# Ideas 13 and 14: getting back words spoken over someone else

**Result: both rejected.**

AMI ES2011a, one table microphone, first 10 minutes. At 27 places a second person starts while the first is talking. They say 246 words there; the normal first listen already has 168 of them and misses 78. Places came from the annotation, so a live detector would do worse.

| | Missed words found | Wrong words | Words already there |
|---|---|---|---|
| 13: listen again from where the second person starts | 14 | 35 | 209 |
| 13 with the duplicate check | 1 | 1 | 0 |
| 14: separated voices, no gates | 13 | 71 | 215 |
| 14: separated voices, gated | 1 | 9 | 5 |

Mark for 13: at least 10 found words after the duplicate check. Mark for 14: half the wrong and repeated words at about the same number of found words. Listening again costs 77 ms.

The missed words are mostly short or faint ("and the pen's dying"), and the recognizer does not hear them in the separated sound either.

**A fault in the separator:** it drops every track under a fixed loudness (`MIN_TRACK_RMS` .008 in `core/components/overlap/separator.py`). This recording is quieter than that, so as shipped it returns nothing. The test raised the loudness first. Overlap recovery is off in every profile; fix this before switching it on.

Material: `/mnt/T7/skkai/scratch/idea13/`.
