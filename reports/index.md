# Reports

| Id | Date | Status | Decision | One line |
|---|---|---|---|---|
| [AS-03](AS-03.html) | 2026-12-15 | done | inconclusive | Quality-latency curves, endpoint 0.6-1.5 s vs endpoint off with hop 1.0/0.7/0.5/0.3: shorter hops win latency back but bring pause breaks back (two decodes agree on the pause period); hop 0.7 matches real-time laal_ca (+73/+175 ms n.d.), breaks v3 9.1->2.1/min, but COMET northstar -0.013 and v3 longform -0.011 worse; no clean win, curve to the user (ASK #3) |
| [AS-EP](AS-EP.html) | 2026-12-15 | done | inconclusive | Energy endpoint sweep 0.6/0.8/1.0/1.5/off: off cuts false sentence breaks 18->2 (northstar dev), 308->28 (v3 dev), COMET v3 +0.006 ko->en / +0.042 en->ko (better), but latency +0.2-0.6 s real time (fails 6.4.2); not merged, team call |
| [T3-V3](T3-V3.html) | 2026-12-15 | done | kept | Clean held-out (v3 test, 4 videos) check of AS-02 and TR-CTX: both pass 6.4.4. AS-02 wrong-script words 9->2 (better), COMET/WER n.d.; TR-CTX duplicated units 7->1 items, 14->1 longform (n.d., 4 videos), COMET +0.001..+0.004 n.d. in both directions, no worse |
| [DS-01](DS-01.html) | 2026-12-15 | done | kept | northstar-v3: 8 YouTube conversations (4 channels), 63 min, 852 items, human ko+en subtitles; held-out = 4 test videos; mainline on v3 dev WER 0.145, COMET 0.762 [0.745, 0.778]; longform 0.150 / 0.764 |
| [TR-CTX](TR-CTX.html) | 2026-12-14 | done | inconclusive | Hy-MT2 context_turns sweep 0-3: 0 removes duplicate/background units (dev 6->0, longform 5->0) and raises COMET (+0.011, +0.028, both better); T3 item COMET worse (-0.008 [-0.015, -0.001], 22 sent.), longform +0.034 n.d.; not merged, team decision |
| [AS-02](AS-02.html) | 2026-12-14 | done | kept | Decode open unless the model's own language pick is unconfigured, else in the best configured one; labels from the last 3 s: wrong-script words dev 7->2, longform 7->2, test 3->0; COMET/WER/RTF unchanged; lang_detect 0.96, 0.81 longform |
| [AS-01](AS-01.html) | 2026-12-14 | done | inconclusive | Streaming loses ~no words vs offline at item level; real losses are unklang wrong-script decodes (6 items) and item spans; endpoint splits 21 of 86 dot boundaries |
| [DS-06](DS-06.html) | 2026-12-14 | done | kept | STITY_BENCH_PACE=fast: dev30 287 s -> 59 s, 0/30 items differ; latency needs real-time runs; CPU variants identical but slower |
