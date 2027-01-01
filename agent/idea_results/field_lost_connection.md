# A short dropout no longer costs words

**Built into the app.** While a phone used alone reconnects, it keeps up to 20 s of sound and sends it once it is back (F14-D7). Before, the sound of the gap was thrown away and marked as missing.

Real server, real time, one 45 s clip, connection cut in mid-talk:

| | Words missing | Text back at the present |
| --- | --- | --- |
| 4 s gap, before | 10 words, two whole sentences | |
| 4 s gap, now | 0 | 2 s after the return |
| 12 s gap, now | 0 | about 5 s after the return |

One word was added in both new runs (사실). No line came twice. Marks were: at most 2 words missing, 8 s, no doubles.

- Shared rooms keep the mark "what was said then is missing": the other phones heard it, and old sound would lag behind theirs.
- With hold to talk nothing is kept, because the button is let go when the connection drops.
- What was sent just before the app noticed the loss is still lost and marked.
- Our own voice from the loudspeaker is replaced with silence.

Limits: the gap was played by a script with the app's rule; the app part has unit tests but was not tried on a real phone.
