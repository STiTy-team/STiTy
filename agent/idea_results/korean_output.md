# What Korean listeners hear: 4 of 100 lines mislead, one repair dropped

**Nothing built.** Tonight's tests mostly measured translation into English, so this one reads the Korean side.

**The read:** 361 English lines of eight dev conversations, translated as in production, read by a blind judge. 69 lines have a fault, 13 of them serious (4%), 33 sound unnatural (9%).

What comes back most:
- set phrases word for word ("half three" became 2:30, "Bless you" became "thanks for the meal")
- the wrong title or respect level (김 씨 for the 부장님, sudden 반말)
- "So" at the start of a line as 그래서, "Or" as 아니면

**Tried:** one instruction sent only for Korean: say what a Korean would say, keep titles and respect, keep quotes recognizable.

| | New wins | Today wins | Equal | Serious, new : today |
| --- | --- | --- | --- | --- |
| Dev, 196 changed lines | 68 | 44 | 84 | 3 : 7 |
| Held-out, 133 changed lines | 39 | 35 | 59 | 1 : 1 |

Mark: 60% of the decided lines on both. Dev 61%, held-out 53%. Dropped, not tuned further.

Also counted: the common short Korean replies (네, 아니요, 아 진짜요) are all translated right, so a fixed table of replies (F4-d) would repair nothing.

Limits: one judge, a language model; text of older runs for the held-out part; the local translator was not tested.
