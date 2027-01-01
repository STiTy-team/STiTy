# Live server: early speech in the wrong language

**Result: fixed.** The live server spoke the start of a line before it knew which language the line was in. The bench already had two guards against this; the live server uses its own code (`revising_processor.py`) and did not.

Now neither speaks early on a line that holds two languages (`Partial.mixes_languages`) or is in a language not heard before in the conversation (`QualityGate.is_newcomer`).

Real server, northstar scene 5, 50 to 80 s, five times each:

| | Before | After |
|---|---|---|
| Lines whose early speech was in another language than the finished line | 8 of 44 | 0 of 44 |
| First piece of the 36 other lines | | 0.06 s earlier (median), no real change |
| First piece of those 8 lines | 3.1 s | about 6 s later (median) |

Typical case: "Thanks. 그리고 부산 가시면 …". Before, the whole Korean part was translated under the line "Thanks." and then a second time as its own line. Now it comes once, but only when the line closes, up to 11 s after it began. Splitting such lines earlier would win that time back.

The "before" run shared the processor with another test for its first two minutes. That can only have made it slower, so the delay comparison may flatter the fix; a clean repeat is in `/mnt/T7/skkai/scratch/live-guards/*_clean`.

Material: `/mnt/T7/skkai/scratch/live-guards/` (`record.py`, `compare.py`, `paired.py`).
