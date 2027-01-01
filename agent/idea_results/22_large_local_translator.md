# Idea 22: a 30-billion translator on the CPU, not built

**Clearly better than our small local translator, but worse than the cloud, and it would be a second system.** It needs a 13 GB download, about 14 GB of memory and 2 to 3 s per line, and would only help without internet.

| Test | Result | Mark |
|---|---|---|
| Against DeepSeek, Korean to English, with ten earlier turns | 15 wins, 31 losses, 54 ties | 60%: fails |
| Against Hy-MT2-1.8B, same | 61 to 3, but 9.0 s per line | speed fails |
| In spoken order with a growing context | 4.5 s median, 7.1 s for the slowest tenth | 2.5 s and 5 s: fails |
| Without context, Korean to English | 62 to 8, serious errors 11 against 25; 2.0 s and 3.9 s | passes |
| Without context, English to Korean | 44 to 15, serious errors 7 against 8; 2.6 s and 5.8 s on a busy computer | quality passes, speed just misses |

Blind judges without context, sides in random order. The speed repeat on a quiet computer was not run, because the decision no longer depends on it.
If offline use ever becomes a main goal, start here: `Hy-MT3-30B-A3B`, 2-bit, without context.
