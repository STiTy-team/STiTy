# Idea 19: reuse the last draft in the local translator

**Result: rejected.** The local translator (Hy-MT2) got the last draft as a guess for the next one and checked the whole guess in one step instead of writing it word by word.

720 drafts of Korean lines from northstar and V3 dev, in their real order:

| | Mark | Result |
|---|---|---|
| Output word for word the same | 98% | 81% (583 of 720); without the guess it repeats itself exactly |
| Mean time per draft | 15% less | 12.6% less, 142.6 to 124.7 ms |
| First drafts of a line | at most 3 ms slower | no change |
| Later drafts | | 162.6 to 133.4 ms |

In theory the output should not change. The likely reason is rounding: checking many words at once takes other GPU code than writing one word, and where two words are nearly tied the other one wins. This was not proven, and a fault in the new code is not ruled out. Some changed lines are worse ("at least whenever possible" became "if possible"), others equal.

Making both paths round the same way means work on the GPU kernels, which is left out on purpose. The gain would also reach only profiles that draft with the local translator.

Code: branch `agent/x/idea19-reuse-draft`, not merged. Material: `/mnt/T7/skkai/scratch/idea19/`.
