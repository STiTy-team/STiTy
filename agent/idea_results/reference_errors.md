# How much of our word error is the reference text? (TA-3)

**Almost half on the V3 talks.** Two unrelated recognizers (Cohere and TinyASR) heard each dev turn. Where both differ from the reference in exactly the same way, the reference is the likely cause.

| Set | Words | Word error per turn | Same in both recognizers |
|---|---|---|---|
| V3, clean | 5,202 | 10.5% | 45% |
| northstar | 1,044 | 12.9% | 41% |
| calm | 1,530 | 12.0% | 32% |

- Most frequent on V3: small words that were said and are missing in the reference (이제, 뭐, 그, 근데), and sentences cut a word too early or late.
- Much of the rest is spacing (자기소개 / 자기 소개) or spelling (input / 인풋). Numbers are already handled by the scoring.
- A shared error can also be a real one that both make (수능 as "Sunun"). So 45% is an upper estimate for the reference.

**What follows**
- V3 word error can hardly fall below about 5%, whatever we build. Small differences between versions say little; compare the changed lines instead.
- Listening to the 50 worst turns is not needed for our comparisons, since every version is scored against the same text. It stays open for a Korean listener who wants a clean reference. List: `python3 -I /mnt/T7/skkai/scratch/tinyasr/scripts/refs.py`; the count above: `/mnt/T7/skkai/scratch/simpler/shared.py`.
- References were not changed.
