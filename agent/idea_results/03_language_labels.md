# Idea 3: word-level language labels

**Not built: the errors it targets are mostly gone.** Ledger 205.

The plan counted 26 wrong segments of 182 and asked for at least 9 fixes. Each committed line was compared with the language of the reference turn it overlaps, and every mismatch was read by hand.

| Set | Lines | Mismatches by time | Real label mistakes among them |
|---|---|---|---|
| northstar dev, alpha profile, 2027-01-01 | 177 | 7 | about 2 (うん。, "Oh, 그럼요.") |
| v3 dev, December run | 509 | 0 | 0 |
| chaos dev, December run | 468 | 38 | about 6 (English thanks labelled Italian or Spanish, 영어로는 인풋 is king labelled English) |

The other mismatches are lines committed late, so they overlap the next speaker's turn, or invented text, which a label cannot fix.

Limits: committed lines carry no start time, so the last two seconds before the commit were used. "Real" is one reading of the text, without listening.

# Swapped numbers

An idea added in this loop: catch "2 kids, 3 dogs" turned into "3 kids, 2 dogs", which the number check lets through. 52 stored lines carry two or more quantities. None of the translations swaps them, so no check was built.
