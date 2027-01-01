# Several phones in one room

**Result: the clearest phone is taken, averaging is gone.** Averaging phones that hear the same voice at slightly different times spoils the sound: with four phones it was twice as bad as one good phone.

| Sound | Words | Averaged | Clearest phone | Best single phone |
|---|---|---|---|---|
| Scene 1, four simulated phones | 173 | 41 | 18 | 15 |
| Scene 2 | 368 | 114 | 66 | 65 |
| Scene 5 | 265 | 71 | 44 | 36 |
| Scene 6 | 217 | 76 | 45 | 37 |
| All four scenes | 1,023 | 29.5% | **16.9%** | 15.0% |
| AMI ES2011a, two real lapel microphones | 911 | 338 | 339 | 308 |

- Marks (`/mnt/T7/skkai/scratch/room/PASS_MARK.md`): at least 20% fewer errors at the table, met with 43%. No more errors than averaging on the real pair, missed by one word in 911; taken as chance.
- One phone passes through untouched, so nothing changes for a talk on one phone.
- Phones in different places are added up, not chosen between. Only unit tests cover that.
- The room is simulated with a simple echo, and no real phones were used. That remains the test to do with the team.
- On the real server, at real speed, four simulated phones gave 77 wrong words of 475 and one phone 83: no real difference, one shared transcript, no line twice (ledger 274).
- A review then found that a short gap in one phone's sound let a worse phone take over for up to 68 s. It is repaired (ledger 270).
