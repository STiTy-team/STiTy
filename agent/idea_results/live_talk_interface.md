# Live talk interface

**Result: merged into `codeep` (15 commits, `mobile/` and the protocol document).** Built by a sub-agent from "STiTy live talk interface build guide.md" and checked here.

| Check | Result |
|---|---|
| Messages recorded from a real alpha server (948 messages, 150 s of northstar) replayed through the new line rules | 50 of 51 finished lines exactly right; no repeated words; no released text ever changed or vanished |
| The one line that differed | The server closed a Korean line as its short English beginning. That is a server fault, see `live_guards.md` |
| Jest, types, lint, formatting, web build, after the rebase | 508 of 508 tests, all clean |

Open points:

- Three languages are supported by the screens, but the app lists only Korean and English, so nobody can choose a third.
- Finished lines move up by 110 to 190 px with every new sentence.
- The server forgets lines that wait for a translation when the languages change.
- The host sees a guest who only reads as "microphone on".
- The name rule in the Pretendard font licence has to be checked before publishing the smaller font files.
- Not tested: a real iPhone or Android phone, a screen reader, real microphones and speakers.
