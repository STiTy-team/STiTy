# Changing the languages during a talk

**Result: works in the web build against a scripted server. Not tried with the real recognizer, a real talk or a phone.**
Ideas F10-a, c, g, i, j. No new setting, no change to the server or the protocol.

| What | How it behaves |
|---|---|
| Add or remove (F10-a) | In the talk's language sheet or side panel, 13 languages. At least two stay, and no line is lost |
| Who decides | The host sets the spoken languages. A guest only picks what they read |
| Pace (F10-g) | One change of the list every 5 s. Choosing another listed language as mine is free |
| No voice (F10-j) | "Text only" where only the server's voice exists (the web) and it lacks the language: Chinese |
| Suggestion (F10-c) | "Add Japanese?" for 20 s after two clear lines of 4 or more words within 3 minutes, then after five more |
| Name on a line (F10-i) | Under a line said in a language outside the list at that moment |

Already there before: the sheet, `langMap`, "Applying", the mark in the talk, the server's safe change. The app offered only
Korean and English, and dropped the "Translating" mark of waiting lines at every change; both are fixed.

## Choices the idea left open

- No answer within 20 s counts as a "no". So does taking a language out of the list.
- Japanese and Chinese have no spaces, so two characters count as a word.
- A line counts only once it has a translation, because the server says "unclear" only then.

## Tested

- Jest 550 of 550 (527 before), types, lint, formatting.
- Headless Chromium at 360 and 390 px with a scripted server: add French, a second change inside 5 s refused, remove French,
  suggestion, add Japanese from it, "Not now", suggestion back at the fifth line and gone later, a guest reading Japanese.

## Open

- A third language is translated into the two on screen, but those two are not translated into it. A Japanese reader needs
  their own phone. Showing three needs a new line layout.
- The server trusts the languages of everyone in the room, guests included, so a host can't fully remove a language that a
  guest's phone still has.
- The server doesn't tell the app which languages it knows. On a server whose recognizer knows fewer, an added language has no
  effect and nothing says so. Greek is recognized but missing from the server's translation table, so it isn't offered.
- An added language stays in the list for the next talk, as before.
- Phones start with the phone's language plus Korean (Korean phones: plus English). A Japanese phone used to start with English.
- Not built: correcting a line's language with a tap (rest of F10-i), suggesting to remove an unused language (F10-h).
- Not measured: false suggestions per hour (F10-f), and delay and cost with three languages.
- Not looked at: laptop panel, real voices, screen readers, present mode (it doesn't show the suggestion).
