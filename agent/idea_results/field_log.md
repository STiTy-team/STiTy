# Build number and one log row per line (F0-s1, F2-a)

**Built and tested with made-up messages; not yet tried in a real conversation.**

- The app shows its own build and the server's in the conversation settings, and its own in the profile screen. `+` means files were edited after that commit. `hello`, `/healthz` and every recording carry the server's build.
- A recording now ends with `lines.jsonl`, one row per line: speaker label first and last, the two best voice scores, confidence, the parts of the translation and when they came, why one is missing, and every spoken clip with the voice it used and the reason for a stand-in voice.
- It uses the recording switch that exists: nothing is kept unless the server allows it and the phone asks.

**Limits.** A clip is matched to its line by its words, so a shortened line shows up as a row without a line number. The voice scores are the last ones measured before the line ended, not an average over it.

To use it: start the server with `STITY_RECORDING__ALLOWED=true`, turn on "Record on server" (development builds), and read `server/logs/recordings/<day>/<time>-<id>/lines.jsonl`.
