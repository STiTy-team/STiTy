# Phone test (about 15 minutes)

What only a real phone can tell us: how much of our own voice its microphone still hears, whether
the voices sound good, and whether the app works on the device.

Use a development build of the app (`pnpm android` in `mobile/`), because only those can record on
the server. The phone and this computer must be on the same Wi-Fi. This command opens no public
tunnel, so the audio stays on that network. The text goes to the paid translator if `.env` has its key:

```bash
cd <repo> && set -a && . ./.env && set +a
STITY_RECORDING__ALLOWED=true PYTHONPATH=server:. \
  uv run --project bench --no-sync --with dependency-injector --with pyfiglet --with qrcode python -m app
```

In the app: Profile → Developer → Server, enter `ws://<computer's Wi-Fi address>:8765`. In the
conversation settings turn on **Record on server**, and set the output to the phone speaker.

1. **Echo.** Phone on the table, normal volume. One person says ten sentences, Korean and English.
   After each one stay silent until the phone has finished speaking.
2. **Talking over it.** Five more sentences, this time starting while the phone is still speaking.
3. **Voices.** Listen to a few translations each way. Are they clear and natural?
4. **App.** Name a speaker, add a term, open the settings, switch the output, lock and unlock.

Then measure the echo from step 1. Record steps 1 and 2 as separate conversations:

```bash
bench/.venv/bin/python agent/m30_phone_echo.py server/logs/recordings/<date>/<time>-<participant id>
```

If the phone keeps translating its own voice and never goes quiet, stop: the echo is too strong, use
the last row. The script refuses a recording in which people spoke over the phone. In a rehearsal
with simulated echo at -20 dB it read -15 dB, so it may show the echo about 5 dB louder than it is.

| Echo against the person | What to do |
|---|---|
| 20 dB quieter or more, or not above the noise | Speaker mode is fine as it is |
| 10 to 20 dB quieter | The server drops its own voice by itself. Repeat step 2 and count the lines that still come back |
| Less than 10 dB quieter | Subtract our speech before recognition (ledger 174), or require earphones |

The limits come from simulated rooms (`agent/m27_echo_live.py`), so check them against how many
sentences from step 2 were lost. The recordings hold people's voices: delete them afterwards.

On an iPhone, build on a Mac first. The Swift code for playing server speech has never been compiled.
