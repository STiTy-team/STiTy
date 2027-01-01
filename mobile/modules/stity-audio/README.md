# stity-audio

Local Expo module that owns every native audio concern of the app, so no third-party audio
package or `patch-package` patch is needed.

| Area     | Android                                                                                                     | iOS                                                                       |
| -------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Capture  | `AudioRecord`, `VOICE_COMMUNICATION` source, platform echo canceller                                        | `AVAudioEngine` with voice processing, resampled by `AVAudioConverter`    |
| Routing  | `MODE_IN_COMMUNICATION` + communication device (speaker / headset / earpiece)                               | `.playAndRecord` + `.voiceChat`, `overrideOutputAudioPort`                |
| Speech   | `TextToSpeech` (Google engine preferred) with voice-communication audio attributes, so it follows the route | `AVSpeechSynthesizer` on the shared app session                           |
| Playback | `AudioTrack` with the same voice-communication attributes                                                   | `AVAudioPlayerNode` on the capture engine, so voice processing cancels it |

The web version (`src/StityAudioModule.web.ts`) captures with `getUserMedia` and an AudioWorklet
that averages the browser's rate down to the requested one. Browsers pick the output device
themselves, so `setOutputRoute` does nothing and `isHeadsetConnected` is always false. The
microphone needs a secure origin (`https` or `localhost`). An `AudioContext` that iOS interrupts is
resumed.

`playSpeechAudio` plays through the capture `AudioContext`, which starts with the tap that starts the
microphone. The microphone stays open meanwhile: the browser's echo canceller takes out what the page
plays, as in a call. `cancelsOwnPlayback` says whether it does, read from the microphone track's
`getSettings().echoCancellation` (`true` or `all`; `remote-only` covers only WebRTC calls). When it
doesn't, capture sends silence during playback so our own voice isn't translated again. `speak`
always fails: `speechSynthesis` plays outside the page, so no canceller is sure to remove it, and
Safari's silences the microphone. [Open microphone in browsers](#open-microphone-in-browsers) has the
measurements.

Audio is delivered as `onAudioChunk` events carrying base64 PCM (s16le, mono) at the sample rate
passed to `startCaptureAsync`. Speech is fire-and-forget: `speak` returns at once and
`onSpeechFinished` / `onSpeechFailed` report the outcome per `utteranceId`.

`playSpeechAudio` plays speech synthesized elsewhere: base64 PCM (s16le, mono), queued per
`utteranceId` until a call with `last`. `onPlaybackFinished` fires once the last sample has been
heard, `onPlaybackFailed` tells how many milliseconds were, and `stopSpeechAudio` silences it at once
without an event. On iOS it needs capture to be running: the first call restarts the capture engine
with an output, which costs a moment of microphone audio.

The session stays in communication mode across pause and resume; call `releaseAudioSession` only
when the conversation ends. Native code changes need a rebuild (`npx expo run:android|ios`).

## Open microphone in browsers

Measured in Chrome 159 and Firefox 151 on Linux with their own echo cancellers. The browser's output
went through a simulated loudspeaker and room (45 ms delay) and, mixed with recorded people, into a
virtual microphone. The recognizer then counted the people's words lost while the page spoke without
a pause; it loses 9% of them when nothing plays. No real loudspeaker was used.

| Our voice at the microphone | Words lost, Chrome | Words lost, Firefox | Our words recognized, of 146 |
| --------------------------- | ------------------ | ------------------- | ---------------------------- |
| 23 dB below the people      | 9%                 | 11%                 | 0 and 0                      |
| 8 dB below                  | 18%                | 17%                 | 0 and 0                      |
| As loud                     | 38%                | 39%                 | 3 and 0                      |
| 2 dB above                  | 46%                | 53%                 | 4 and 1                      |
| 6 to 8 dB above             | 82%                | 87%                 | 3 and 0                      |
| As 8 dB below, muted        | 100%               | 99%                 | 0 and 0                      |
| As 8 dB below, no canceller | 24%                | 25%                 | 141 and 141                  |

- The canceller keeps us from translating ourselves; it doesn't make people audible under a loud
  voice. Turning the volume down does, and an earphone removes the problem.
- Playing through a local WebRTC connection, as a call's remote voice, lost about as many words
  (Chrome 16%, 44% and 83%, Firefox 18%, 47% and 82% at 8 dB below, 2 dB above and 6 to 8 dB above)
  and added about 60 ms, so playback is plain Web Audio.
- Gain control stays on. Noise suppression is off: when as loud, 35% of the words were lost without it
  in Chrome and 38% in Firefox, against 38% and 39% in the table, which was measured with it on, and
  none of our words were recognized.
- With nothing playing, Chrome's suppression raised the recognizer's errors from 14.3% to 17.3% over
  six recorded conversations, most in noise and for a distant speaker.
- Safari, iOS and Android browsers were not measured. WebKit bug 326286 reports crackling playback on
  iOS 27 while an echo-cancelled microphone is open.
