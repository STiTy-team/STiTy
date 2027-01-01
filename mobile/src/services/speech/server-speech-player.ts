import StityAudio from '@modules/stity-audio';

import { createLogger } from '@/lib/logger';

import {
  ServerTtsEngine,
  type FallbackReason,
  type ServerSpeechEvents,
  type ServerSpeechPort,
  type SpeechPlayback,
} from './server-tts-engine';
import {
  createNativeTtsEngine,
  SpeechPlayer,
  type SpokenUtterance,
  type Utterance,
} from './speech-player';

const log = createLogger('speech-playback');

const createSpeechPlayback = (): SpeechPlayback => ({
  play: (utteranceId, audio, sampleRate, last) =>
    StityAudio.playSpeechAudio(utteranceId, audio, sampleRate, last),
  stop: () => StityAudio.stopSpeechAudio(),
  onFinished: (cb) =>
    StityAudio.addListener('onPlaybackFinished', ({ utteranceId }) => cb(utteranceId)),
  onFailed: (cb) =>
    StityAudio.addListener('onPlaybackFailed', ({ utteranceId, playedMs, message }) => {
      log.warn('playback failed', message);
      cb(utteranceId, playedMs);
    }),
});

/** Speaks with the server's voice while the session offers it, and with the phone's otherwise. */
export const createServerSpeechPlayer = (
  onSpoken: (utterance: SpokenUtterance) => void,
  server: ServerSpeechPort,
  onFallback: (reason: FallbackReason) => void,
  onSpeaking: (utterances: readonly Utterance[]) => void,
): SpeechPlayer & { server: ServerSpeechEvents } => {
  const engine = new ServerTtsEngine(
    createNativeTtsEngine(),
    server,
    createSpeechPlayback(),
    onFallback,
  );
  return Object.assign(new SpeechPlayer(onSpoken, { engine, onSpeaking }), { server: engine });
};
