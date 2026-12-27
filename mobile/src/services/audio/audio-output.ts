import StityAudio, { type OutputRoute } from '@modules/stity-audio';

export type { OutputRoute };

export const audioOutput = {
  route: (route: OutputRoute) => StityAudio.setOutputRoute(route),
  isHeadsetConnected: () => StityAudio.isHeadsetConnected(),
  /** The microphone doesn't hear our own speech, so it can stay open over the loudspeaker. */
  cancelsOwnSpeech: () => StityAudio.cancelsOwnPlayback?.() ?? false,
  /** Returns the phone to its normal audio mode; call when a conversation ends. */
  release: () => StityAudio.releaseAudioSession(),
};
