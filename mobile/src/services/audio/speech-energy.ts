const RMS_THRESHOLD = 0.018;
const PEAK_THRESHOLD = 0.08;
const BARGE_IN_RMS_THRESHOLD = 0.065;
const BARGE_IN_PEAK_THRESHOLD = 0.25;
const SUSTAINED_BARGE_IN_PEAK = 0.16;
const INSTANT_BARGE_IN_RMS = 0.14;
const ECHO_EMA_INIT = 0.025;
const ECHO_EMA_MIN = 0.015;
const ECHO_EMA_MAX = 0.08;
const ECHO_EMA_ALPHA = 0.2;
const ECHO_BARGE_MULTIPLIER = 2.4;
const DEFAULT_ECHO_TAIL_CHUNKS = 3;
// Reads every 4th 16-bit sample: precise enough for a loudness gate and cheap on the JS thread.
const STRIDE_BYTES = 8;

export const measureEnergy = (pcm: ArrayBuffer): { rms: number; peak: number; count: number } => {
  const view = new DataView(pcm);
  let sumSquares = 0;
  let peak = 0;
  let count = 0;

  for (let offset = 0; offset + 1 < view.byteLength; offset += STRIDE_BYTES) {
    const sample = view.getInt16(offset, true) / 32768;
    sumSquares += sample * sample;
    peak = Math.max(peak, Math.abs(sample));
    count += 1;
  }

  return { rms: count > 0 ? Math.sqrt(sumSquares / count) : 0, peak, count };
};

/** True when a PCM s16le chunk is loud enough to be someone speaking rather than room noise. */
export const hasSpeechEnergy = (pcm: ArrayBuffer): boolean => {
  const { rms, peak, count } = measureEnergy(pcm);
  return count > 0 && rms >= RMS_THRESHOLD && peak >= PEAK_THRESHOLD;
};

/** True when a chunk is loud enough to interrupt active loudspeaker playback (barge-in). */
export const hasBargeInEnergy = (pcm: ArrayBuffer): boolean => {
  const { rms, peak, count } = measureEnergy(pcm);
  return count > 0 && rms >= BARGE_IN_RMS_THRESHOLD && peak >= BARGE_IN_PEAK_THRESHOLD;
};

/** Every sample is exactly zero: no real microphone is that quiet. */
export const isDigitalSilence = (pcm: ArrayBuffer): boolean =>
  pcm.byteLength > 0 && new Uint8Array(pcm).every((byte) => byte === 0);

/** Zero-filled PCM frame matching an input chunk's byte length so server VAD timing stays intact. */
export const silenceFrame = (byteLength: number): ArrayBuffer => new ArrayBuffer(byteLength);

/** `wait`: loud enough to be a person, and the next chunk decides; it belongs to them on `barge_in`. */
export type EchoDecision = { action: 'pass' | 'suppress' | 'wait' | 'barge_in' };

/**
 * Adaptive single-mic half-duplex loudspeaker echo guard.
 * Tracks the room's observed loudspeaker echo floor via EMA so louder rooms don't self-interrupt
 * while close human speech reliably triggers barge-in.
 */
export class AdaptiveEchoGuard {
  private tailChunks = 0;
  private echoRmsEma = ECHO_EMA_INIT;
  private loudStreak = 0;

  constructor(private readonly echoTailChunks = DEFAULT_ECHO_TAIL_CHUNKS) {}

  get echoFloor(): number {
    return this.echoRmsEma;
  }

  reset(): void {
    this.tailChunks = 0;
    this.loudStreak = 0;
    this.echoRmsEma = ECHO_EMA_INIT;
  }

  clearTail(): void {
    this.tailChunks = 0;
    this.loudStreak = 0;
  }

  process(pcm: ArrayBuffer, playingOnSpeaker: boolean): EchoDecision {
    if (playingOnSpeaker) {
      this.tailChunks = this.echoTailChunks;
    }
    const inEchoWindow = playingOnSpeaker || this.tailChunks > 0;
    if (!inEchoWindow) {
      this.loudStreak = 0;
      return { action: 'pass' };
    }
    if (!playingOnSpeaker) this.tailChunks -= 1;

    const { rms, peak, count } = measureEnergy(pcm);
    const adaptiveThreshold = Math.max(
      BARGE_IN_RMS_THRESHOLD,
      this.echoRmsEma * ECHO_BARGE_MULTIPLIER,
    );
    const instant =
      count > 0 &&
      rms >= Math.max(INSTANT_BARGE_IN_RMS, adaptiveThreshold) &&
      peak >= BARGE_IN_PEAK_THRESHOLD;
    const loud = count > 0 && rms >= adaptiveThreshold && peak >= SUSTAINED_BARGE_IN_PEAK;

    if (instant || (loud && this.loudStreak >= 1)) {
      this.tailChunks = 0;
      this.loudStreak = 0;
      return { action: 'barge_in' };
    }

    if (loud) {
      this.loudStreak += 1;
      return { action: 'wait' };
    }

    this.loudStreak = 0;
    if (playingOnSpeaker && count > 0 && rms >= RMS_THRESHOLD) {
      const next = this.echoRmsEma * (1 - ECHO_EMA_ALPHA) + rms * ECHO_EMA_ALPHA;
      this.echoRmsEma = Math.max(ECHO_EMA_MIN, Math.min(ECHO_EMA_MAX, next));
    }
    return { action: 'suppress' };
  }
}
