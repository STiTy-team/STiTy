const RMS_THRESHOLD = 0.018;
const PEAK_THRESHOLD = 0.08;
const BARGE_IN_RMS_THRESHOLD = 0.065;
const BARGE_IN_PEAK_THRESHOLD = 0.25;
// Reads every 4th 16-bit sample: precise enough for a loudness gate and cheap on the JS thread.
const STRIDE_BYTES = 8;

const measureEnergy = (pcm: ArrayBuffer): { rms: number; peak: number; count: number } => {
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

/** Zero-filled PCM frame matching an input chunk's byte length so server VAD timing stays intact. */
export const silenceFrame = (byteLength: number): ArrayBuffer => new ArrayBuffer(byteLength);
