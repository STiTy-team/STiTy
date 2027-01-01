import {
  AdaptiveEchoGuard,
  hasBargeInEnergy,
  hasSpeechEnergy,
  isDigitalSilence,
  silenceFrame,
} from './speech-energy';

const pcm = (amplitude: number, samples = 1_600) => {
  const view = new DataView(new ArrayBuffer(samples * 2));
  for (let i = 0; i < samples; i += 1) {
    view.setInt16(i * 2, Math.round(Math.sin(i / 4) * amplitude * 32767), true);
  }
  return view.buffer;
};

describe('hasSpeechEnergy', () => {
  it('ignores silence and room noise', () => {
    expect(hasSpeechEnergy(pcm(0))).toBe(false);
    expect(hasSpeechEnergy(pcm(0.01))).toBe(false);
  });

  it('detects a speaking level signal', () => {
    expect(hasSpeechEnergy(pcm(0.3))).toBe(true);
  });

  it('handles an empty chunk', () => {
    expect(hasSpeechEnergy(new ArrayBuffer(0))).toBe(false);
  });
});

describe('hasBargeInEnergy and silenceFrame', () => {
  it('requires stronger speech energy to trigger barge-in over loudspeaker echo', () => {
    expect(hasBargeInEnergy(pcm(0.05))).toBe(false);
    expect(hasBargeInEnergy(pcm(0.12))).toBe(false);
    expect(hasBargeInEnergy(pcm(0.35))).toBe(true);
  });

  it('produces zeroed PCM frames of the same byte length', () => {
    const silent = new Uint8Array(silenceFrame(64));
    expect(silent.byteLength).toBe(64);
    expect(silent.every((b) => b === 0)).toBe(true);
  });
});

describe('isDigitalSilence', () => {
  it('is true only when every sample is zero', () => {
    expect(isDigitalSilence(silenceFrame(64))).toBe(true);
    expect(isDigitalSilence(pcm(0.0001))).toBe(false);
    expect(isDigitalSilence(new ArrayBuffer(0))).toBe(false);
  });
});

describe('AdaptiveEchoGuard', () => {
  it('adapts to louder loudspeaker echo floor and still triggers on strong human barge-in', () => {
    const guard = new AdaptiveEchoGuard(3);
    // Steady loudspeaker echo at amp=0.08 (~0.056 RMS) raises the echo floor without self-barge-in.
    for (let i = 0; i < 6; i += 1) {
      expect(guard.process(pcm(0.08), true)).toEqual({ action: 'suppress' });
    }
    expect(guard.echoFloor).toBeGreaterThan(0.035);
    // Strong close-mic human speech (amp=0.35, ~0.25 RMS) immediately triggers barge-in.
    expect(guard.process(pcm(0.35), true)).toEqual({ action: 'barge_in' });
  });

  it('rejects a single-chunk medium transient click while confirming sustained 2-chunk barge-in', () => {
    const guard = new AdaptiveEchoGuard(3);
    // amp=0.18 (~0.127 RMS < 0.14 instant threshold, > 0.065 adaptive threshold, peak >= 0.16) requires 2 chunks.
    expect(guard.process(pcm(0.18), true)).toEqual({ action: 'wait' });
    expect(guard.process(pcm(0.03), true)).toEqual({ action: 'suppress' });
    expect(guard.process(pcm(0.18), true)).toEqual({ action: 'wait' });
    expect(guard.process(pcm(0.18), true)).toEqual({ action: 'barge_in' });
  });

  it('holds suppression for the configured echo tail after playback stops and resets cleanly', () => {
    const guard = new AdaptiveEchoGuard(2);
    expect(guard.process(pcm(0.05), true)).toEqual({ action: 'suppress' });
    expect(guard.process(pcm(0.05), false)).toEqual({ action: 'suppress' });
    expect(guard.process(pcm(0.05), false)).toEqual({ action: 'suppress' });
    expect(guard.process(pcm(0.05), false)).toEqual({ action: 'pass' });

    expect(guard.process(pcm(0.05), true)).toEqual({ action: 'suppress' });
    guard.clearTail();
    expect(guard.process(pcm(0.05), false)).toEqual({ action: 'pass' });
  });
});
