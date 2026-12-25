import { hasBargeInEnergy, hasSpeechEnergy, silenceFrame } from './speech-energy';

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
