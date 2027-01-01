import { hurryAudio, speedUp } from './hurry-audio';

const RATE = 24_000;

const tone = (hz: number, seconds: number): Float32Array =>
  Float32Array.from(
    { length: seconds * RATE },
    (_, i) => 0.5 * Math.sin((2 * Math.PI * hz * i) / RATE),
  );

const pitchOf = (x: Float32Array): number => {
  let rises = 0;
  for (let i = 1; i < x.length; i += 1) if (x[i - 1]! < 0 && x[i]! >= 0) rises += 1;
  return (rises * RATE) / x.length;
};

const encode = (x: Float32Array): string => {
  const bytes = new Uint8Array(Int16Array.from(x, (value) => Math.round(value * 0x7fff)).buffer);
  return btoa(Array.from(bytes, (byte) => String.fromCharCode(byte)).join(''));
};

const secondsOf = (audio: string): number => atob(audio).length / 2 / RATE;

describe('speech for a moment when lines wait', () => {
  it.each([1.09, 1.26])('is %f times shorter at the same pitch and without jumps', (factor) => {
    const before = tone(180, 2);
    const { samples: after, cuts } = speedUp(before, RATE, factor);
    expect(before.length / after.length).toBeGreaterThan(factor - 0.04);
    expect(before.length / after.length).toBeLessThan(factor + 0.04);
    expect(Math.abs(pitchOf(after) - 180)).toBeLessThan(4);
    const largest = after.reduce(
      (most, v, i) => Math.max(most, Math.abs(v - (after[i - 1] ?? v))),
      0,
    );
    expect(largest).toBeLessThan(0.06);
    const { step, starts, end } = cuts;
    expect(starts.length * step + end - starts.at(-1)! - step).toBe(after.length);
  });

  it('leaves very short audio and tiny changes alone', () => {
    const short = tone(180, 0.05);
    expect(speedUp(short, RATE, 1.3).samples).toEqual(short);
    const long = tone(180, 1);
    expect(speedUp(long, RATE, 1.01).samples).toBe(long);
  });

  it('shortens the quiet end to a short pause and keeps the words', () => {
    const quietEnd = new Float32Array(1.5 * RATE);
    quietEnd.set(tone(180, 1));
    expect(secondsOf(hurryAudio(encode(quietEnd), RATE, 1).audio)).toBeCloseTo(1.12, 2);
    expect(secondsOf(hurryAudio(encode(tone(180, 1)), RATE, 1).audio)).toBeCloseTo(1, 2);
    expect(hurryAudio('', RATE, 1.2).audio).toBe('');
  });
});
