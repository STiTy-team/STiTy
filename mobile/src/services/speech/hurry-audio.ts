const STEP_SEC = 0.02;
const SEARCH_SEC = 0.01;
const COARSE = 4;
const QUIET = 0.01;
const PAUSE_SEC = 0.12;
const SMALLEST_CHANGE = 1.02;

const toSamples = (base64: string): Float32Array => {
  const binary = atob(base64);
  const samples = new Float32Array(binary.length >> 1);
  for (let i = 0; i < samples.length; i += 1) {
    const value = binary.charCodeAt(2 * i) | (binary.charCodeAt(2 * i + 1) << 8);
    samples[i] = (value >= 0x8000 ? value - 0x10000 : value) / 0x8000;
  }
  return samples;
};

const toBase64 = (samples: Float32Array): string => {
  const parts: string[] = [];
  for (let start = 0; start < samples.length; start += 0x2000) {
    const codes: number[] = [];
    for (const sample of samples.subarray(start, start + 0x2000)) {
      const value = Math.max(-0x8000, Math.min(0x7fff, Math.round(sample * 0x8000)));
      codes.push(value & 0xff, (value >> 8) & 0xff);
    }
    parts.push(String.fromCharCode(...codes));
  }
  return btoa(parts.join(''));
};

const withShortEnd = (samples: Float32Array, sampleRate: number): Float32Array => {
  let end = samples.length;
  while (end > 0 && Math.abs(samples[end - 1] ?? 0) < QUIET) end -= 1;
  return samples.subarray(0, Math.min(samples.length, end + Math.round(PAUSE_SEC * sampleRate)));
};

const likeness = (x: Float32Array, a: number, b: number, length: number, stride: number) => {
  let product = 0;
  let energy = 1e-6;
  for (let i = 0; i < length; i += stride) {
    const candidate = x[b + i] ?? 0;
    product += (x[a + i] ?? 0) * candidate;
    energy += candidate * candidate;
  }
  return product / Math.sqrt(energy);
};

const bestStart = (
  x: Float32Array,
  continuation: number,
  from: number,
  to: number,
  length: number,
): number => {
  const search = (first: number, last: number, stride: number): number => {
    let best = first;
    let highest = -Infinity;
    for (let at = first; at <= last; at += stride) {
      const value = likeness(x, continuation, at, length, stride);
      if (value > highest) [best, highest] = [at, value];
    }
    return best;
  };
  const coarse = search(from, to, COARSE);
  return search(Math.max(from, coarse - COARSE + 1), Math.min(to, coarse + COARSE - 1), 2);
};

/** What was kept, in samples: `step` from each start, then everything after the last one up to `end`. */
export type Cuts = { step: number; starts: number[]; end: number };

/** Shortens speech by leaving out whole waves of the voice, so its pitch stays the same. */
export const speedUp = (
  x: Float32Array,
  sampleRate: number,
  factor: number,
): { samples: Float32Array; cuts: Cuts } => {
  const step = Math.round(STEP_SEC * sampleRate);
  const reach = Math.round(SEARCH_SEC * sampleRate);
  const cuts: Cuts = { step, starts: [0], end: x.length };
  if (factor < SMALLEST_CHANGE || x.length < 2 * step) return { samples: x, cuts };
  const out = new Float32Array(x.length);
  out.set(x.subarray(0, step));
  let written = step;
  let from = 0;
  for (let k = 1; ; k += 1) {
    const wanted = Math.round(k * step * factor);
    if (wanted + reach + 2 * step > x.length) break;
    const continuation = from + step;
    const next = bestStart(x, continuation, Math.max(0, wanted - reach), wanted + reach, step);
    for (let i = 0; i < step; i += 1) {
      const share = i / step;
      out[written + i] = (x[continuation + i] ?? 0) * (1 - share) + (x[next + i] ?? 0) * share;
    }
    written += step;
    from = next;
    cuts.starts.push(next);
  }
  const rest = x.subarray(from + step);
  out.set(rest, written);
  return { samples: out.subarray(0, written + rest.length), cuts };
};

/** Speech for a moment when more lines wait: faster, and with a short pause at its end. */
export const hurryAudio = (
  audio: string,
  sampleRate: number,
  factor: number,
): { audio: string; cuts: Cuts } => {
  const { samples, cuts } = speedUp(withShortEnd(toSamples(audio), sampleRate), sampleRate, factor);
  return { audio: toBase64(samples), cuts };
};
