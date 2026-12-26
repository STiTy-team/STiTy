import StityAudio, { type OutputRoute } from '@modules/stity-audio';

import { toLanguageTag } from '@/domain/languages';

const RATE_LADDER = [1.15, 1.25, 1.35, 1.45] as const;
const MAX_QUEUED_UTTERANCES = 6;
const MAX_COALESCED_CHARS = 240;

export function computeSpeechRate(queuedCount: number): number {
  const index = Math.max(0, Math.min(queuedCount, RATE_LADDER.length - 1));
  return RATE_LADDER[index] ?? 1.45;
}

export type Utterance = { text: string; language: string; route: OutputRoute };

export type SpokenUtterance = Utterance & { startedAt: string; endedAt: string };

export type TtsSubscription = { remove: () => void };

/**
 * Pluggable TTS engine boundary so OS speech and low-latency streaming neural TTS
 * backends (with optional next-clause prefetch) share the exact same queue & rate ladder.
 */
export interface TtsEngine {
  setOutputRoute(route: OutputRoute): void;
  speak(utteranceId: string, text: string, languageTag: string, rate: number): void;
  stopSpeaking(): void;
  prefetch?(text: string, languageTag: string, rate: number): void;
  onFinished(cb: (utteranceId: string) => void): TtsSubscription;
  onFailed(cb: (utteranceId: string) => void): TtsSubscription;
}

export function createNativeTtsEngine(): TtsEngine {
  return {
    setOutputRoute: (route) => StityAudio.setOutputRoute(route),
    speak: (utteranceId, text, languageTag, rate) =>
      StityAudio.speak(utteranceId, text, languageTag, rate),
    stopSpeaking: () => StityAudio.stopSpeaking(),
    onFinished: (cb) => StityAudio.addListener('onSpeechFinished', ({ utteranceId }) => cb(utteranceId)),
    onFailed: (cb) => StityAudio.addListener('onSpeechFailed', ({ utteranceId }) => cb(utteranceId)),
  };
}

export type SpeechPlayerOptions = {
  onSpeakingChange?: (speaking: boolean) => void;
  engine?: TtsEngine;
};

/**
 * Speaks translations one at a time with adaptive catch-up rate, bounded backlog coalescing,
 * and optional next-utterance streaming prefetch.
 */
export class SpeechPlayer {
  private queue: Utterance[] = [];
  private current: { id: string; utterance: Utterance; startedAt: string } | null = null;
  private nextId = 0;
  private readonly engine: TtsEngine;
  private readonly subscriptions: TtsSubscription[];

  constructor(
    private readonly onSpoken: (utterance: SpokenUtterance) => void,
    private readonly options: SpeechPlayerOptions = {},
  ) {
    this.engine = options.engine ?? createNativeTtsEngine();
    this.subscriptions = [
      this.engine.onFinished((utteranceId) => {
        if (this.current?.id !== utteranceId) return;
        const { utterance, startedAt } = this.current;
        this.onSpoken({ ...utterance, startedAt, endedAt: new Date().toISOString() });
        this.playNext();
      }),
      this.engine.onFailed((utteranceId) => {
        if (this.current?.id === utteranceId) this.playNext();
      }),
    ];
  }

  get isSpeaking(): boolean {
    return this.current !== null;
  }

  get activeRoute(): OutputRoute | null {
    return this.current?.utterance.route ?? null;
  }

  get queuedCount(): number {
    return this.queue.length;
  }

  enqueue(utterance: Utterance): void {
    const text = utterance.text.trim();
    if (!text) return;
    const last = this.queue[this.queue.length - 1];
    const sep = /^(zh|ja)\b/i.test(utterance.language) ? '' : ' ';
    if (
      last &&
      last.language === utterance.language &&
      last.route === utterance.route &&
      last.text.length + text.length + sep.length <= MAX_COALESCED_CHARS
    ) {
      last.text = `${last.text}${sep}${text}`;
    } else {
      this.queue.push({ ...utterance, text });
    }
    while (this.queue.length > MAX_QUEUED_UTTERANCES) {
      this.queue.shift();
    }
    if (!this.current) {
      this.playNext();
    } else {
      this.prefetchHead();
    }
  }

  stop(): void {
    const wasSpeaking = this.current !== null;
    this.queue = [];
    this.current = null;
    this.engine.stopSpeaking();
    if (wasSpeaking) this.options.onSpeakingChange?.(false);
  }

  dispose(): void {
    this.stop();
    this.subscriptions.forEach((subscription) => subscription.remove());
  }

  private prefetchHead(): void {
    const head = this.queue[0];
    if (!head || !this.engine.prefetch) return;
    try {
      this.engine.prefetch(head.text, toLanguageTag(head.language), computeSpeechRate(this.queue.length - 1));
    } catch {
      // Prefetch is best-effort and must never interrupt playback.
    }
  }

  private playNext(): void {
    const wasSpeaking = this.current !== null;
    const next = this.queue.shift();
    if (!next) {
      this.current = null;
      if (wasSpeaking) this.options.onSpeakingChange?.(false);
      return;
    }
    this.nextId += 1;
    const id = String(this.nextId);
    const rate = computeSpeechRate(this.queue.length);
    this.current = { id, utterance: next, startedAt: new Date().toISOString() };
    try {
      this.engine.setOutputRoute(next.route);
      this.engine.speak(id, next.text, toLanguageTag(next.language), rate);
    } catch {
      this.current = null;
      if (wasSpeaking) this.options.onSpeakingChange?.(false);
      return;
    }
    if (!wasSpeaking) this.options.onSpeakingChange?.(true);
    this.prefetchHead();
  }
}
