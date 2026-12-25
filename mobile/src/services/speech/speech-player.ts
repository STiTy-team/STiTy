import StityAudio, { type OutputRoute } from '@modules/stity-audio';
import type { EventSubscription } from 'expo';

import { toLanguageTag } from '@/domain/languages';

const RATE_LADDER = [1.15, 1.25, 1.35, 1.45] as const;
const MAX_QUEUED_UTTERANCES = 6;
const MAX_COALESCED_CHARS = 240;

export function computeSpeechRate(queuedCount: number): number {
  const index = Math.max(0, Math.min(queuedCount, RATE_LADDER.length - 1));
  return RATE_LADDER[index];
}

export type Utterance = { text: string; language: string; route: OutputRoute };

export type SpokenUtterance = Utterance & { startedAt: string; endedAt: string };

export type SpeechPlayerOptions = {
  onSpeakingChange?: (speaking: boolean) => void;
};

/**
 * Speaks translations one at a time with adaptive catch-up rate and bounded backlog coalescing.
 * Each utterance can go to a different output (the "both" mode alternates speaker and earpiece),
 * so the queue lives here rather than in the TTS engine.
 */
export class SpeechPlayer {
  private queue: Utterance[] = [];
  private current: { id: string; utterance: Utterance; startedAt: string } | null = null;
  private nextId = 0;
  private readonly subscriptions: EventSubscription[];

  constructor(
    private readonly onSpoken: (utterance: SpokenUtterance) => void,
    private readonly options: SpeechPlayerOptions = {},
  ) {
    this.subscriptions = [
      StityAudio.addListener('onSpeechFinished', ({ utteranceId }) => {
        if (this.current?.id !== utteranceId) return;
        const { utterance, startedAt } = this.current;
        this.onSpoken({ ...utterance, startedAt, endedAt: new Date().toISOString() });
        this.playNext();
      }),
      StityAudio.addListener('onSpeechFailed', ({ utteranceId }) => {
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
    if (!this.current) this.playNext();
  }

  stop(): void {
    const wasSpeaking = this.current !== null;
    this.queue = [];
    this.current = null;
    StityAudio.stopSpeaking();
    if (wasSpeaking) this.options.onSpeakingChange?.(false);
  }

  dispose(): void {
    this.stop();
    this.subscriptions.forEach((subscription) => subscription.remove());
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
      StityAudio.setOutputRoute(next.route);
      StityAudio.speak(id, next.text, toLanguageTag(next.language), rate);
    } catch {
      this.current = null;
      if (wasSpeaking) this.options.onSpeakingChange?.(false);
      return;
    }
    if (!wasSpeaking) this.options.onSpeakingChange?.(true);
  }
}
