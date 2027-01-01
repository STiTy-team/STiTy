import StityAudio, { type OutputRoute } from '@modules/stity-audio';

import { toLanguageTag } from '@/domain/languages';

export const NORMAL_RATE = 1.15;
const RATE_LADDER = [NORMAL_RATE, 1.25, 1.35, 1.45] as const;
const MAX_QUEUED_UTTERANCES = 6;
const MAX_COALESCED_CHARS = 240;
const MAX_WAIT_MS = 6_000;
const SHORTENING_TIMEOUT_MS = 800;

export function computeSpeechRate(waitingLines: number): number {
  const index = Math.max(0, Math.min(waitingLines, RATE_LADDER.length - 1));
  return RATE_LADDER[index] ?? 1.45;
}

export type Utterance = {
  text: string;
  language: string;
  route: OutputRoute;
  /** The server's label for who spoke, when it separates speakers. */
  speaker?: string;
};

/**
 * `text` is what the voice says: the full line, or a shorter wording once one arrived. While
 * `mayShorten`, its audio is not asked for ahead, so no finished audio is ever thrown away.
 */
type Line = { text: string; queuedAt: number; mayShorten: boolean; source: Utterance };

type QueuedUtterance = Omit<Utterance, 'text'> & { lines: Line[] };

export type SpokenUtterance = Utterance & { startedAt: string; endedAt: string };

export type TtsSubscription = { remove: () => void };

/**
 * Pluggable TTS engine boundary so OS speech and low-latency streaming neural TTS
 * backends (with optional next-clause prefetch) share the exact same queue & rate ladder.
 */
export interface TtsEngine {
  /** Voices differ per speaker now, so lines of different speakers aren't joined. */
  readonly distinguishesSpeakers?: boolean;
  /** False while an utterance waits for audio, so the microphone isn't muted for nothing. */
  readonly isAudible?: boolean;
  setOutputRoute(route: OutputRoute): void;
  speak(
    utteranceId: string,
    text: string,
    languageTag: string,
    rate: number,
    speaker?: string,
  ): void;
  stopSpeaking(): void;
  prefetch?(text: string, languageTag: string, rate: number, speaker?: string): void;
  /** The next line has to wait long enough for a shorter wording to arrive. */
  readonly isBusyForLong?: boolean;
  /** Asks for a shorter wording; false when it cannot be asked for. It may never come. */
  shorten?(text: string, languageTag: string, onShort: (text: string) => void): boolean;
  onFinished(cb: (utteranceId: string) => void): TtsSubscription;
  onFailed(cb: (utteranceId: string) => void): TtsSubscription;
}

export function createNativeTtsEngine(): TtsEngine {
  return {
    setOutputRoute: (route) => StityAudio.setOutputRoute(route),
    speak: (utteranceId, text, languageTag, rate) =>
      StityAudio.speak(utteranceId, text, languageTag, rate),
    stopSpeaking: () => StityAudio.stopSpeaking(),
    onFinished: (cb) =>
      StityAudio.addListener('onSpeechFinished', ({ utteranceId }) => cb(utteranceId)),
    onFailed: (cb) =>
      StityAudio.addListener('onSpeechFailed', ({ utteranceId }) => cb(utteranceId)),
  };
}

const separatorFor = (language: string): string => (/^(zh|ja)\b/i.test(language) ? '' : ' ');

const textOf = ({ language, lines }: QueuedUtterance): string =>
  lines.map(({ text }) => text).join(separatorFor(language));

const countLines = (queue: readonly QueuedUtterance[]): number =>
  queue.reduce((sum, { lines }) => sum + lines.length, 0);

const join = (first: QueuedUtterance, second: QueuedUtterance): QueuedUtterance => ({
  ...first,
  lines: [...first.lines, ...second.lines],
});

const canJoin = (first: QueuedUtterance, second: QueuedUtterance): boolean =>
  first.language === second.language &&
  first.route === second.route &&
  textOf(join(first, second)).length <= MAX_COALESCED_CHARS;

const speakerArgument = ({ speaker }: Pick<Utterance, 'speaker'>): [] | [string] =>
  speaker ? [speaker] : [];

export type SpeechPlayerOptions = {
  onSpeakingChange?: (speaking: boolean) => void;
  onSpeaking?: (utterances: readonly Utterance[]) => void;
  engine?: TtsEngine;
};

/**
 * Speaks translations one at a time with adaptive catch-up rate, bounded backlog coalescing,
 * and optional next-utterance streaming prefetch. A line that waited too long is skipped, oldest
 * first, so the voice stays with the conversation; the newest line is always spoken.
 */
export class SpeechPlayer {
  private queue: QueuedUtterance[] = [];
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
    if (this.engine.isAudible === false) return null;
    return this.current?.utterance.route ?? null;
  }

  get queuedCount(): number {
    return this.queue.length;
  }

  enqueue(utterance: Utterance): void {
    const text = utterance.text.trim();
    if (!text) return;
    const { language, route, speaker } = utterance;
    const line: Line = { text, queuedAt: Date.now(), mayShorten: false, source: utterance };
    const added = { language, route, speaker, lines: [line] };
    const last = this.queue[this.queue.length - 1];
    const sameVoice = !this.engine.distinguishesSpeakers || last?.speaker === speaker;
    if (last && sameVoice && canJoin(last, added)) {
      this.queue[this.queue.length - 1] = join(last, added);
    } else {
      this.queue.push(added);
    }
    this.skipOldLines();
    while (this.queue.length > MAX_QUEUED_UTTERANCES) {
      if (!this.joinAcrossSpeakers()) this.queue.shift();
    }
    if (!this.current) {
      this.playNext();
    } else {
      this.shorten(line, language);
      this.prefetchHead();
    }
  }

  stop(): void {
    const wasSpeaking = this.current !== null;
    this.queue = [];
    this.current = null;
    this.engine.stopSpeaking();
    if (wasSpeaking) this.reportSilence();
  }

  dispose(): void {
    this.stop();
    this.subscriptions.forEach((subscription) => subscription.remove());
  }

  private reportSilence(): void {
    this.options.onSpeaking?.([]);
    this.options.onSpeakingChange?.(false);
  }

  private shorten(line: Line, language: string): void {
    const isNext = this.queue[0]?.lines[0] === line;
    if (isNext && !this.engine.isBusyForLong) return;
    const settle = (text: string) => {
      if (!line.mayShorten) return;
      line.mayShorten = false;
      if (!this.queue.some(({ lines }) => lines.includes(line))) return;
      line.text = text;
      this.prefetchHead();
    };
    line.mayShorten = this.engine.shorten?.(line.text, toLanguageTag(language), settle) ?? false;
    if (line.mayShorten) setTimeout(() => settle(line.text), SHORTENING_TIMEOUT_MS);
  }

  /** Over the cap, one voice for two speakers is better than a dropped line. */
  private joinAcrossSpeakers(): boolean {
    const index = this.queue.findIndex((item, i) => {
      const next = this.queue[i + 1];
      return next !== undefined && item.speaker !== next.speaker && canJoin(item, next);
    });
    const first = this.queue[index];
    const second = this.queue[index + 1];
    if (!first || !second) return false;
    this.queue.splice(index, 2, join(first, second));
    return true;
  }

  private skipOldLines(): void {
    const newest = this.queue.at(-1)?.lines.at(-1);
    const oldest = Date.now() - MAX_WAIT_MS;
    this.queue = this.queue
      .map((item) => ({
        ...item,
        lines: item.lines.filter((line) => line === newest || line.queuedAt >= oldest),
      }))
      .filter(({ lines }) => lines.length > 0);
  }

  private prefetchHead(): void {
    const head = this.queue[0];
    if (!head || !this.engine.prefetch) return;
    const open = head.lines.findIndex(({ mayShorten }) => mayShorten);
    const settled = open < 0 ? head : { ...head, lines: head.lines.slice(0, open) };
    if (settled.lines.length === 0) return;
    try {
      this.engine.prefetch(
        textOf(settled),
        toLanguageTag(head.language),
        computeSpeechRate(countLines(this.queue) - 1),
        ...speakerArgument(head),
      );
    } catch {
      // Prefetch is best-effort and must never interrupt playback.
    }
  }

  private playNext(): void {
    const wasSpeaking = this.current !== null;
    this.skipOldLines();
    const queued = this.queue.shift();
    if (!queued) {
      this.current = null;
      if (wasSpeaking) this.reportSilence();
      return;
    }
    const { language, route, speaker } = queued;
    const next: Utterance = { text: textOf(queued), language, route, ...(speaker && { speaker }) };
    this.nextId += 1;
    const id = String(this.nextId);
    const rate = computeSpeechRate(countLines([queued, ...this.queue]) - 1);
    this.current = { id, utterance: next, startedAt: new Date().toISOString() };
    try {
      this.engine.setOutputRoute(next.route);
      this.engine.speak(
        id,
        next.text,
        toLanguageTag(next.language),
        rate,
        ...speakerArgument(next),
      );
    } catch {
      this.current = null;
      if (wasSpeaking) this.reportSilence();
      return;
    }
    this.options.onSpeaking?.(queued.lines.map(({ source }) => source));
    if (!wasSpeaking) this.options.onSpeakingChange?.(true);
    this.prefetchHead();
  }
}
