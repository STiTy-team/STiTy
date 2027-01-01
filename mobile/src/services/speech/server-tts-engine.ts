import type { OutputRoute } from '@modules/stity-audio';

import { createLogger } from '@/lib/logger';

import { hurryAudio, type Cuts } from './hurry-audio';
import { continuationOf, joinTexts, splitRequests, textAfterClauses } from './speech-text';
import { NORMAL_RATE, type TtsEngine, type TtsSubscription } from './speech-player';

const CHUNK_TIMEOUT_MS = 1_500;
const PLAYBACK_GRACE_MS = 4_000;
const AUDIBLE_TAIL_MS = 300;
const PLAYED_TOLERANCE_MS = 20;
const MISSES_BEFORE_PAUSE = 3;
const PAUSE_MS = 30_000;
const SHORTENING_KEPT = 16;
const BUSY_FOR_LONG_MS = 1_000;

const log = createLogger('server-speech');

export type SpeechRequest = {
  utteranceId: string;
  text: string;
  language: string;
  rate: number;
  speaker?: string;
};

export type SpeechChunk = {
  utteranceId: string;
  seq: number;
  last: boolean;
  sampleRate: number;
  /** Base64-encoded PCM, signed 16-bit little-endian, mono. */
  audio: string;
  /** The words in this audio, from servers that say so. */
  text?: string;
};

/** Which samples of a chunk were played, so the server still knows the sound if a microphone hears it. */
export type HurriedSpeech = Cuts & { utteranceId: string; seq: number };

export type ServerSpeechPort = {
  /** The session is open, its server synthesizes speech and the user wants it. */
  isAvailable(): boolean;
  /** The server can word a waiting line shorter. */
  canShorten(): boolean;
  /** The server can be told that a chunk was played faster. */
  canHurry(): boolean;
  hurried(speech: HurriedSpeech): void;
  speak(request: SpeechRequest): void;
  shorten(request: { lineId: string; text: string; language: string }): void;
  /** Drops every request, the current one included. */
  stopSpeaking(): void;
};

export type ServerSpeechEvents = {
  onSpeech(chunk: SpeechChunk): void;
  onSpeechFailed(failure: { utteranceId: string; reason: string }): void;
  onShortened(line: { lineId: string; text: string }): void;
  onDisconnected(): void;
};

export type SpeechPlayback = {
  /** Queues audio after what `utteranceId` already plays; `last` ends the utterance. */
  play(utteranceId: string, audio: string, sampleRate: number, last: boolean): void;
  stop(): void;
  /** Fires once the last sample has been heard. */
  onFinished(cb: (utteranceId: string) => void): TtsSubscription;
  onFailed(cb: (utteranceId: string, playedMs: number) => void): TtsSubscription;
};

export type FallbackReason = 'server' | 'timeout' | 'disconnected' | 'playback';

type Request = Omit<SpeechRequest, 'utteranceId'> & {
  chunks: SpeechChunk[];
  complete: boolean;
  failure: FallbackReason | null;
};

type Voice = { language: string; speaker?: string };

/** An utterance as asked of the server. Text joined to it later becomes further requests. */
type Plan = Voice & { text: string; requests: Request[] };

type Active = {
  id: string;
  languageTag: string;
  rate: number;
  mode: 'server' | 'native';
  plan: Plan | null;
  /** The next chunk to play: its request in the plan, and its place in that request. */
  request: number;
  chunk: number;
  /** When each played clause ends, and the text that was still unheard before it. */
  played: { endMs: number; textBefore: string }[];
  sampleRate: number;
  audioEndsAt: number;
  /** All audio is handed over; what remains afterwards is for the phone's own voice. */
  closed: boolean;
  rest: string;
};

const durationMs = ({ audio, sampleRate }: SpeechChunk): number => {
  const padding = audio.endsWith('==') ? 2 : audio.endsWith('=') ? 1 : 0;
  const bytes = (audio.length * 3) / 4 - padding;
  return (bytes / 2 / sampleRate) * 1_000;
};

const languageOf = (languageTag: string): string => languageTag.split('-')[0] ?? languageTag;

const isOpen = (request: Request): boolean => !request.complete && !request.failure;

/**
 * Plays speech the server synthesizes and hands an utterance to the phone's own voice when the
 * server fails, disconnects or is late. Audio that was already heard is not repeated: only the
 * clauses after it are. Without an available server it is the phone's voice and nothing else.
 *
 * One request is in flight at a time: the server refuses a request that waited too long, even
 * behind this phone's own, and can only drop all of them at once.
 */
export class ServerTtsEngine implements TtsEngine, ServerSpeechEvents {
  private active: Active | null = null;
  private next: Plan | null = null;
  private inFlight: { utteranceId: string; request: Request } | null = null;
  private nextRequestId = 0;
  private nextLineId = 0;
  private readonly shortening = new Map<string, (text: string) => void>();
  private misses = 0;
  private pausedUntil = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private readonly finished = new Set<(utteranceId: string) => void>();
  private readonly failed = new Set<(utteranceId: string) => void>();

  constructor(
    private readonly native: TtsEngine,
    private readonly server: ServerSpeechPort,
    private readonly playback: SpeechPlayback,
    private readonly onFallback: (reason: FallbackReason) => void = () => {},
  ) {
    native.onFinished((id) => this.active?.mode === 'native' && this.settle(id, this.finished));
    native.onFailed((id) => this.active?.mode === 'native' && this.settle(id, this.failed));
    playback.onFinished((id) => this.handlePlaybackEnd(id, this.finished));
    playback.onFailed((id, playedMs) => this.handlePlaybackFailed(id, playedMs));
  }

  get distinguishesSpeakers(): boolean {
    return this.isUsable;
  }

  /** A server that keeps failing is left alone for a while, so lines don't each wait for it. */
  private get isUsable(): boolean {
    return Date.now() >= this.pausedUntil && this.server.isAvailable();
  }

  get isAudible(): boolean {
    const { active } = this;
    if (!active || active.mode === 'native') return true;
    if (active.played.length === 0) return false;
    return active.closed || Date.now() < active.audioEndsAt + AUDIBLE_TAIL_MS;
  }

  get isBusyForLong(): boolean {
    const { active } = this;
    if (!active || active.mode === 'native') return active !== null;
    return !active.closed || active.audioEndsAt - Date.now() >= BUSY_FOR_LONG_MS;
  }

  setOutputRoute(route: OutputRoute): void {
    this.native.setOutputRoute(route);
  }

  onFinished(cb: (utteranceId: string) => void): TtsSubscription {
    this.finished.add(cb);
    return { remove: () => this.finished.delete(cb) };
  }

  onFailed(cb: (utteranceId: string) => void): TtsSubscription {
    this.failed.add(cb);
    return { remove: () => this.failed.delete(cb) };
  }

  /** Asks ahead. Repeated calls for a line that grew ask only for the words that were added. */
  prefetch(text: string, languageTag: string, rate: number, speaker?: string): void {
    if (!this.isUsable) return;
    this.next = this.planFor(text, rate, { language: languageOf(languageTag), speaker });
    this.sendNext();
  }

  shorten(text: string, languageTag: string, onShort: (text: string) => void): boolean {
    if (!this.isUsable || !this.server.canShorten()) return false;
    const lineId = String(++this.nextLineId);
    this.shortening.set(lineId, onShort);
    this.shortening.delete(String(this.nextLineId - SHORTENING_KEPT));
    this.server.shorten({ lineId, text, language: languageOf(languageTag) });
    return true;
  }

  onShortened({ lineId, text }: { lineId: string; text: string }): void {
    const onShort = this.shortening.get(lineId);
    this.shortening.delete(lineId);
    onShort?.(text);
  }

  speak(id: string, text: string, languageTag: string, rate: number, speaker?: string): void {
    const plan = this.isUsable
      ? this.planFor(text, rate, { language: languageOf(languageTag), speaker })
      : null;
    if (!plan) this.discardNext();
    this.next = null;
    this.active = {
      id,
      languageTag,
      rate,
      mode: plan ? 'server' : 'native',
      plan,
      request: 0,
      chunk: 0,
      played: [],
      sampleRate: 0,
      audioEndsAt: Date.now(),
      closed: false,
      rest: '',
    };
    if (plan) this.advance();
    else this.native.speak(id, text, languageTag, rate);
  }

  stopSpeaking(): void {
    const playing = this.active?.mode === 'server' && this.active.played.length > 0;
    this.active = null;
    this.next = null;
    this.shortening.clear();
    this.clearTimer();
    if (playing) this.playback.stop();
    this.native.stopSpeaking();
    if (this.inFlight) this.dropInFlight();
  }

  onSpeech(chunk: SpeechChunk): void {
    if (this.inFlight?.utteranceId !== chunk.utteranceId) return;
    const { request } = this.inFlight;
    if (chunk.seq < request.chunks.length) return;
    if (chunk.seq > request.chunks.length) {
      request.failure = 'server';
      this.dropInFlight();
    } else {
      this.misses = 0;
      request.chunks.push(chunk);
      request.complete = chunk.last;
      if (chunk.last) this.inFlight = null;
    }
    this.advance();
  }

  onSpeechFailed({ utteranceId, reason }: { utteranceId: string; reason: string }): void {
    if (this.inFlight?.utteranceId !== utteranceId) return;
    log.warn('the server could not speak', reason);
    this.inFlight.request.failure = 'server';
    this.inFlight = null;
    this.advance();
  }

  onDisconnected(): void {
    this.shortening.clear();
    this.inFlight = null;
    for (const plan of [this.active?.plan, this.next])
      plan?.requests.filter(isOpen).forEach((request) => (request.failure = 'disconnected'));
    this.advance();
  }

  private planFor(text: string, rate: number, voice: Voice): Plan {
    const { next } = this;
    if (next && next.language === voice.language && next.speaker === voice.speaker) {
      const added = continuationOf(next.text, text, voice.language);
      if (added !== null) {
        next.requests.push(...this.requestsFor(added, rate, voice));
        next.text = text;
        return next;
      }
    }
    this.discardNext();
    return { ...voice, text, requests: this.requestsFor(text, rate, voice) };
  }

  private requestsFor(text: string, rate: number, { language, speaker }: Voice): Request[] {
    return splitRequests(text, language).map((part) => ({
      text: part,
      language,
      rate,
      ...(speaker && { speaker }),
      chunks: [],
      complete: false,
      failure: null,
    }));
  }

  /** The utterance being spoken comes first, then the one after it. */
  private sendNext(): void {
    if (this.inFlight) return;
    const current = this.active?.mode === 'server' && !this.active.closed ? this.active.plan : null;
    const request = current?.requests.find(isOpen) ?? this.next?.requests.find(isOpen);
    if (!request) return;
    const utteranceId = String(++this.nextRequestId);
    this.inFlight = { utteranceId, request };
    const { text, language, rate, speaker } = request;
    this.server.speak({ utteranceId, text, language, rate, ...(speaker && { speaker }) });
  }

  private dropInFlight(): void {
    this.inFlight = null;
    this.server.stopSpeaking();
  }

  private discardNext(): void {
    if (this.inFlight && this.next?.requests.includes(this.inFlight.request)) this.dropInFlight();
    this.next = null;
  }

  /** Hands over every chunk that is due, then waits for the next one or for playback to end. */
  private advance(): void {
    this.playDue();
    this.sendNext();
  }

  private playDue(): void {
    const { active } = this;
    if (!active?.plan || active.mode !== 'server' || active.closed) return;
    const { requests } = active.plan;
    for (;;) {
      const request = requests[active.request];
      if (!request) return this.close(active, '');
      const chunk = request.chunks[active.chunk];
      if (chunk) {
        const ends = chunk.last && active.request === requests.length - 1;
        if (!this.play(active, this.hurried(chunk, request.rate, active.rate), ends)) return;
        if (ends) return;
      } else if (request.complete) {
        active.request += 1;
        active.chunk = 0;
      } else if (request.failure) {
        return this.fallBack(active, request.failure);
      } else {
        const due = active.audioEndsAt + CHUNK_TIMEOUT_MS;
        return this.setTimer(due - Date.now(), () => {
          this.fallBack(active, 'timeout');
          this.sendNext();
        });
      }
    }
  }

  /** Audio made before lines piled up is played faster, without a change of pitch. */
  private hurried(chunk: SpeechChunk, madeFor: number, wanted: number): SpeechChunk {
    if (wanted <= NORMAL_RATE || !chunk.audio || !this.server.canHurry()) return chunk;
    const { audio, cuts } = hurryAudio(chunk.audio, chunk.sampleRate, wanted / madeFor);
    this.server.hurried({ utteranceId: chunk.utteranceId, seq: chunk.seq, ...cuts });
    return { ...chunk, audio };
  }

  /** False when playback failed at once, which has already moved the utterance on. */
  private play(active: Active, chunk: SpeechChunk, ends: boolean): boolean {
    const length = durationMs(chunk);
    active.played.push({
      endMs: (active.played.at(-1)?.endMs ?? 0) + length,
      textBefore: this.unheardText(active),
    });
    active.chunk += 1;
    active.sampleRate = chunk.sampleRate;
    active.audioEndsAt = Math.max(Date.now(), active.audioEndsAt) + length;
    if (ends) this.expectPlaybackEnd(active);
    try {
      this.playback.play(active.id, chunk.audio, chunk.sampleRate, ends);
    } catch (error) {
      log.warn('could not play speech', error);
      const unplayed = Math.max(0, active.audioEndsAt - Date.now());
      this.handlePlaybackFailed(active.id, (active.played.at(-1)?.endMs ?? 0) - unplayed);
    }
    return this.active === active && active.mode === 'server';
  }

  private unheardText({ plan, request, chunk }: Active): string {
    if (!plan) return '';
    const [current, ...later] = plan.requests.slice(request);
    if (!current) return '';
    const heard = current.chunks.slice(0, chunk).map(({ text }) => text);
    const started = textAfterClauses(current.text, heard, plan.language);
    return joinTexts([started, ...later.map(({ text }) => text)], plan.language);
  }

  private fallBack(active: Active, reason: FallbackReason): void {
    if (this.active !== active) return;
    this.report(reason);
    const rest = this.unheardText(active);
    this.abandonRequests(active);
    if (active.played.length > 0) this.close(active, rest);
    else this.speakNatively(active, rest);
  }

  /** Frees the server of what this utterance still waits for; the next line may then be asked for. */
  private abandonRequests({ plan }: Active): void {
    if (this.inFlight && plan?.requests.includes(this.inFlight.request)) this.dropInFlight();
  }

  /** Ends the audio handed over so far; `rest` is spoken by the phone once it has been heard. */
  private close(active: Active, rest: string): void {
    if (active.played.length === 0) return this.settle(active.id, this.finished);
    active.rest = rest;
    this.expectPlaybackEnd(active);
    try {
      this.playback.play(active.id, '', active.sampleRate, true);
    } catch (error) {
      log.warn('could not finish speech', error);
      this.handlePlaybackEnd(active.id, this.failed);
    }
  }

  private expectPlaybackEnd(active: Active): void {
    active.closed = true;
    this.setTimer(active.audioEndsAt - Date.now() + PLAYBACK_GRACE_MS, () => {
      log.warn('playback never reported its end');
      this.playback.stop();
      this.handlePlaybackEnd(active.id, this.failed);
    });
  }

  private handlePlaybackEnd(id: string, listeners: Set<(utteranceId: string) => void>): void {
    const { active } = this;
    if (active?.id !== id || active.mode !== 'server' || !active.closed) return;
    if (active.rest) this.speakNatively(active, active.rest);
    else this.settle(id, listeners);
  }

  private handlePlaybackFailed(id: string, playedMs: number): void {
    const { active } = this;
    if (active?.id !== id || active.mode !== 'server') return;
    this.report('playback');
    this.playback.stop();
    const unheard = active.played.find(({ endMs }) => endMs > playedMs + PLAYED_TOLERANCE_MS);
    const rest = unheard
      ? unheard.textBefore
      : active.closed
        ? active.rest
        : this.unheardText(active);
    this.abandonRequests(active);
    this.speakNatively(active, rest);
    this.sendNext();
  }

  private speakNatively(active: Active, text: string): void {
    this.clearTimer();
    active.mode = 'native';
    if (text) this.native.speak(active.id, text, active.languageTag, active.rate);
    else this.settle(active.id, this.finished);
  }

  private settle(id: string, listeners: Set<(utteranceId: string) => void>): void {
    if (this.active?.id !== id) return;
    this.active = null;
    this.clearTimer();
    listeners.forEach((listener) => listener(id));
  }

  private report(reason: FallbackReason): void {
    if (reason === 'timeout' || reason === 'server') {
      this.misses += 1;
      if (this.misses >= MISSES_BEFORE_PAUSE) {
        this.misses = 0;
        this.pausedUntil = Date.now() + PAUSE_MS;
      }
    }
    log.warn('falling back to the phone voice', reason);
    this.onFallback(reason);
  }

  private setTimer(ms: number, run: () => void): void {
    this.clearTimer();
    this.timer = setTimeout(run, Math.max(0, ms));
  }

  private clearTimer(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
  }
}
