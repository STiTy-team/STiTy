import { sameLanguages, sessionLanguages } from './session-languages';
import {
  ApiError,
  AUDIO_FORMAT,
  SessionOpenError,
  SessionRefusedError,
  type AudioHintMessage,
  type CapacityMessage,
  type ConfiguredMessage,
  type SessionLanguages,
  type ConversationContext,
  type DeviceInfo,
  type RoomMessage,
  type FinalMessage,
  type FoldMessage,
  type LiveOpenOptions,
  type LiveSession,
  type PartialMessage,
} from '@/api';
import { hasVoice } from '@/config/features';
import { normalizeLanguageCode, type LanguageCode } from '@/domain/languages';
import type { OutputMode } from '@/domain/output-modes';
import { newRoom, type Room } from '@/domain/rooms';
import type { SpeakerNames } from '@/domain/speakers';
import { createLogger } from '@/lib/logger';
import { MicrophonePermissionError } from '@/services/audio/microphone';
import { AdaptiveEchoGuard, hasSpeechEnergy, silenceFrame } from '@/services/audio/speech-energy';
import type { ServerSpeechPort } from '@/services/speech/server-tts-engine';
import type { SpokenUtterance, Utterance } from '@/services/speech/speech-player';
import type { TelemetryEvent } from '@/services/telemetry';

import { AudioHintDisplay, SilentMicrophone } from './audio-hint';
import { ConversationError, type ConversationErrorCode } from './conversation-error';
import {
  canStart,
  isConnecting,
  isInConversation,
  nextPhase,
  type ConversationEvent,
  type ConversationPhase,
} from './conversation-machine';
import {
  type ConversationState,
  conversationActions as actions,
  elapsedMsOf,
  selectCanSetContext,
  selectChoosesLanguages,
  selectInRoom,
  selectMicOff,
  useConversationStore,
  usePresentingStore,
} from './conversation-store';
import {
  clearLines,
  closeAllLines,
  closeLine,
  CLOSING_LINE_LIMIT_MS,
  correctedWords,
  giveUpLine,
  hearPartial,
  hearPiece,
  isEarlyPiece,
  NO_LIVE_LINES,
  type LiveLine,
  type LiveLines,
} from './live-lines';
import { HeldAudio, SentAudio } from './held-audio';
import { LanguageSuggester } from './language-suggestion';
import { NOT_READY } from './live-space';
import { planPlayback, sessionRoute } from './playback-policy';
import { RecordNames } from './record-names';
import {
  contextChanges,
  conversationContext,
  EMPTY_CONTEXT,
  startingContext,
} from './speaker-glossary';
import type { LivePartial } from './transcript';
import type {
  AudioOutputPort,
  MicrophonePort,
  ServerMonitorPort,
  SessionPreferences,
  SpeechPort,
} from './ports';

const SERVER_READY_TIMEOUT_MS = 30_000;
export const CONTEXT_DEBOUNCE_MS = 600;
const SPEAKER_ECHO_TAIL_CHUNKS = 3;
/** A translation that comes later than this after its line is shown but not spoken. */
export const LATE_SPEECH_LIMIT_MS = 6_000;

const UNANSWERED_SPEECH_MS = 2_000;
const LONGEST_UNSEEN_LOSS_MS = 8_000;
export const GAP_MARK_DELAY_MS = 1_000;

/** How long to wait before each try to reconnect; after the last one the conversation pauses. */
export const RECONNECT_PAUSES_MS = [0, 1_000, 2_000, 4_000, 8_000, 8_000];
/** No try starts later than this: the server gives the seat away after 45 s. */
const RECONNECT_WINDOW_MS = 40_000;
/** The last word often ends after the finger lifts. */
export const TALK_TAIL_MS = 200;

const RECONNECT_TIMEOUT_MS = 8_000;
/** A connection that lasted this long makes the next loss a new one, with all its tries. */
export const STABLE_CONNECTION_MS = 5_000;
/** Two phones on one seat take turns with pauses of up to 8 s; that is no stable connection. */
const STABLE_SEAT_MS = 10_000;

const log = createLogger('conversation');

type OpenSession = (options: LiveOpenOptions) => Promise<LiveSession>;

export type ConversationDependencies = {
  monitor: ServerMonitorPort;
  openSession: OpenSession;
  /** The scripted introduction: no server and no microphone. */
  openIntro: OpenSession;
  output: AudioOutputPort;
  preferences: () => SessionPreferences;
  device: () => DeviceInfo;
  onCapacity: (capacity: { active: number; max: number }) => void;
  createMicrophone: (options: {
    sampleRate: number;
    chunkSamples: number;
    onChunk: (pcm: ArrayBuffer) => void;
    onFailure: (error: Error) => void;
  }) => MicrophonePort;
  createSpeechPlayer: (
    onSpoken: (utterance: SpokenUtterance) => void,
    server: ServerSpeechPort,
    onSpeaking: (utterances: readonly Utterance[]) => void,
  ) => SpeechPort;
  saveSpeakerNames: (recordId: string, names: SpeakerNames) => Promise<void>;
  track: (event: TelemetryEvent) => void;
  feedback: { translationArrived: () => void };
};

/** What the End screen needs once the transcript is cleared. */
export type EndedConversation = { conversationId: string | null; sentences: number };

/** End and the background cancel an attempt and clean up themselves. */
class AttemptCancelled extends Error {}

/**
 * One start or resume. Each step checks it after its `await`, so a step that finishes after
 * End, the background or a lost connection goes no further.
 */
class Attempt {
  private reason: Error | null = null;

  get cancelled(): boolean {
    return this.reason instanceof AttemptCancelled;
  }

  get stopped(): boolean {
    return this.reason !== null;
  }

  cancel(): void {
    this.reason ??= new AttemptCancelled();
  }

  /** The attempt's own catch handles this one, as a failed start or resume. */
  fail(error: unknown): void {
    this.reason ??= error instanceof Error ? error : new Error(String(error));
  }

  check(): void {
    if (this.reason) throw this.reason;
  }
}

/** This phone's place in the room, kept by the server for a while after a lost connection. */
type Seat = { token: string; received: number; left: boolean };

const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * Runs a conversation: microphone → live session → transcript store → speech. Translation comes
 * from the server. It lives outside React so the flow can be read top to bottom and tested with
 * fakes. Every phase change goes through `transition()`.
 */
export class ConversationController {
  private session: LiveSession | null = null;
  /** Bumped per opened session, so a late event from a closed one is ignored. */
  private generation = 0;
  /** A session closed by a background pause; its closing finals still belong in the transcript. */
  private draining: number | null = null;
  private attempt: Attempt | null = null;
  private readonly microphone: MicrophonePort;
  private readonly speech: SpeechPort;
  private pausedByBackground = false;
  private inBackground = false;
  private startedAt: number | null = null;
  private firstTranslationTracked = false;
  private readonly echoGuard = new AdaptiveEchoGuard(SPEAKER_ECHO_TAIL_CHUNKS);
  /** The newest committed segment, so extra finals for other targets join its bubble. */
  private lastFinal: { segment: string; entryId: string } | null = null;
  /** Server segment id -> transcript entry, so a brig `fold` can edit the line it retracts. */
  private segmentEntries = new Map<string, string>();
  /** Lines shown before their translation, by segment and target, and when. */
  private pendingLines = new Map<string, { entryId: string; language?: string; shownAt: number }>();
  private readonly utteranceLines = new WeakMap<Utterance, string>();
  private shownLanguages = new Set<string>();
  /** What the server translates into what now, as far as it has said so. */
  private appliedLanguages: SessionLanguages | null = null;
  /** Lines begun before the last change; whether its languages count for them isn't known. */
  private linesBeforeChange = new Set<string>();
  private lines: LiveLines = NO_LIVE_LINES;
  private gap: Gap | null = null;
  private gapTimers: ReturnType<typeof setTimeout>[] = [];
  private lastSpokeAt = 0;
  private lastHeardAt = 0;
  private closingTimers = new Map<string, ReturnType<typeof setTimeout>>();
  private readonly heldAudio = new HeldAudio();
  private readonly sentAudio = new SentAudio();
  private unheardAudio: ArrayBuffer[] = [];
  private readonly silentMicrophone = new SilentMicrophone((silent) =>
    this.audioHint.receive(silent ? 'mic_silent' : ''),
  );
  /** A loud chunk over our own voice; the next one says whether a person is speaking. */
  private undecided: ArrayBuffer | null = null;
  private readonly audioHint = new AudioHintDisplay(actions.setAudioHint);
  private readonly suggester = new LanguageSuggester(actions.suggestLanguage);
  private listedLanguages: readonly LanguageCode[] = [];
  /** The topic and terms the server last got from this conversation. */
  private sentContext: ConversationContext = EMPTY_CONTEXT;
  private contextTimer: ReturnType<typeof setTimeout> | null = null;
  private recordNames: RecordNames | null = null;
  /** Host room controls pressed while disconnected, flushed once the session reopens. */
  private pendingRoomControls = new Map<string, (session: LiveSession) => void>();
  private seat: Seat | null = null;
  /** Sound goes on for a moment after the talk button is released, so the last word is whole. */
  private talkTail: ReturnType<typeof setTimeout> | null = null;
  private connectedAt = 0;
  private reconnectTries = 0;
  private reconnectAttempt: Attempt | null = null;

  constructor(private readonly deps: ConversationDependencies) {
    this.microphone = deps.createMicrophone({
      ...AUDIO_FORMAT,
      onChunk: (pcm) => this.handleAudio(pcm),
      onFailure: () => this.handleMicrophoneFailure(),
    });
    this.speech = deps.createSpeechPlayer(
      (spoken) =>
        this.session?.logSpeech({
          text: spoken.text,
          lang: spoken.language,
          start: spoken.startedAt,
          end: spoken.endedAt,
        }),
      {
        isAvailable: () =>
          this.session?.isOpen === true &&
          this.session.speech &&
          this.deps.preferences().serverVoice,
        canShorten: () => this.session?.isOpen === true && this.session.shortens,
        canHurry: () => this.session?.isOpen === true && this.session.hurries,
        hurried: (speech) => this.session?.hurried(speech),
        speak: (request) => this.session?.speak(request),
        shorten: (request) => this.session?.shorten(request),
        stopSpeaking: () => this.session?.stopSpeaking(),
      },
      (utterances) =>
        actions.setSpeaking(utterances.flatMap((each) => this.utteranceLines.get(each) ?? [])),
    );
  }

  /**
   * `demo` plays the scripted introduction through the same session flow. `room` joins someone
   * else's conversation; otherwise a retry keeps its room and a new start gets one to invite to.
   */
  async start({
    demo = false,
    room,
    reading = useConversationStore.getState().reading,
  }: { demo?: boolean; room?: Room; reading?: boolean } = {}): Promise<void> {
    if (!canStart(this.phase)) return;
    this.transition('start');
    actions.fail(null);
    actions.setDemo(demo);
    actions.setRoom(demo ? null : (room ?? useConversationStore.getState().room ?? newRoom()));
    if (room) actions.setGuest(true);
    actions.setReading(reading);

    const { myLanguage, peerLanguage } = this.deps.preferences();
    if (!demo && myLanguage === peerLanguage) {
      this.transition('startFailed');
      actions.fail('sameLanguage');
      return;
    }

    this.listedLanguages = this.deps.preferences().languages;
    actions.setReady(NOT_READY);
    this.heldAudio.clear();
    await this.runStart(this.beginAttempt());
  }

  tryAgain(): void {
    const { phase } = this;
    if (phase !== 'starting' && phase !== 'resuming') return;
    const attempt = this.beginAttempt();
    if (phase === 'resuming') {
      void this.runResume(attempt);
      return;
    }
    this.deps.monitor.stop();
    this.deps.monitor.start();
    void this.runStart(attempt);
  }

  /** The microphone is asked for in the press itself, while the server is still connecting. */
  private async runStart(attempt: Attempt): Promise<void> {
    try {
      await Promise.all([this.capture(attempt), this.reachServer(attempt)]);
      this.finishAttempt(attempt);
      this.transition('started');
      this.sendHeldAudio();
      this.markStarted();
    } catch (error) {
      if (attempt.cancelled) return;
      attempt.fail(error);
      this.finishAttempt(attempt);
      this.releaseTransport();
      this.deps.output.release();
      if (!this.inBackground) this.deps.monitor.start();
      this.transition('startFailed');
      this.fail(errorCode(error));
    }
  }

  private async reachServer(attempt: Attempt): Promise<void> {
    if (!this.isDemo) {
      const ready = await this.deps.monitor.waitUntilReady(SERVER_READY_TIMEOUT_MS);
      attempt.check();
      if (!ready) throw new ConversationError('serverUnreachable');
      this.deps.monitor.stop();
    }
    await this.connect(attempt);
    actions.setReady({ server: true });
  }

  private sendAudio(pcm: ArrayBuffer): void {
    if (!this.session) return;
    this.session.sendAudio(pcm);
    this.sentAudio.add(pcm);
  }

  private sendMissedAudio(): void {
    const unheard = this.sendsMissedAudio(useConversationStore.getState()) ? this.unheardAudio : [];
    this.unheardAudio = [];
    if (!this.heldAudio.hasSpeech && !unheard.some(hasSpeechEnergy)) {
      this.heldAudio.clear();
      return;
    }
    unheard.forEach((pcm) => this.sendAudio(pcm));
    this.sendHeldAudio();
  }

  private sendHeldAudio(): void {
    if (this.heldAudio.hasSpeech) actions.markSpeechPending();
    this.heldAudio.release((pcm) => this.sendAudio(pcm));
  }

  pause(): void {
    if (!this.transition('pause')) return;
    this.pausedByBackground = false;
    this.endLine();
    this.stopCapture({ keepLines: !this.isDemo });
    // A script keeps playing while its session is open, so a paused demo closes it.
    if (this.isDemo) this.closeSession();
  }

  /** A failed resume stays paused and closes the session it opened. */
  async resume(): Promise<void> {
    if (!this.transition('resume')) return;
    actions.fail(null);
    if (this.reconnecting) return this.captureWhileReconnecting();
    this.reconnectTries = 0;
    actions.setReady({ server: this.session?.isOpen === true });
    await this.runResume(this.beginAttempt());
  }

  private async runResume(attempt: Attempt): Promise<void> {
    try {
      await this.connectAndCapture(attempt);
      this.finishAttempt(attempt);
      this.transition('started');
      this.markStarted();
    } catch (error) {
      if (attempt.cancelled) return;
      this.finishAttempt(attempt);
      this.releaseTransport();
      this.transition('resumeFailed');
      this.fail(this.codeAfterRefusal(error));
    }
  }

  end(): EndedConversation {
    const { conversationId, entries, demo, recordedMs, recordingSince } =
      useConversationStore.getState();
    if (this.startedAt !== null && !demo) {
      const running = recordingSince === null ? 0 : Date.now() - recordingSince;
      this.deps.track({ name: 'session_ended', durationMs: recordedMs + running });
    }
    this.transition('end');
    this.cancelAttempt();
    this.startedAt = null;
    this.pausedByBackground = false;
    this.leaveLostSeat();
    this.releaseTransport();
    this.seat = null;
    this.reconnectTries = 0;
    this.deps.output.release();
    this.cancelContextUpdate();
    this.pendingRoomControls.clear();
    this.sentContext = EMPTY_CONTEXT;
    this.saveSpeakerNames();
    this.recordNames = null;
    this.forgetGap();
    this.suggester.forget();
    this.setLines(clearLines(this.lines));
    actions.reset();
    this.transition('ended');
    if (!this.inBackground) this.deps.monitor.start();
    return { conversationId: demo ? null : conversationId, sentences: entries.length };
  }

  /** Push-to-talk: audio reaches the server only while the button is held. */
  setTalking(talking: boolean): void {
    if (this.phase !== 'recording') return;
    const released = !talking && useConversationStore.getState().talking;
    actions.setTalking(talking);
    this.cancelTalkTail();
    this.undecided = null;
    if (talking) {
      this.echoGuard.clearTail();
      this.speech.stop();
    } else if (released) {
      this.talkTail = setTimeout(() => {
        this.talkTail = null;
        this.endLine();
      }, TALK_TAIL_MS);
    }
  }

  private endLine(): void {
    if (this.session?.endsLines) this.session.endLine();
  }

  private cancelTalkTail(): void {
    if (this.talkTail) clearTimeout(this.talkTail);
    this.talkTail = null;
  }

  /** Inviting turns this conversation into a room; it stays one until it ends. */
  invite(): void {
    const { room } = useConversationStore.getState();
    if (!room || room.shared) return;
    actions.setRoom({ ...room, shared: true });
    this.speech.stop();
  }

  prepareMicrophone(): void {
    this.microphone.start().catch(() => log.debug('the microphone did not start in advance'));
  }

  releaseMicrophone(): void {
    this.microphone.stop();
  }

  async turnMicrophoneOn(): Promise<void> {
    if (!isInConversation(this.phase) || !this.isReading) return;
    actions.setReading(false);
    await this.openMicrophone();
  }

  turnMicrophoneOff(): void {
    if (!isInConversation(this.phase) || this.isReading) return;
    this.readOnly();
    this.session?.finishSpeaking();
  }

  setMic(participantId: string, canSpeak: boolean): void {
    if (this.session?.isOpen) {
      this.session.setMic(participantId, canSpeak);
      return;
    }
    if (!isInConversation(this.phase)) return;
    this.pendingRoomControls.set(`mic:${participantId}`, (s) => s.setMic(participantId, canSpeak));
  }

  setAllMics(canSpeak: boolean): void {
    if (this.session?.isOpen) {
      this.session.setAllMics(canSpeak);
      return;
    }
    if (!isInConversation(this.phase)) return;
    for (const key of this.pendingRoomControls.keys()) {
      if (key.startsWith('mic:')) this.pendingRoomControls.delete(key);
    }
    this.pendingRoomControls.set('allMics', (s) => s.setAllMics(canSpeak));
  }

  removeParticipant(participantId: string): void {
    if (this.session?.isOpen) {
      this.session.removeParticipant(participantId);
      return;
    }
    if (!isInConversation(this.phase)) return;
    this.pendingRoomControls.delete(`mic:${participantId}`);
    this.pendingRoomControls.set(`remove:${participantId}`, (s) =>
      s.removeParticipant(participantId),
    );
  }

  private flushPendingRoomControls(): void {
    if (!this.session?.isOpen || this.pendingRoomControls.size === 0) return;
    const queued = Array.from(this.pendingRoomControls.values());
    this.pendingRoomControls.clear();
    for (const send of queued) send(this.session);
  }

  applyOutputMode(mode: OutputMode): void {
    if (!isInConversation(this.phase)) return;
    this.speech.stop();
    this.deps.output.route(sessionRoute(mode));
  }

  applyLanguages(): void {
    if (!isInConversation(this.phase)) return;
    const { languages, myLanguage, peerLanguage } = this.deps.preferences();
    this.suggester.followList(languages, this.listedLanguages);
    this.listedLanguages = languages;
    if (myLanguage === peerLanguage) return;
    this.shownLanguages.add(myLanguage).add(peerLanguage);
    if (!this.session?.isOpen) return;
    actions.setApplyingLanguages(!this.isDemo);
    this.session.configure(this.languagesWanted());
  }

  refuseLanguage(): void {
    this.suggester.refuse();
  }

  applyServerRecording(): void {
    if (!isInConversation(this.phase) || this.isDemo) return;
    this.session?.setRecording(this.deps.preferences().serverRecording);
  }

  /**
   * Waits for a pause in editing; without a session, the next one starts with the change. The
   * record gets new names at once, because its request doesn't need a session.
   */
  applyContext(): void {
    this.saveSpeakerNames();
    this.cancelContextUpdate();
    this.contextTimer = setTimeout(() => this.sendContext(), CONTEXT_DEBOUNCE_MS);
  }

  applyMuted(muted: boolean): void {
    if (muted) this.speech.stop();
  }

  /**
   * The OS may suspend the app at any moment, so the socket and microphone are released. A start
   * or resume in flight is cancelled; returning to the foreground resumes.
   */
  enterBackground(): void {
    this.inBackground = true;
    const phase = this.phase;
    if (isConnecting(phase) || phase === 'recording') {
      this.cancelAttempt();
      this.transition('background');
      this.pausedByBackground = true;
      this.stopCapture({ keepLines: phase === 'recording' });
      this.stepAway({ keepFinals: phase === 'recording' });
    } else if (phase === 'paused') {
      this.cancelAttempt();
      this.stepAway();
    }
    this.deps.monitor.stop();
  }

  enterForeground(): void {
    this.inBackground = false;
    const phase = this.phase;
    if (phase === 'paused' && this.pausedByBackground) {
      this.pausedByBackground = false;
      void this.resume();
    } else if (canStart(phase)) {
      this.deps.monitor.start();
    }
  }

  private get phase(): ConversationPhase {
    return useConversationStore.getState().phase;
  }

  private get reconnecting(): boolean {
    return this.attempt !== null && this.attempt === this.reconnectAttempt;
  }

  private get isGuest(): boolean {
    return useConversationStore.getState().guest;
  }

  private get isReading(): boolean {
    return useConversationStore.getState().reading;
  }

  private get isDemo(): boolean {
    return useConversationStore.getState().demo;
  }

  /** The only place the phase changes. False when the event does not apply now. */
  private transition(event: ConversationEvent): boolean {
    const next = nextPhase(this.phase, event);
    if (next === null) return false;
    actions.setPhase(next);
    return true;
  }

  private beginAttempt(): Attempt {
    this.attempt?.cancel();
    this.attempt = new Attempt();
    return this.attempt;
  }

  private finishAttempt(attempt: Attempt): void {
    if (this.attempt === attempt) this.attempt = null;
  }

  private cancelAttempt(): void {
    this.attempt?.cancel();
    this.attempt = null;
  }

  private async connectAndCapture(attempt: Attempt): Promise<void> {
    await this.connect(attempt);
    actions.setReady({ server: true });
    await this.capture(attempt);
  }

  private async capture(attempt: Attempt): Promise<void> {
    if (this.isDemo || this.isReading) return;
    await this.openMicrophone();
    attempt.check();
  }

  private async openMicrophone(): Promise<void> {
    try {
      await this.microphone.start();
    } catch (error) {
      if (!this.isGuest) throw error;
      if (isInConversation(this.phase)) this.readOnly({ refused: true });
    }
    if (this.isReading || !isInConversation(this.phase)) return;
    this.deps.output.route(sessionRoute(this.deps.preferences().outputMode));
  }

  private readOnly({ refused = false } = {}): void {
    this.microphone.stop();
    this.resetEchoGuard();
    this.clearHints();
    this.lastSpokeAt = 0;
    actions.setReading(true, refused);
    actions.setReady({ microphone: false });
    actions.stopWaitingForSpeech();
    actions.setTalking(false);
  }

  private handleMicrophoneFailure(): void {
    if (this.isGuest && isInConversation(this.phase)) this.readOnly({ refused: true });
    else this.interrupt('microphoneUnavailable');
  }

  /** A resumed session names the same record, so the server appends instead of starting anew. */
  private async connect(attempt: Attempt, timeoutMs?: number): Promise<void> {
    const demo = this.isDemo;
    if (!this.session?.isOpen) {
      const { room } = useConversationStore.getState();
      const generation = ++this.generation;
      const { myLanguage, peerLanguage } = this.deps.preferences();
      this.shownLanguages = new Set([myLanguage, peerLanguage]);
      const canSetContext = selectCanSetContext(useConversationStore.getState());
      const context = conversationContext(useConversationStore.getState());
      const current = () => generation === this.generation;
      const wanted = () => current() || this.draining === generation;
      const open = demo ? this.deps.openIntro : this.deps.openSession;
      const options = this.sessionOptions();
      const session = await open({
        ...options,
        ...(timeoutMs && { timeoutMs }),
        context: canSetContext ? startingContext(context, this.sentContext) : {},
        handlers: {
          onPartial: (message) => current() && this.handlePartial(message),
          onFinal: (message) => {
            if (!wanted()) return;
            if (current()) this.countReceived();
            this.handleFinal(message);
          },
          onFold: (message) => {
            if (!wanted()) return;
            if (current()) this.countReceived();
            this.handleFold(message);
          },
          onCapacity: (message) => current() && this.handleCapacity(message),
          onConfigured: (message) => current() && this.handleConfigured(message),
          onRoom: (message) => current() && this.handleRoom(message),
          onSpeech: (message) => current() && this.speech.server?.onSpeech(message),
          onSpeechFailed: (message) => current() && this.speech.server?.onSpeechFailed(message),
          onShortened: (message) => current() && this.speech.server?.onShortened(message),
          onAudioHint: (message) => current() && this.handleAudioHint(message),
          onLost: (reason) => current() && this.handleConnectionLost(reason),
          onComplete: () => current() && this.handleComplete(),
        },
      });
      if (attempt.stopped) {
        if (this.seat && !this.seat.left) session.stepAway();
        else void session.close();
      }
      attempt.check();
      this.session = session;
      this.appliedLanguages = options.languages;
      this.linesBeforeChange.clear();
      this.connectedAt = Date.now();
      this.takeSeat(session);
      this.unheardAudio = session.resumed ? this.sentAudio.after(session.audioReceived) : [];
      this.sentAudio.restart(session.audioReceived);
      if (canSetContext) this.sentContext = context;
      const { conversationId } = useConversationStore.getState();
      actions.setConversationId(session.conversationId ?? conversationId);
      this.saveSpeakerNames();
      if (!session.resumed) {
        this.pendingLines.clear();
        this.segmentEntries.clear();
        actions.stopAwaitingTranslation();
        this.restartSpeakers();
      }
      this.sendContext();
      if (!sameLanguages(options.languages, this.languagesWanted())) this.applyLanguages();
      actions.setParticipantId(session.participantId);
      actions.setServerSpeech(session.speech);
      if (room) {
        actions.setRoom({ ...room, code: session.roomCode ?? room.code, joining: false });
      }
    }
  }

  private sessionOptions(): Omit<LiveOpenOptions, 'handlers' | 'context'> {
    const { saveRequested, serverRecording } = this.deps.preferences();
    const { conversationId, room, roster, participantId, demo } = useConversationStore.getState();
    const guest = roster !== null && roster.hostId !== participantId;
    return {
      languages: this.languagesWanted(),
      save: !demo && saveRequested && !room?.shared,
      conversationId,
      // A guest coming back to a room that has closed must not open an empty one under its code.
      room: room && { ...room, joining: room.joining || guest },
      recording: !demo && serverRecording,
      device: this.deps.device(),
      ...(this.seat && { resume: { token: this.seat.token, received: this.seat.received } }),
    };
  }

  private takeSeat({ resumeToken, resumed }: LiveSession): void {
    const received = resumed ? (this.seat?.received ?? 0) : 0;
    this.seat = resumeToken ? { token: resumeToken, received, left: false } : null;
  }

  private countReceived(): void {
    if (this.seat) this.seat.received += 1;
  }

  /** The names are saved to the record first; the next ones belong to other labels. */
  private restartSpeakers(): void {
    actions.restartSpeakers();
    this.setLines(clearLines(this.lines));
    this.recordNames = null;
  }

  /**
   * Tries to take the seat back, with growing pauses. While paused it does so without a word and
   * without the microphone, so a host's room outlives a short drop.
   */
  private async reconnect(): Promise<void> {
    const lostAt = Date.now();
    for (;;) {
      const attempt = this.beginAttempt();
      this.reconnectAttempt = attempt;
      try {
        const pause = RECONNECT_PAUSES_MS[this.reconnectTries];
        if (pause === undefined || Date.now() - lostAt + pause > RECONNECT_WINDOW_MS) {
          throw new ConversationError('connectionLost');
        }
        this.reconnectTries += 1;
        await wait(pause);
        attempt.check();
        await this.connect(attempt, RECONNECT_TIMEOUT_MS);
        this.finishAttempt(attempt);
        this.transition('started');
        this.closeGap();
        this.sendMissedAudio();
        this.flushPendingRoomControls();
        return;
      } catch (error) {
        if (attempt.cancelled) return;
        this.finishAttempt(attempt);
        const code = this.codeAfterRefusal(error);
        if (code === 'serverUnreachable' || (attempt.stopped && !isClosedRoom(code))) continue;
        this.reconnectTries = 0;
        this.stopWith(code);
        return;
      }
    }
  }

  /** Resume during a quiet reconnect: that one goes on and brings the conversation back. */
  private async captureWhileReconnecting(): Promise<void> {
    if (this.isReading) return;
    try {
      await this.openMicrophone();
    } catch (error) {
      this.stopWith(errorCode(error));
    }
  }

  private stopWith(code: ConversationErrorCode): void {
    if (this.transition('interrupt') || this.transition('resumeFailed')) this.stopCapture();
    this.fail(code);
  }

  /** A room that is gone is forgotten, so the next resume opens this phone's own. */
  private codeAfterRefusal(error: unknown): ConversationErrorCode {
    const code = errorCode(error);
    if (!isClosedRoom(code)) return code;
    this.forgetRoom();
    return code === 'roomNotFound' ? 'roomEnded' : code;
  }

  /** End without a connection: one try to tell the server, so the others needn't wait for us. */
  private leaveLostSeat(): void {
    if (!this.seat || this.seat.left || this.session?.isOpen) return;
    const options = this.sessionOptions();
    this.deps
      .openSession({
        ...options,
        room: options.room && { ...options.room, joining: true },
        timeoutMs: RECONNECT_TIMEOUT_MS,
        context: {},
        handlers: SILENT_HANDLERS,
      })
      .then((session) => session.close())
      .catch(() => log.debug('the server was not told about the end'));
  }

  private forgetRoom(): void {
    this.seat = null;
    this.pendingRoomControls.clear();
    actions.setRoom(null);
    actions.setRoster(null);
    actions.setGuest(false);
    actions.setReading(false);
  }

  private sendContext(): void {
    const state = useConversationStore.getState();
    if (!this.session?.isOpen || !selectCanSetContext(state)) return;
    const context = conversationContext(state);
    const changes = contextChanges(context, this.sentContext);
    if (!changes) return;
    this.session.setContext(changes);
    this.sentContext = context;
  }

  /** Names given before the record existed are saved once it does. */
  private saveSpeakerNames(): void {
    const { conversationId, speakerNames } = useConversationStore.getState();
    if (!conversationId) return;
    if (this.recordNames?.recordId !== conversationId) {
      this.recordNames = new RecordNames(conversationId, this.deps.saveSpeakerNames);
    }
    this.recordNames.update(speakerNames);
  }

  private cancelContextUpdate(): void {
    if (this.contextTimer) clearTimeout(this.contextTimer);
    this.contextTimer = null;
  }

  private markStarted(): void {
    if (this.startedAt !== null) return;
    this.startedAt = Date.now();
    this.firstTranslationTracked = false;
    this.lastFinal = null;
    this.segmentEntries.clear();
    this.pendingLines.clear();
    if (!this.isDemo) this.deps.track({ name: 'session_started' });
  }

  /** `keepFinals`: the server's last sentence after `stop` still reaches the transcript. */
  /** Others in the room go on while this phone is locked; the server keeps its seat for a while. */
  private stepAway({ keepFinals = false } = {}): void {
    const { session, seat } = this;
    if (!session?.isOpen || !seat || !selectInRoom(useConversationStore.getState())) {
      this.closeSession({ keepFinals });
      return;
    }
    actions.setApplyingLanguages(false);
    this.clearHints();
    this.generation += 1;
    this.session = null;
    this.draining = null;
    session.stepAway();
  }

  private closeSession({ keepFinals = false } = {}): void {
    actions.setApplyingLanguages(false);
    this.clearHints();
    const closing = this.session;
    const closingGeneration = this.generation;
    this.generation += 1;
    this.session = null;
    this.draining = null;
    if (!closing) return;
    if (closing.isOpen && this.seat) this.seat.left = true;
    if (keepFinals) this.draining = closingGeneration;
    void closing.close().finally(() => {
      if (this.draining === closingGeneration) this.draining = null;
    });
  }

  private stopCapture({ keepLines = false } = {}): void {
    this.cancelTalkTail();
    if (this.gap && this.heldAudio.hasSpeech) this.gap.spoke = true;
    this.heldAudio.clear();
    this.closeGap();
    this.clearHints();
    this.resetEchoGuard();
    this.speech.stop();
    this.microphone.stop();
    actions.setReady({ microphone: false });
    this.setLines(keepLines ? closeAllLines(this.lines) : clearLines(this.lines));
    actions.setTalking(false);
  }

  private releaseTransport(): void {
    this.heldAudio.clear();
    this.resetEchoGuard();
    this.speech.stop();
    this.microphone.stop();
    this.closeSession();
  }

  private fail(code: ConversationErrorCode): void {
    actions.fail(code);
    this.deps.track({ name: 'session_error', code });
  }

  private interrupt(code: ConversationErrorCode): void {
    log.warn('conversation interrupted', code);
    if (this.transition('interrupt')) this.stopCapture();
    this.fail(code);
  }

  /** In a shared room the other phones heard it, and sound sent late would lag behind theirs. */
  private sendsMissedAudio(state: ConversationState): boolean {
    return !selectInRoom(state) && !selectMicOff(state) && !this.deps.preferences().holdToTalk;
  }

  private holdsReconnectAudio(state: ConversationState): boolean {
    return state.phase === 'reconnecting' && this.sendsMissedAudio(state);
  }

  private holdReconnectAudio(pcm: ArrayBuffer): void {
    const lostSpeech = this.heldAudio.hold(this.playsOwnVoice ? silenceFrame(pcm.byteLength) : pcm);
    if (lostSpeech && this.gap) this.gap.spoke = true;
  }

  private get playsOwnVoice(): boolean {
    return this.speech.activeRoute === 'speaker' && !this.deps.output.cancelsOwnSpeech?.();
  }

  private noteSpeech(pcm: ArrayBuffer, isHeld: boolean): void {
    const state = useConversationStore.getState();
    const held = !this.deps.preferences().holdToTalk || state.talking;
    const listening = state.phase === 'recording' || state.phase === 'reconnecting';
    if (!listening || !held || this.playsOwnVoice || selectMicOff(state) || !hasSpeechEnergy(pcm))
      return;
    this.lastSpokeAt = Date.now();
    if (this.gap && !isHeld) this.gap.spoke = true;
  }

  private openGap(): void {
    const unanswered =
      this.lastHeardAt > 0 && this.lastSpokeAt - this.lastHeardAt > UNANSWERED_SPEECH_MS;
    const now = Date.now();
    this.gap ??= {
      lostAt: now,
      spoke: false,
      unansweredSince: unanswered ? Math.max(this.lastHeardAt, now - LONGEST_UNSEEN_LOSS_MS) : null,
    };
  }

  private closeGap(): void {
    const { gap } = this;
    this.gap = null;
    if (!gap) return;
    const isSentAgain =
      this.session?.resumed &&
      this.session.audioReceived !== null &&
      this.sendsMissedAudio(useConversationStore.getState());
    const unansweredSince = isSentAgain ? null : gap.unansweredSince;
    if (!gap.spoke && unansweredSince === null) return;
    const startedAt = unansweredSince ?? gap.lostAt;
    const now = Date.now();
    const heldMs = this.heldAudio.durationMs;
    const to = elapsedMsOf(useConversationStore.getState(), now) - heldMs;
    const from = Math.max(0, to - Math.max(0, now - heldMs - startedAt));
    const change = { kind: 'gap' as const, from: toSeconds(from), to: toSeconds(to) };
    this.gapTimers.push(setTimeout(() => actions.recordChange(change), GAP_MARK_DELAY_MS));
  }

  private forgetGap(): void {
    this.gap = null;
    this.lastSpokeAt = 0;
    this.lastHeardAt = 0;
    this.gapTimers.forEach(clearTimeout);
    this.gapTimers = [];
  }

  private handleAudio(pcm: ArrayBuffer): void {
    const store = useConversationStore.getState();
    const { phase, partial, speechPending, talking, readiness } = store;
    if (!readiness.microphone) actions.setReady({ microphone: true });
    const holds = this.holdsReconnectAudio(store);
    this.noteSpeech(pcm, holds);
    if (holds) this.holdReconnectAudio(pcm);
    if (phase === 'starting' && !store.guest && !this.deps.preferences().holdToTalk) {
      this.heldAudio.hold(pcm);
    }
    if (phase !== 'recording' || selectMicOff(store)) return;
    // A presenter talks freely: nobody can hold a button on a phone mirrored to a big screen.
    const { presenting } = usePresentingStore.getState();
    if (this.deps.preferences().holdToTalk && !presenting && !talking && !this.talkTail) return;
    const playingOnSpeaker = this.playsOwnVoice;
    if (this.speech.activeRoute) this.silentMicrophone.reset();
    else this.silentMicrophone.hear(pcm);
    const { action } = this.echoGuard.process(pcm, playingOnSpeaker);
    this.sendUndecided(action === 'barge_in');
    if (action === 'wait') {
      this.undecided = pcm;
      return;
    }
    if (action === 'suppress') {
      this.sendAudio(silenceFrame(pcm.byteLength));
      return;
    }
    if (action === 'barge_in' && playingOnSpeaker) this.speech.stop();
    const expectsWords = !partial || partial.closing;
    if (expectsWords && !speechPending && hasSpeechEnergy(pcm)) actions.markSpeechPending();
    this.sendAudio(pcm);
  }

  private clearHints(): void {
    this.silentMicrophone.reset();
    this.audioHint.clear();
  }

  private resetEchoGuard(): void {
    this.undecided = null;
    this.echoGuard.reset();
  }

  private sendUndecided(spoken: boolean): void {
    const pcm = this.undecided;
    this.undecided = null;
    if (pcm) this.sendAudio(spoken ? pcm : silenceFrame(pcm.byteLength));
  }

  private languagesWanted(): SessionLanguages {
    return sessionLanguages(this.deps.preferences());
  }

  /** Translations still on their way are kept, except into a language no longer read. */
  private handleConfigured(message: ConfiguredMessage): void {
    if (!useConversationStore.getState().applyingLanguages) return;
    if (!sameLanguages(message, this.languagesWanted())) return;
    const { myLanguage, peerLanguage } = this.deps.preferences();
    this.shownLanguages = new Set([myLanguage, peerLanguage]);
    this.appliedLanguages = message;
    this.linesBeforeChange = new Set(this.lines.lines.map(({ id }) => id));
    actions.setApplyingLanguages(false);
    for (const [key, { entryId, language }] of this.pendingLines) {
      if (this.isShown(language)) continue;
      this.pendingLines.delete(key);
      actions.stopAwaitingTranslation(entryId, language);
    }
  }

  private isShown(targetLanguage?: string): boolean {
    return !targetLanguage || this.isDemo || this.shownLanguages.has(targetLanguage);
  }

  private handlePartial(message: PartialMessage): void {
    this.lastHeardAt = Date.now();
    const targetLang = targetOf(message);
    if (!this.isShown(targetLang)) return;
    this.setLines(
      hearPartial(this.lines, {
        ...message,
        language: normalizeLanguageCode(message.language || 'auto'),
        targetLang,
      }),
    );
  }

  private handlePiece(message: FinalMessage): void {
    const { segmentId, speaker } = message;
    const targetLang = targetOf(message);
    const language = normalizeLanguageCode(message.language || 'auto');
    const translation = message.translation.trim();
    const late = this.pendingLines.get(pendingKeyOf(message));
    let line = late && lineKeyOf(late.entryId);
    if (late) {
      actions.continueTranslation(late.entryId, targetLang, translation);
    } else if (segmentId && this.segmentEntries.has(segmentId)) {
      return;
    } else {
      const { state, added, lineId } = hearPiece(this.lines, {
        ...message,
        language,
        targetLang,
      });
      if (!added) return;
      this.setLines(state);
      line = lineId;
    }
    if (!message.unclear) {
      this.announceTranslation({ language, targetLang, translation, speaker, line });
    }
  }

  private setLines(next: LiveLines): void {
    this.lines = next;
    const closing = new Set(next.lines.filter((line) => line.closing).map(({ id }) => id));
    for (const [id, timer] of this.closingTimers) {
      if (closing.has(id)) continue;
      clearTimeout(timer);
      this.closingTimers.delete(id);
    }
    for (const id of closing) {
      if (this.closingTimers.has(id)) continue;
      const giveUp = () => this.setLines(giveUpLine(this.lines, id));
      this.closingTimers.set(id, setTimeout(giveUp, CLOSING_LINE_LIMIT_MS));
    }
    actions.setLive(next.lines.map(livePartialOf));
  }

  /** A final without a translation is shown as said and isn't spoken. */
  private handleFinal(message: FinalMessage): void {
    this.lastHeardAt = Date.now();
    const text = message.original.trim();
    const language = normalizeLanguageCode(message.language || 'auto');
    const translation = message.translation.trim();
    const unclear = Boolean(message.unclear);
    const targetLang = targetOf(message);
    if (!this.isShown(targetLang)) return;

    if (!text) {
      if (isEarlyPiece(message)) this.handlePiece(message);
      return;
    }

    const announce = (entryId: string) =>
      this.announceTranslation({
        language,
        targetLang,
        translation,
        speaker: message.speaker,
        line: lineKeyOf(entryId),
      });
    const pendingKey = pendingKeyOf(message);
    const pending = this.pendingLines.get(pendingKey);
    if (pending) {
      if (message.pending) return;
      this.pendingLines.delete(pendingKey);
      if (!translation) {
        actions.stopAwaitingTranslation(pending.entryId, targetLang);
        return;
      }
      actions.fillTranslation(pending.entryId, targetLang, translation, unclear);
      this.noticeLanguage(pending.entryId);
      if (unclear || Date.now() - pending.shownAt > LATE_SPEECH_LIMIT_MS) return;
      announce(pending.entryId);
      return;
    }

    const segment = `${message.start ?? ''}|${message.end ?? ''}|${language}|${text}`;
    const known =
      (message.segmentId && this.segmentEntries.get(message.segmentId)) ||
      (this.lastFinal?.segment === segment && this.lastFinal.entryId);
    if (known) {
      if (message.pending) this.awaitTranslation(pendingKey, known, targetLang);
      if (!translation) return;
      actions.fillTranslation(known, targetLang, translation, unclear);
      if (!unclear) announce(known);
      return;
    }
    const closed = closeLine(this.lines, { ...message, targetLang, original: text });
    const corrected = correctedWords(closed.shown, closed.translation);
    this.lastFinal = {
      segment,
      entryId: actions.commit(
        language,
        text,
        closed.translation,
        unclear,
        message.speaker?.trim() || undefined,
        {
          ...(targetLang && { translationLanguage: targetLang }),
          ...(closed.others.length > 0 && { otherTranslations: closed.others }),
          ...(closed.lineId && { lineId: closed.lineId }),
          ...(corrected.length > 0 && { corrected }),
          ...(this.isMine(message) && { mine: true }),
          ...(this.isUnexpected(message.language, language) && { unexpected: true }),
        },
      ),
    };
    this.setLines(closed.state);
    if (message.segmentId) this.segmentEntries.set(message.segmentId, this.lastFinal.entryId);
    if (message.pending) this.awaitTranslation(pendingKey, this.lastFinal.entryId, targetLang);
    if (!closed.lineId || !this.linesBeforeChange.has(closed.lineId)) {
      this.awaitOtherTargets(message, language, this.lastFinal.entryId);
    }
    this.noticeLanguage(this.lastFinal.entryId);
    if (this.segmentEntries.size > 200) {
      const oldest = this.segmentEntries.keys().next().value;
      if (oldest !== undefined) this.segmentEntries.delete(oldest);
    }
    if (!translation || unclear) return;
    announce(this.lastFinal.entryId);
  }

  /** Whether a line may be misheard is only known once its translation is there. */
  private noticeLanguage(entryId: string): void {
    const state = useConversationStore.getState();
    const entry = state.entries.find(({ id }) => id === entryId);
    if (!entry?.translation || entry.pending || this.isDemo || !selectChoosesLanguages(state))
      return;
    const { language, text, unclear = false } = entry;
    const line = { language, text, unclear, at: Date.now() };
    this.suggester.hear(line, this.deps.preferences().languages);
  }

  private awaitTranslation(key: string, entryId: string, language?: string): void {
    actions.awaitTranslation(entryId, language);
    this.pendingLines.set(key, { entryId, language, shownAt: Date.now() });
  }

  /** A third language comes as one final per target, and the first of them closes the line. */
  private awaitOtherTargets(message: FinalMessage, language: string, entryId: string): void {
    const targetLang = targetOf(message);
    if (!message.segmentId || !targetLang) return;
    const targets = this.appliedLanguages?.langMap?.[language] ?? [];
    if (!targets.includes(targetLang)) return;
    for (const target of targets) {
      if (target === targetLang) continue;
      this.awaitTranslation(pendingKeyOf({ ...message, targetLang: target }), entryId, target);
    }
  }

  private isUnexpected(reported: string, language: string): boolean {
    if (this.isDemo || !reported || reported === 'auto') return false;
    return !this.deps.preferences().languages.some((code) => code === language);
  }

  private isMine({ sources }: FinalMessage): boolean {
    const { roster, participantId } = useConversationStore.getState();
    const shared = (roster?.participants.length ?? 0) > 1;
    return shared && participantId !== null && sources?.[0]?.participantId === participantId;
  }

  private announceTranslation(heard: HeardTranslation): void {
    const { language, targetLang } = heard;
    if (!this.firstTranslationTracked && this.startedAt !== null && !this.isDemo) {
      this.firstTranslationTracked = true;
      this.deps.track({ name: 'first_translation_shown', ms: Date.now() - this.startedAt });
    }
    const { vibrate, myLanguage } = this.deps.preferences();
    if (vibrate && language !== myLanguage && (targetLang ?? myLanguage) === myLanguage) {
      this.deps.feedback.translationArrived();
    }
    this.speak(heard);
  }

  /** A brig fold edits exactly one committed line; empty replacement removes it. */
  private handleFold(message: FoldMessage): void {
    const entryId = this.segmentEntries.get(message.segmentId);
    if (!entryId) return;
    const replacement = message.replacement.trim();
    if (replacement) {
      actions.rewriteEntry(entryId, replacement, replacement);
    } else {
      actions.removeEntry(entryId);
      this.segmentEntries.delete(message.segmentId);
      if (this.lastFinal?.entryId === entryId) this.lastFinal = null;
    }
  }

  private handleCapacity({ active, max }: CapacityMessage): void {
    this.deps.onCapacity({ active, max });
  }

  /** The session stays open while paused, but there is nothing to hear then. */
  private handleAudioHint({ hint }: AudioHintMessage): void {
    if (this.phase === 'recording') this.audioHint.receive(hint);
  }

  /** Someone joining means it's shared, even if this phone never opened Invite. */
  private handleRoom({ hostId, participants }: RoomMessage): void {
    actions.setRoster({ hostId, participants });
    if (participants.length > 1) this.invite();
    if (selectMicOff(useConversationStore.getState())) {
      actions.stopWaitingForSpeech();
      actions.setTalking(false);
    }
  }

  /**
   * During a start or resume the attempt fails. Afterwards the app reconnects if the server keeps
   * seats, and otherwise the conversation pauses with an error.
   */
  private handleConnectionLost(reason?: string): void {
    this.closeSession();
    const closedRoom = reason ? CLOSED_ROOM_ERRORS[reason] : undefined;
    if (closedRoom) this.forgetRoom();
    const code = closedRoom ?? 'connectionLost';
    if (isConnecting(this.phase)) {
      this.attempt?.fail(new ConversationError(code));
      return;
    }
    this.pausedByBackground = false;
    if (this.seat) {
      const stableMs = reason === SEAT_TAKEN ? STABLE_SEAT_MS : STABLE_CONNECTION_MS;
      if (Date.now() - this.connectedAt >= stableMs) this.reconnectTries = 0;
      if (this.transition('reconnect')) this.openGap();
      actions.stopWaitingForSpeech();
      this.clearHints();
      this.resetEchoGuard();
      actions.setTalking(false);
      void this.reconnect();
    } else {
      this.interrupt(code);
    }
    this.speech.server?.onDisconnected();
  }

  /** A scripted session reached its end: pause; resuming plays it again. */
  private handleComplete(): void {
    this.closeSession();
    if (this.transition('interrupt')) this.stopCapture();
  }

  private speak({ language, targetLang, translation, speaker, line }: HeardTranslation): void {
    const { muted, outputMode, ...pair } = this.deps.preferences();
    // Every phone in a room is listening, so one speaking aloud would be transcribed again.
    if (muted || this.phase !== 'recording' || selectInRoom(useConversationStore.getState())) {
      return;
    }
    const plan = planPlayback(language, pair, outputMode);
    if (!plan || (targetLang ?? plan.language) !== plan.language) return;
    if (!hasVoice(plan.language)) return;
    const voice = speaker?.trim();
    const utterance = { text: translation, ...plan, ...(voice && { speaker: voice }) };
    if (line) this.utteranceLines.set(utterance, line);
    this.speech.enqueue(utterance);
  }
}

type HeardTranslation = {
  language: string;
  targetLang?: string;
  translation: string;
  speaker?: string;
  line?: string;
};

const lineKeyOf = (entryId: string): string =>
  useConversationStore.getState().entries.find(({ id }) => id === entryId)?.lineId ?? entryId;

type Gap = { lostAt: number; spoke: boolean; unansweredSince: number | null };

const toSeconds = (ms: number): number => Math.floor(ms / 1_000);

const targetOf = ({ targetLang }: PartialMessage | FinalMessage): string | undefined =>
  targetLang ? normalizeLanguageCode(targetLang) : undefined;

const pendingKeyOf = (message: FinalMessage): string =>
  `${message.segmentId}|${targetOf(message) ?? ''}`;

const livePartialOf = (line: LiveLine): LivePartial => {
  const [first, ...others] = line.translations;
  return {
    lineId: line.id,
    text: line.text,
    settledLength: line.settledLength,
    language: line.language,
    ...(first?.draft && { translation: first.draft }),
    ...(first?.text && { committedTranslation: first.text }),
    ...(first?.language && { translationLanguage: first.language }),
    ...(others.length > 0 && {
      otherTranslations: others.map(({ language = '', text, draft }) => ({
        language,
        text,
        draft,
      })),
    }),
    ...(line.closing && { closing: true }),
  };
};

const ROOM_NOT_FOUND = 'conversation_not_found';
const SERVER_FULL = 'server_full';
const SEAT_TAKEN = 'session_replaced';

/** The server's reasons for ending a room for this phone. */
const CLOSED_ROOM_ERRORS: Record<string, ConversationErrorCode> = {
  removed_from_room: 'removedFromRoom',
  room_ended: 'roomEnded',
};

const isClosedRoom = (code: ConversationErrorCode): boolean =>
  code === 'roomNotFound' || Object.values(CLOSED_ROOM_ERRORS).includes(code);

const SILENT_HANDLERS: LiveOpenOptions['handlers'] = {
  onPartial: () => {},
  onFinal: () => {},
  onCapacity: () => {},
  onRoom: () => {},
  onLost: () => {},
};

const errorCode = (error: unknown): ConversationErrorCode => {
  if (error instanceof ConversationError) return error.code;
  if (error instanceof MicrophonePermissionError) return 'microphoneDenied';
  if (error instanceof SessionRefusedError && error.code) {
    if (error.code === ROOM_NOT_FOUND) return 'roomNotFound';
    if (error.code === SERVER_FULL) return 'serverFull';
    const closedRoom = CLOSED_ROOM_ERRORS[error.code];
    if (closedRoom) return closedRoom;
  }
  if (error instanceof SessionOpenError) return 'serverUnreachable';
  if (error instanceof ApiError) return 'serverUnreachable';
  log.error('unexpected conversation error', error);
  return 'microphoneUnavailable';
};
