import type { RecordSummary, Retention, TranscriptDocument } from '@/domain/records';
import type { Room } from '@/domain/rooms';
import type { SpeakerNames } from '@/domain/speakers';

import type { AsrSessionHandlers, SessionLanguages, StartOptions } from '@/api/live/ws/asr-session';
import type {
  ConversationContext,
  DeviceInfo,
  HurriedReport,
  ShortenRequest,
  SpeakRequest,
} from '@/api/live/ws/protocol';
import type { ServerMonitor } from '@/api/live/ws/server-monitor';

export type FeatureFlags = {
  accounts: boolean;
  records: boolean;
  summary: boolean;
  speakers: boolean;
};

export type Capabilities = {
  languages: string[];
  features: FeatureFlags;
};

export type CapabilitiesApi = { get(): Promise<Capabilities> };

export type User = { id: string; displayName: string; email?: string };

export type SignInMethod = 'apple' | 'google' | 'email';

export type AuthApi = {
  /** Methods this adapter can sign in with; the native Apple and Google SDKs come with live. */
  methods: SignInMethod[];
  /** The signed-in user from the last run, or null for a guest. */
  restore(): Promise<User | null>;
  signInWithApple(): Promise<User>;
  signInWithGoogle(): Promise<User>;
  requestEmailCode(email: string): Promise<void>;
  verifyEmailCode(email: string, code: string): Promise<User>;
  signOut(): Promise<void>;
  /** Sent in the WebSocket `start` so the server knows whose record it is writing. */
  accessToken(): Promise<string | null>;
};

export type Profile = User & {
  myLanguage: string;
  retention: Retention;
};

export type ProfileUpdate = Partial<Pick<Profile, 'displayName' | 'myLanguage' | 'retention'>>;

export type ProfileApi = {
  get(): Promise<Profile>;
  update(patch: ProfileUpdate): Promise<Profile>;
  /** Deletes the account and every saved record. */
  deleteAccount(): Promise<void>;
};

export type Page<T> = { items: T[]; nextCursor: string | null };

export type RecordsQuery = { cursor?: string; search?: string };

/** Records are written by the server while it streams results; the app reads, names and manages them. */
export type ConversationsApi = {
  list(query: RecordsQuery): Promise<Page<RecordSummary>>;
  get(id: string): Promise<TranscriptDocument>;
  rename(id: string, title: string): Promise<void>;
  /** Replaces every name in the record; names of labels the record doesn't have are ignored. */
  nameSpeakers(id: string, names: SpeakerNames): Promise<void>;
  remove(id: string): Promise<void>;
};

export type LiveMonitor = Pick<
  ServerMonitor,
  'current' | 'subscribe' | 'start' | 'stop' | 'retryNow' | 'waitUntilReady'
>;

export type LiveOpenOptions = {
  languages: SessionLanguages;
  /** Ask the server to record this session; ignored for guests. */
  save: boolean;
  /** Set when resuming, so the server appends to the same record. */
  conversationId: string | null;
  /** The code to open or join under, unless this session is saved; null for a demo. */
  room: Room | null;
  /** The seat to take back after a lost connection. */
  resume?: { token: string; received: number };
  /** How long to wait for `ready`. */
  timeoutMs?: number;
  /** Ask the server to save this phone's audio and messages for debugging; it may refuse. */
  recording: boolean;
  /** The topic and terms to start with; a field left out keeps what the server has. */
  context: Partial<ConversationContext>;
  device: DeviceInfo;
  handlers: AsrSessionHandlers;
};

export type LiveSession = {
  /** Set by the server's `ready` when the session is recorded; null for guests or "don't save". */
  conversationId: string | null;
  /** The code others can join with, from the same `ready`; null when the session is recorded. */
  roomCode: string | null;
  /** Who this phone is in the room's roster. */
  participantId: string | null;
  /** The server offered to synthesize translations; answers arrive in `onSpeech`. */
  speech: boolean;
  /** The server offered shorter wordings for lines that wait; answers arrive in `onShortened`. */
  shortens: boolean;
  /** The server wants to know when its speech is played faster. */
  hurries: boolean;
  /** The server can finish a line when the talk button is released. */
  endsLines: boolean;
  /** Takes this seat back after a lost connection; null when the server can't keep one. */
  resumeToken: string | null;
  /** The seat was taken back: same room, same speaker numbers. */
  resumed: boolean;
  /** Bytes of sound that arrived on this seat so far; the phone can send the rest again. */
  audioReceived: number | null;
  readonly isOpen: boolean;
  sendAudio(pcm: ArrayBuffer): void;
  /** This phone sends no more sound for now, so the room need not wait for it. */
  finishSpeaking(): void;
  /** The talk button was released: the line is over. */
  endLine(): void;
  configure(languages: SessionLanguages): void;
  setRecording(recording: boolean): void;
  /** Changes the topic or terms of the running stream; a field left out stays as it is. */
  setContext(changes: Partial<ConversationContext>): void;
  /** Host only; the server ignores these from anyone else. */
  setMic(participantId: string, canSpeak: boolean): void;
  setAllMics(canSpeak: boolean): void;
  removeParticipant(participantId: string): void;
  speak(request: SpeakRequest): void;
  shorten(request: ShortenRequest): void;
  hurried(report: HurriedReport): void;
  /** Drops everything this phone asked the server to speak. */
  stopSpeaking(): void;
  logSpeech(entry: { text: string; lang: string; start: string; end: string }): void;
  /**
   * Sends `stop` and waits for the server to flush its last `final` and close, or for a short
   * grace period. Handlers stay live until then; `onLost` is not called.
   */
  close(): Promise<void>;
  /** Closes without `stop`, so the server keeps this seat for a while. */
  stepAway(): void;
};

export type LiveApi = {
  monitor(): LiveMonitor;
  open(options: LiveOpenOptions): Promise<LiveSession>;
  /** Asks the conversation server before any screen opens; throws when it can't be reached. */
  isRoomOpen(code: string): Promise<boolean>;
};

export type Api = {
  capabilities: CapabilitiesApi;
  auth: AuthApi;
  profile: ProfileApi;
  conversations: ConversationsApi;
  live: LiveApi;
};

export type { StartOptions };
