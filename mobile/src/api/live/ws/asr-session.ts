import type {
  AudioHintMessage,
  CapacityMessage,
  ConfiguredMessage,
  ConversationContext,
  FinalMessage,
  FoldMessage,
  PartialMessage,
  RoomMessage,
  ShortenedMessage,
  HurriedReport,
  ShortenRequest,
  SpeakRequest,
  SpeechFailedMessage,
  SpeechMessage,
  StartMessage,
} from './protocol';
import { WebSocketConnection, type ConnectionHandlers } from './websocket-connection';

const OPEN_TIMEOUT_MS = 15_000;
/** Pings often enough to notice within about 8 s that the network went silent. */
const HEARTBEAT = { intervalMs: 2_000, silenceMs: 6_000 };
/** How long close() waits for the server's closing `final` after `stop`. */
const CLOSE_GRACE_MS = 2_000;
/** The server closes with 4000 + an HTTP status and puts its error code in the reason. */
const SERVER_REFUSAL_CLOSE_CODE = 4_000;

export type AsrSessionHandlers = {
  onPartial: (message: PartialMessage) => void;
  onFinal: (message: FinalMessage) => void;
  /** A brig server retracts a committed final: shrink it to `replacement`, or drop it when empty. */
  onFold?: (message: FoldMessage) => void;
  onCapacity: (message: CapacityMessage) => void;
  onRoom: (message: RoomMessage) => void;
  onSpeech?: (message: SpeechMessage) => void;
  onSpeechFailed?: (message: SpeechFailedMessage) => void;
  onShortened?: (message: ShortenedMessage) => void;
  /** How to be heard better changed; an empty hint means the sound is fine. */
  onAudioHint?: (message: AudioHintMessage) => void;
  /** The server or network closed the session, with the server's reason if it gave one. */
  onLost: (reason?: string) => void;
  /** The stream reached its end with nothing lost. Only scripted sessions end on their own. */
  onComplete?: () => void;
  /** The server took a change of languages or another setting. */
  onConfigured?: (message: ConfiguredMessage) => void;
};

export type SessionLanguages = Pick<StartMessage, 'lang' | 'targetLang' | 'langMap'>;

export type StartOptions = Omit<StartMessage, 'type' | 'translate' | 'lateTranslations'>;

type SessionReady = {
  conversationId: string | null;
  participantId: string | null;
  speech: boolean;
  shortens: boolean;
  hurries: boolean;
  endsLines: boolean;
  resumeToken: string | null;
  resumed: boolean;
  audioReceived: number | null;
};

export class SessionOpenError extends Error {}

/** The server answered the handshake with an `error` message, or closed with its reason. */
export class SessionRefusedError extends SessionOpenError {
  constructor(
    message: string,
    readonly code?: string,
  ) {
    super(message || 'The server refused the session');
  }
}

/** One streaming conversation: hello → start → ready, then PCM up and results down. */
export class AsrSession {
  private connection: WebSocketConnection | null = null;

  constructor(
    private readonly url: string,
    private readonly handlers: AsrSessionHandlers,
  ) {}

  get isOpen(): boolean {
    return this.connection?.isOpen ?? false;
  }

  /** Resolves with the conversation's id and who this phone is in it. */
  open(start: StartOptions, timeoutMs = OPEN_TIMEOUT_MS): Promise<SessionReady> {
    this.abandon('Reopened');

    return new Promise((resolve, reject) => {
      let settled = false;
      const settle = (result: SessionReady | Error) => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        if (result instanceof Error) reject(result);
        else resolve(result);
      };

      const events: ConnectionHandlers = {
        onMessage: (message) => {
          switch (message.type) {
            case 'hello':
              connection.send({
                type: 'start',
                ...start,
                translate: !!start.targetLang,
                lateTranslations: true,
              });
              return;
            case 'ready':
              settle({
                conversationId: message.conversationId,
                participantId: message.participantId,
                speech: message.speech,
                shortens: message.shortens,
                hurries: message.hurries,
                endsLines: message.endsLines,
                resumeToken: message.resumeToken,
                resumed: message.resumed,
                audioReceived: message.audioReceived,
              });
              return;
            case 'partial':
              this.handlers.onPartial(message);
              return;
            case 'final':
              this.handlers.onFinal(message);
              return;
            case 'fold':
              this.handlers.onFold?.(message);
              return;
            case 'capacity':
              this.handlers.onCapacity(message);
              return;
            case 'room':
              this.handlers.onRoom(message);
              return;
            case 'config_ok':
              this.handlers.onConfigured?.(message);
              return;
            case 'speech':
              this.handlers.onSpeech?.(message);
              return;
            case 'speech_failed':
              this.handlers.onSpeechFailed?.(message);
              return;
            case 'shortened':
              this.handlers.onShortened?.(message);
              return;
            case 'audio_hint':
              this.handlers.onAudioHint?.(message);
              return;
            case 'error':
              if (settled) return;
              if (this.connection === connection) this.abandon('Server refused the session');
              settle(new SessionRefusedError(message.message, message.code));
              return;
          }
        },
        onClose: ({ code, reason }) => {
          if (this.connection !== connection) {
            settle(new SessionOpenError('Session closed before it was ready'));
            return;
          }
          this.connection = null;
          if (settled) this.handlers.onLost(reason);
          else if (code >= SERVER_REFUSAL_CLOSE_CODE)
            settle(new SessionRefusedError(reason, reason));
          else settle(new SessionOpenError('Connection closed before the session was ready'));
        },
      };
      const connection = new WebSocketConnection(this.url, events, HEARTBEAT);
      this.connection = connection;

      const timeout = setTimeout(() => {
        if (this.connection === connection) this.abandon('Open timed out');
        settle(new SessionOpenError('Timed out waiting for the server'));
      }, timeoutMs);
    });
  }

  /** Changes the translation direction of the running stream without reopening it. */
  configure({ lang, targetLang, langMap = {} }: SessionLanguages): void {
    this.connection?.send({ type: 'config', lang, targetLang, langMap });
  }

  /** Starts or stops the server's debug recording of the running stream. */
  setRecording(recording: boolean): void {
    this.connection?.send({ type: 'config', recording });
  }

  /** Names only the changed fields, so languages and recording stay as they are. */
  setContext(changes: Partial<ConversationContext>): void {
    this.connection?.send({ type: 'config', ...changes });
  }

  setMic(participantId: string, canSpeak: boolean): void {
    this.connection?.send({ type: 'set_mic', participantId, canSpeak });
  }

  setAllMics(canSpeak: boolean): void {
    this.connection?.send({ type: 'set_all_mics', canSpeak });
  }

  removeParticipant(participantId: string): void {
    this.connection?.send({ type: 'remove_participant', participantId });
  }

  finishSpeaking(): void {
    this.connection?.send({ type: 'finish' });
  }

  endLine(): void {
    this.connection?.send({ type: 'end_line' });
  }

  sendAudio(pcm: ArrayBuffer): void {
    this.connection?.sendBinary(pcm);
  }

  speak(request: SpeakRequest): void {
    this.connection?.send({ type: 'speak', ...request });
  }

  shorten(request: ShortenRequest): void {
    this.connection?.send({ type: 'shorten', ...request });
  }

  hurried(report: HurriedReport): void {
    this.connection?.send({ type: 'hurried', ...report });
  }

  stopSpeaking(): void {
    this.connection?.send({ type: 'stop_speaking' });
  }

  logSpeech(entry: { text: string; lang: string; start: string; end: string }): void {
    this.connection?.send({ type: 'tts_log', ...entry });
  }

  /** Results keep arriving until the server closes after its last `final`; onLost isn't called. */
  close(): Promise<void> {
    const connection = this.connection;
    if (!connection) return Promise.resolve();
    this.connection = null;
    return connection.finish({ type: 'stop' }, 'User ended session', CLOSE_GRACE_MS);
  }

  stepAway(): void {
    this.abandon('In the background');
  }

  /** Closes at once, without `stop` and without waiting for results. */
  private abandon(reason: string): void {
    this.connection?.close(reason);
    this.connection = null;
  }
}
