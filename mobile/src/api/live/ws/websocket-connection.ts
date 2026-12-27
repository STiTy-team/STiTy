import {
  encodeClientMessage,
  parseServerMessage,
  type ClientMessage,
  type ServerMessage,
} from './protocol';

export type Heartbeat = {
  intervalMs: number;
  /** A ping unanswered for this long means the connection is lost. */
  silenceMs?: number;
};

const KEEP_ALIVE: Heartbeat = { intervalMs: 20_000 };

/** The first of the close codes that applications may define. */
const SILENT_CLOSE_CODE = 4_000;

export type ConnectionHandlers = {
  onMessage: (message: ServerMessage) => void;
  onClose: (event: { code: number; reason: string }) => void;
};

/**
 * A WebSocket with typed messages and an application-level ping, which keeps proxies such as
 * ngrok and the RunPod gateway from dropping an idle connection. With `silenceMs`, a server that
 * has answered a ping before and then falls silent counts as closed; an older server never answers.
 */
export class WebSocketConnection {
  private readonly socket: WebSocket;
  private heartbeat: ReturnType<typeof setInterval> | null = null;
  private closed = false;
  private onSocketClosed: (() => void) | null = null;
  private answersPings = false;
  private lastBeatAt = 0;
  /** When the first ping went out that nothing has followed yet. */
  private unansweredSince: number | null = null;

  constructor(
    url: string,
    private readonly handlers: ConnectionHandlers,
    private readonly rhythm: Heartbeat = KEEP_ALIVE,
  ) {
    this.socket = new WebSocket(url);
    this.socket.binaryType = 'arraybuffer';

    this.socket.onopen = () => {
      this.lastBeatAt = Date.now();
      this.heartbeat = setInterval(() => this.beat(), rhythm.intervalMs);
    };
    this.socket.onmessage = (event) => {
      if (this.closed) return;
      this.unansweredSince = null;
      const message = parseServerMessage(event.data);
      if (message?.type === 'pong') this.answersPings = true;
      else if (message) handlers.onMessage(message);
    };
    this.socket.onerror = () => {
      this.socket.close();
    };
    this.socket.onclose = (event) => {
      this.stopHeartbeat();
      this.onSocketClosed?.();
      this.reportClosed(event.code, event.reason);
    };
  }

  get isOpen(): boolean {
    return this.socket.readyState === WebSocket.OPEN;
  }

  send(message: ClientMessage): void {
    if (this.isOpen) this.socket.send(encodeClientMessage(message));
  }

  sendBinary(data: ArrayBuffer): void {
    if (this.isOpen) this.socket.send(data);
  }

  /**
   * Sends a last message and keeps delivering messages until the server closes the socket, or
   * closes it after `graceMs`. onClose still fires when the server closes it first.
   */
  finish(last: ClientMessage, reason: string, graceMs: number): Promise<void> {
    if (!this.isOpen) {
      this.close(reason);
      return Promise.resolve();
    }
    this.send(last);
    this.stopHeartbeat();
    return new Promise((resolve) => {
      const grace = setTimeout(() => {
        this.close(reason);
        resolve();
      }, graceMs);
      this.onSocketClosed = () => {
        clearTimeout(grace);
        resolve();
      };
    });
  }

  /** Closes without notifying onClose — the caller already knows. */
  close(reason: string): void {
    this.closed = true;
    this.stopHeartbeat();
    if (this.socket.readyState === WebSocket.CONNECTING || this.isOpen) {
      this.socket.close(1000, reason);
    }
  }

  /** A timer that ran late, as in a sleeping tab, starts the wait over instead of ending it. */
  private beat(): void {
    const now = Date.now();
    const late = now - this.lastBeatAt > this.rhythm.intervalMs * 2;
    this.lastBeatAt = now;
    if (late || this.unansweredSince === null) this.unansweredSince = now;
    const { silenceMs } = this.rhythm;
    if (this.answersPings && silenceMs && now - this.unansweredSince >= silenceMs) {
      this.stopHeartbeat();
      this.socket.close(SILENT_CLOSE_CODE, 'No answer');
      this.reportClosed(SILENT_CLOSE_CODE, '');
      return;
    }
    this.send({ type: 'ping' });
  }

  private reportClosed(code: number, reason: string): void {
    if (this.closed) return;
    this.closed = true;
    this.handlers.onClose({ code, reason });
  }

  private stopHeartbeat(): void {
    if (this.heartbeat) clearInterval(this.heartbeat);
    this.heartbeat = null;
  }
}
