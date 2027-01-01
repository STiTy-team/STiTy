import { apiErrorKind } from '@/api/errors';
import type { HttpClient } from '@/api/http';
import type { AuthApi, LiveApi, LiveSession } from '@/api/types';
import { appInfo } from '@/config/app-info';

import { AsrSession, type StartOptions } from './ws/asr-session';
import { CONVERSATION_PATH } from './ws/protocol';
import { ServerMonitor } from './ws/server-monitor';

/** The streaming WebSocket. A signed-in session sends its token so the server records it. */
export const createLiveSession = (
  serverUrl: string,
  auth: AuthApi,
  conversationServer: HttpClient,
): LiveApi => {
  const url = `${serverUrl}${CONVERSATION_PATH}`;
  let monitor: ServerMonitor | null = null;

  return {
    monitor: () => (monitor ??= new ServerMonitor(url)),
    async isRoomOpen(code) {
      try {
        await conversationServer.request({ path: `/rooms/${encodeURIComponent(code)}` });
        return true;
      } catch (error) {
        if (apiErrorKind(error) === 'notFound') return false;
        throw error;
      }
    },
    async open({ languages, save, conversationId, room, resume, timeoutMs, handlers, ...options }) {
      const token = save ? await auth.accessToken() : null;
      const session = new AsrSession(url, handlers);
      const start: StartOptions = {
        ...languages,
        ...options.context,
        clientVersion: appInfo.version,
        recording: options.recording,
        device: options.device,
        resumable: true,
        ...(resume && { resumeToken: resume.token, received: resume.received }),
        ...(token
          ? { token, save: true, conversationId: conversationId ?? undefined }
          : { save: false, ...(room?.code && { conversationId: room.code, join: room.joining }) }),
      };
      const ready = await session.open(start, timeoutMs);
      const live: LiveSession = {
        conversationId: token ? ready.conversationId : null,
        roomCode: token ? null : ready.conversationId,
        participantId: ready.participantId,
        speech: ready.speech,
        shortens: ready.shortens,
        hurries: ready.hurries,
        endsLines: ready.endsLines,
        resumeToken: ready.resumeToken,
        resumed: ready.resumed,
        audioReceived: ready.audioReceived,
        get isOpen() {
          return session.isOpen;
        },
        sendAudio: (pcm) => session.sendAudio(pcm),
        finishSpeaking: () => session.finishSpeaking(),
        endLine: () => session.endLine(),
        configure: (next) => session.configure(next),
        setRecording: (next) => session.setRecording(next),
        setContext: (changes) => session.setContext(changes),
        setMic: (participantId, canSpeak) => session.setMic(participantId, canSpeak),
        setAllMics: (canSpeak) => session.setAllMics(canSpeak),
        removeParticipant: (participantId) => session.removeParticipant(participantId),
        speak: (request) => session.speak(request),
        shorten: (request) => session.shorten(request),
        hurried: (report) => session.hurried(report),
        stopSpeaking: () => session.stopSpeaking(),
        logSpeech: (entry) => session.logSpeech(entry),
        close: () => session.close(),
        stepAway: () => session.stepAway(),
      };
      return live;
    },
  };
};
