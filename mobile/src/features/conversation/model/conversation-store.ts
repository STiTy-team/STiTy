import { create } from 'zustand';

import type { LanguageCode } from '@/domain/languages';
import type { Room, Roster } from '@/domain/rooms';
import { numberSpeaker, type SpeakerNames, type SpeakerNumbers } from '@/domain/speakers';

import type { AudioHint } from './audio-hint';
import type { ConversationErrorCode } from './conversation-error';
import type { ConversationPhase } from './conversation-machine';
import { NOT_READY, type Readiness } from './live-space';
import { pinGlossaryTerm, renameSpeaker, sanitizeTopic } from './speaker-glossary';
import {
  speakerNameOf,
  type FeedEvent,
  type LivePartial,
  type SettingChange,
  type TranscriptEntry,
  type OtherTranslation,
} from './transcript';

export type ConversationState = {
  /** Changed only by the controller's transition(); see conversation-machine.ts. */
  phase: ConversationPhase;
  entries: TranscriptEntry[];
  events: FeedEvent[];
  partial: LivePartial | null;
  closingLines: LivePartial[];
  speakingLines: readonly string[];
  /** Speech was heard but the server has not answered yet. */
  speechPending: boolean;
  readiness: Readiness;
  error: ConversationErrorCode | null;
  /** A scripted demo is playing instead of a real conversation. */
  demo: boolean;
  /** Recording time banked by earlier stretches, and when the current stretch began. */
  recordedMs: number;
  recordingSince: number | null;
  /** The record the server writes for this conversation; kept across pauses and resumes. */
  conversationId: string | null;
  /** The room behind this conversation; kept across pauses and resumes. */
  room: Room | null;
  roster: Roster | null;
  guest: boolean;
  reading: boolean;
  /** A change of languages was sent and the server has not taken it yet. */
  applyingLanguages: boolean;
  /** When the list of languages last changed in this conversation. */
  languagesChangedAt: number | null;
  /** Someone keeps speaking this language, which isn't in the list. */
  suggestedLanguage: LanguageCode | null;
  microphoneRefused: boolean;
  /** Who this phone is in the roster. */
  participantId: string | null;
  /** The running session's server can read translations aloud. */
  serverSpeech: boolean;
  /** Hold-to-talk is held down. */
  talking: boolean;
  /** Names the user gave the server's speaker labels; the same name twice is one person. */
  speakerNames: SpeakerNames;
  /** The number shown for each of the server's labels, by first appearance on this screen. */
  speakerNumbers: SpeakerNumbers;
  /** The highest number given so far, also to speakers from before the labels started over. */
  speakerCount: number;
  /** Terms the user pinned, newest first, each "term" or "source=translation". */
  glossaryTerms: string[];
  topic: string;
  /** How to be heard better, while the server says so. */
  audioHint: AudioHint;
};

const INITIAL_STATE: ConversationState = {
  phase: 'idle',
  entries: [],
  events: [],
  partial: null,
  closingLines: [],
  speakingLines: [],
  speechPending: false,
  readiness: NOT_READY,
  error: null,
  demo: false,
  recordedMs: 0,
  recordingSince: null,
  conversationId: null,
  room: null,
  roster: null,
  guest: false,
  reading: false,
  applyingLanguages: false,
  languagesChangedAt: null,
  suggestedLanguage: null,
  microphoneRefused: false,
  participantId: null,
  serverSpeech: false,
  talking: false,
  speakerNames: {},
  speakerNumbers: {},
  speakerCount: 0,
  glossaryTerms: [],
  topic: '',
  audioHint: '',
};

export const useConversationStore = create<ConversationState>()(() => INITIAL_STATE);

export const elapsedMsOf = (
  { recordedMs, recordingSince }: Pick<ConversationState, 'recordedMs' | 'recordingSince'>,
  now = Date.now(),
): number => recordedMs + (recordingSince === null ? 0 : now - recordingSince);

export const selectInRoom = (state: ConversationState) => state.room?.shared === true;

export const selectIsHost = (state: ConversationState) =>
  state.roster !== null && state.roster.hostId === state.participantId;

/** The host turned this phone's mic off. */
export const selectMicOff = ({ roster, participantId }: ConversationState) =>
  roster?.participants.find((participant) => participant.id === participantId)?.canSpeak === false;

export const selectCanInvite = (state: ConversationState) =>
  state.room?.code != null && state.conversationId === null;

/** Which languages are spoken is the host's to say; a guest only chooses what they read. */
export const selectChoosesLanguages = (state: ConversationState) =>
  !selectInRoom(state) || selectIsHost(state);

/**
 * The topic and terms belong to the whole room and the last ones sent win, so only the host sets
 * them. A demo has no translator to tell.
 */
export const selectCanSetContext = (state: ConversationState) =>
  !state.demo && selectChoosesLanguages(state);

let nextEntryId = 0;
let nextEventId = 0;

const set = useConversationStore.setState;

type TranslationState = Pick<OtherTranslation, 'text' | 'pending'>;

const withPending = ({ text, pending }: TranslationState): TranslationState => ({
  text,
  ...(pending && { pending }),
});

const changeTranslation = (
  entry: TranscriptEntry,
  language: string | undefined,
  change: (before: TranslationState) => TranslationState,
): TranscriptEntry => {
  const { translationLanguage, otherTranslations: others = [] } = entry;
  if (!language || !translationLanguage || language === translationLanguage) {
    const { text, pending } = change({ text: entry.translation, pending: entry.pending });
    return { ...entry, translation: text, pending };
  }
  const before = others.find((each) => each.language === language);
  const after = { language, ...withPending(change(before ?? { text: '' })) };
  return {
    ...entry,
    otherTranslations: before
      ? others.map((each) => (each === before ? after : each))
      : [...others, after],
  };
};

const isAwaiting = ({ pending, otherTranslations = [] }: TranscriptEntry): boolean =>
  Boolean(pending) || otherTranslations.some((each) => each.pending);

const awaitingNothing = (entry: TranscriptEntry): TranscriptEntry => ({
  ...entry,
  pending: undefined,
  ...(entry.otherTranslations && {
    otherTranslations: entry.otherTranslations.map(({ language, text }) => ({ language, text })),
  }),
});

const changeEntry = (id: string, change: (entry: TranscriptEntry) => TranscriptEntry): void =>
  set(({ entries }) => ({
    entries: entries.map((entry) => (entry.id === id ? change(entry) : entry)),
  }));

export const conversationActions = {
  /** Clears the conversation's data; the phase is the controller's to change. */
  reset: () => set(({ phase }) => ({ ...INITIAL_STATE, phase })),
  /** Recording time runs while the microphone is on, also without a connection. */
  setPhase: (phase: ConversationPhase) =>
    set(({ recordedMs, recordingSince }) => {
      const now = Date.now();
      const banked = elapsedMsOf({ recordedMs, recordingSince }, now);
      const running = phase === 'recording' || phase === 'reconnecting';
      return {
        phase,
        recordedMs: banked,
        recordingSince: running ? now : null,
      };
    }),
  setReady: (ready: Partial<Readiness>) =>
    set(({ readiness }) => ({ readiness: { ...readiness, ...ready } })),
  setDemo: (demo: boolean) => set({ demo }),
  fail: (error: ConversationErrorCode | null) => set({ error }),
  setConversationId: (conversationId: string | null) => set({ conversationId }),
  setRoom: (room: Room | null) => set({ room }),
  setRoster: (roster: Roster | null) => set({ roster }),
  setParticipantId: (participantId: string | null) => set({ participantId }),
  setServerSpeech: (serverSpeech: boolean) => set({ serverSpeech }),
  setTalking: (talking: boolean) => set({ talking }),
  setAudioHint: (audioHint: AudioHint) => set({ audioHint }),
  nameSpeaker: (speaker: string, name: string) =>
    set(({ speakerNames }) => ({ speakerNames: renameSpeaker(speakerNames, speaker, name) })),
  /**
   * The server counts speakers from 1 again, so "Speaker 1" may now be someone else. Lines so far
   * keep the names and numbers they show, no name carries over, and numbering goes on.
   */
  restartSpeakers: () =>
    set(({ entries, speakerNames }) => ({
      speakerNames: {},
      speakerNumbers: {},
      entries: entries.map((entry) =>
        entry.speaker && !entry.formerSpeaker
          ? { ...entry, formerSpeaker: { name: speakerNameOf(entry, speakerNames) } }
          : entry,
      ),
    })),
  pinTerm: (term: string) =>
    set(({ glossaryTerms }) => ({ glossaryTerms: pinGlossaryTerm(glossaryTerms, term) })),
  unpinTerm: (term: string) =>
    set(({ glossaryTerms }) => ({ glossaryTerms: glossaryTerms.filter((item) => item !== term) })),
  setTopic: (topic: string) => set({ topic: sanitizeTopic(topic) }),
  markSpeechPending: () => set({ speechPending: true }),
  stopWaitingForSpeech: () => set({ speechPending: false }),
  setSpeaking: (speakingLines: readonly string[]) => set({ speakingLines }),
  setGuest: (guest: boolean) => set({ guest }),
  setApplyingLanguages: (applyingLanguages: boolean) => set({ applyingLanguages }),
  markLanguagesChanged: () => set({ languagesChangedAt: Date.now() }),
  suggestLanguage: (suggestedLanguage: LanguageCode | null) => set({ suggestedLanguage }),
  setReading: (reading: boolean, microphoneRefused = false) => set({ reading, microphoneRefused }),
  setLive: (lines: LivePartial[]) =>
    set({
      partial: lines.at(-1) ?? null,
      closingLines: lines.slice(0, -1),
      speechPending: false,
    }),

  /** Adds a committed sentence; the caller takes its live line away. */
  commit: (
    language: string,
    text: string,
    translation: string,
    unclear = false,
    speaker?: string,
    details: Pick<
      TranscriptEntry,
      | 'translationLanguage'
      | 'pending'
      | 'otherTranslations'
      | 'lineId'
      | 'corrected'
      | 'mine'
      | 'unexpected'
    > = {},
  ): string => {
    nextEntryId += 1;
    const id = String(nextEntryId);
    set(({ entries, speakerNumbers, speakerCount }) => {
      const numbers = speaker
        ? numberSpeaker(speakerNumbers, speaker, speakerCount)
        : speakerNumbers;
      const speakerNumber = speaker && numbers[speaker];
      return {
        speakerNumbers: numbers,
        speakerCount: Math.max(speakerCount, speakerNumber || 0),
        entries: [
          ...entries,
          {
            id,
            language,
            text,
            translation,
            time: Date.now(),
            ...(unclear ? { unclear: true } : {}),
            ...(speaker ? { speaker } : {}),
            ...(speakerNumber ? { speakerNumber } : {}),
            ...details,
          },
        ],
        speechPending: false,
      };
    });
    return id;
  },

  /** A brig fold shrinks a committed bubble to what the transcript does not already carry. */
  rewriteEntry: (id: string, text: string, translation: string): void =>
    set(({ entries }) => ({
      entries: entries.map((entry) =>
        entry.id === id ? { ...entry, text, translation, folded: true } : entry,
      ),
    })),

  /** A brig fold with nothing left removes the bubble; the transcription pane still shows it. */
  removeEntry: (id: string): void =>
    set(({ entries }) => ({ entries: entries.filter((entry) => entry.id !== id) })),

  /** The translation a line was shown without; it continues what was said of it before. */
  fillTranslation: (
    id: string,
    language: string | undefined,
    translation: string,
    unclear: boolean,
  ): void =>
    changeEntry(id, (entry) => ({
      ...changeTranslation(entry, language, ({ text, pending }) => ({
        text:
          !pending && text === translation ? text : [text, translation].filter(Boolean).join(' '),
      })),
      ...(unclear && { unclear: true }),
    })),

  awaitTranslation: (id: string, language: string | undefined): void =>
    changeEntry(id, (entry) =>
      changeTranslation(entry, language, ({ text }) => ({ text, pending: true })),
    ),

  continueTranslation: (id: string, language: string | undefined, piece: string): void =>
    changeEntry(id, (entry) =>
      changeTranslation(entry, language, ({ text, pending }) => ({
        text: [text, piece].filter(Boolean).join(' '),
        pending,
      })),
    ),

  /** No translation is coming for this line, or for any line when no id is given. */
  stopAwaitingTranslation: (id?: string, language?: string): void =>
    set(({ entries }) => ({
      entries: entries.map((entry) => {
        if (id === undefined) return isAwaiting(entry) ? awaitingNothing(entry) : entry;
        return entry.id === id
          ? changeTranslation(entry, language, ({ text }) => ({ text }))
          : entry;
      }),
    })),

  recordChange: (change: SettingChange) => {
    nextEventId += 1;
    const id = `event-${nextEventId}`;
    set(({ entries, events, partial }) => ({
      events: [
        ...events,
        {
          id,
          after: entries.length,
          ...(partial?.lineId && { afterLine: partial.lineId }),
          time: Date.now(),
          change,
        },
      ],
    }));
  },
};

/** Present mode is showing. Screen state, not session data, so ending a session keeps it. */
export const usePresentingStore = create<{ presenting: boolean }>()(() => ({ presenting: false }));

export const setPresenting = (presenting: boolean) => usePresentingStore.setState({ presenting });
