import { z } from 'zod';

import type { SpeakerNames } from '@/domain/speakers';

/** Wire contract with the ASR server — see docs/WEBSOCKET_PROTOCOL.md at the repository root. */

export const CONVERSATION_PATH = '/api/v1/ws';

export const AUDIO_FORMAT = {
  sampleRate: 16_000,
  chunkSamples: 1_600,
} as const;

const helloSchema = z.object({
  type: z.literal('hello'),
  message: z.string().optional(),
  /** The commit the server runs. */
  build: z.string().optional(),
});
const readySchema = z.object({
  type: z.literal('ready'),
  message: z.string().optional(),
  /** The record the server is writing for this session; null or absent when not recorded. */
  conversationId: z.string().nullable().default(null),
  /** Who this phone is in `room` messages. */
  participantId: z.string().nullable().default(null),
  /** The server can synthesize translations on `speak`. */
  speech: z.boolean().default(false),
  /** The server can say a waiting line shorter on `shorten`. */
  shortens: z.boolean().default(false),
  /** The server wants to know with `hurried` when its speech is played faster. */
  hurries: z.boolean().default(false),
  /** The server takes `end_line`. */
  endsLines: z.boolean().default(false),
  /** Takes this seat back on a new connection. Private: it goes nowhere but into `start`. */
  resumeToken: z.string().nullable().default(null),
  /** This connection took the seat back, so the room and its speaker numbers went on. */
  resumed: z.boolean().default(false),
  /** Bytes of sound that arrived on this seat, over all its connections; null from older servers. */
  audioReceived: z.number().nullable().default(null),
});

const pongSchema = z.object({ type: z.literal('pong') });

const roomSchema = z.object({
  type: z.literal('room'),
  hostId: z.string().nullable(),
  participants: z.array(z.object({ id: z.string(), number: z.number(), canSpeak: z.boolean() })),
});

const configuredSchema = z.object({
  type: z.literal('config_ok'),
  lang: z.string().default(''),
  targetLang: z.string().default(''),
  langMap: z.record(z.string(), z.array(z.string())).default({}),
});

const partialSchema = z.object({
  type: z.literal('partial'),
  text: z.string().default(''),
  language: z.string().default(''),
  seq: z.number().optional(),
  translation: z.string().optional(),
  committedTranslation: z.string().optional(),
  targetLang: z.string().optional(),
});

const finalSchema = z.object({
  type: z.literal('final'),
  original: z.string().default(''),
  translation: z.string().default(''),
  language: z.string().default(''),
  /** Present when the server fans one segment out to several targets (one final per target). */
  targetLang: z.string().optional(),
  start: z.string().optional(),
  end: z.string().optional(),
  commitReason: z.string().optional(),
  segmentId: z.union([z.string(), z.number()]).transform(String).optional(),
  /** Present once the server separates speakers. */
  speaker: z.string().optional(),
  unclear: z.boolean().optional(),
  /** The phones that heard it, loudest first. */
  sources: z
    .array(z.object({ participantId: z.string().nullable() }))
    .catch([])
    .optional(),
  /** The translation is late: it follows in another final of the same segment and target. */
  pending: z.boolean().optional(),
});

const foldSchema = z.object({
  type: z.literal('fold'),
  segmentId: z.union([z.string(), z.number()]).transform(String),
  targetLang: z.string().default(''),
  original: z.string().default(''),
  /** What remains of the folded final; empty means the line disappears. */
  replacement: z.string().default(''),
});

/** One synthesized clause of a `speak` request, in order; exactly one has `last`. */
const speechSchema = z.object({
  type: z.literal('speech'),
  utteranceId: z.string(),
  seq: z.number().int().nonnegative(),
  last: z.boolean(),
  sampleRate: z.number().int().positive(),
  /** Base64-encoded PCM, signed 16-bit little-endian, mono. */
  audio: z.string(),
  /** The words in this audio, so a failure halfway repeats and loses none. */
  text: z.string().optional(),
});

const speechFailedSchema = z.object({
  type: z.literal('speech_failed'),
  utteranceId: z.string(),
  reason: z.string().default(''),
});

/** A shorter way to say a line, for the voice only. Not every `shorten` is answered. */
const shortenedSchema = z.object({
  type: z.literal('shortened'),
  lineId: z.string(),
  text: z.string().min(1),
});

/** Sent only when it changes; '' clears it, and so does a hint this app doesn't know. */
const audioHintSchema = z.object({
  type: z.literal('audio_hint'),
  hint: z.enum(['', 'move_closer', 'audio_clipping']).catch(''),
});

const capacitySchema = z.object({
  type: z.literal('capacity'),
  active: z.number(),
  max: z.number().positive(),
});

/** The server refuses or abandons the session, e.g. a bad `start` or no free slot. */
const errorSchema = z.object({
  type: z.literal('error'),
  message: z.string().default(''),
  code: z.string().optional(),
});

const serverMessageSchema = z.discriminatedUnion('type', [
  helloSchema,
  readySchema,
  pongSchema,
  partialSchema,
  finalSchema,
  foldSchema,
  capacitySchema,
  roomSchema,
  configuredSchema,
  speechSchema,
  speechFailedSchema,
  shortenedSchema,
  audioHintSchema,
  errorSchema,
]);

export type ServerMessage = z.infer<typeof serverMessageSchema>;
export type PartialMessage = z.infer<typeof partialSchema>;
export type FinalMessage = z.infer<typeof finalSchema>;
export type FoldMessage = z.infer<typeof foldSchema>;
export type CapacityMessage = z.infer<typeof capacitySchema>;
export type ConfiguredMessage = z.infer<typeof configuredSchema>;
export type RoomMessage = z.infer<typeof roomSchema>;
export type SpeechMessage = z.infer<typeof speechSchema>;
export type SpeechFailedMessage = z.infer<typeof speechFailedSchema>;
export type ShortenedMessage = z.infer<typeof shortenedSchema>;
export type AudioHintMessage = z.infer<typeof audioHintSchema>;
export type AudioHint = AudioHintMessage['hint'];
export type ErrorMessage = z.infer<typeof errorSchema>;

/** Returns null for binary frames, malformed JSON and message types the app does not use. */
export const parseServerMessage = (data: unknown): ServerMessage | null => {
  if (typeof data !== 'string') return null;
  let json: unknown;
  try {
    json = JSON.parse(data);
  } catch {
    return null;
  }
  const result = serverMessageSchema.safeParse(json);
  return result.success ? result.data : null;
};

export type DeviceInfo = {
  platform: string;
  version?: string;
  model?: string;
  /** The commit this app was built from. */
  build?: string;
  headset?: boolean;
};

/** What the conversation is about and the names and terms to keep, for better translation. */
export type ConversationContext = {
  /** At most 120 characters. */
  topic: string;
  /** At most 32 terms of 48 characters, each "term" or "source=translation". */
  glossary: string[];
  /** The whole list each time. For this person's own notes; other people in the room don't get it. */
  speakerNames?: SpeakerNames;
};

/** Fields after `translate` are optional additions; servers that don't know them ignore them. */
export type StartMessage = {
  type: 'start';
  lang: string;
  targetLang: string;
  /** What each spoken language is translated into; empty leaves it to `lang` and `targetLang`. */
  langMap?: Record<string, string[]>;
  translate: boolean;
  token?: string;
  save?: boolean;
  conversationId?: string;
  /** The server refuses a `conversationId` that isn't open instead of opening it. */
  join?: boolean;
  clientVersion?: string;
  /** Kept with server recordings, to tell later which phone a track came from. */
  device?: DeviceInfo;
  /** Development builds: ask the server to save this phone's audio and messages for debugging. */
  recording?: boolean;
  /** Asks for a `resumeToken`; the server then keeps the seat for a while after a dropped connection. */
  resumable?: boolean;
  resumeToken?: string;
  /** How many `final` and `fold` messages this seat has received; the server sends the rest again. */
  received?: number;
  /** This app fills in a translation that comes after its line; without it the server holds the line. */
  lateTranslations?: boolean;
} & Partial<ConversationContext>;

export type SpeakRequest = {
  utteranceId: string;
  /** At most 400 characters. */
  text: string;
  language: string;
  rate: number;
  speaker?: string;
};

export type ShortenRequest = { lineId: string; text: string; language: string };

/** The samples of a speech chunk that were played: `step` from each start, then the rest up to `end`. */
export type HurriedReport = {
  utteranceId: string;
  seq: number;
  step: number;
  starts: number[];
  end: number;
};

export type ClientMessage =
  | StartMessage
  | ({
      type: 'config';
      lang?: string;
      targetLang?: string;
      langMap?: Record<string, string[]>;
      recording?: boolean;
    } & Partial<ConversationContext>)
  | { type: 'stop' }
  | { type: 'finish' }
  | { type: 'end_line' }
  | { type: 'ping' }
  | { type: 'set_mic'; participantId: string; canSpeak: boolean }
  | { type: 'set_all_mics'; canSpeak: boolean }
  | { type: 'remove_participant'; participantId: string }
  | ({ type: 'speak' } & SpeakRequest)
  | ({ type: 'shorten' } & ShortenRequest)
  | ({ type: 'hurried' } & HurriedReport)
  | { type: 'stop_speaking' }
  | { type: 'tts_log'; text: string; lang: string; start: string; end: string };

export const encodeClientMessage = (message: ClientMessage): string => JSON.stringify(message);
