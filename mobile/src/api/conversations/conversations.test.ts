import type { HttpClient } from '@/api/http';
import { createLiveConversations } from '@/api/conversations/conversations.live';
import { createMockConversations } from '@/api/conversations/conversations.mock';
import { withMockRecording } from '@/api/mock/recorder';
import { mockStore } from '@/api/mock/store';
import { transcriptDocumentSchema } from '@/api/schemas';
import type { LiveApi, LiveOpenOptions, LiveSession } from '@/api/types';

jest.mock('@/api/mock/runtime', () => ({
  mockCall: async (
    schema: { parse: (value: unknown) => unknown } | null,
    run: () => Promise<unknown>,
  ) => {
    const value = await run();
    return schema ? schema.parse(value) : undefined;
  },
}));

const records = createMockConversations();

const recordConversation = async (...lines: { text: string; speaker?: string }[]) => {
  await mockStore.update((data) => {
    data.signedIn = true;
  });
  let options!: LiveOpenOptions;
  const live = withMockRecording({
    open: async (opened: LiveOpenOptions) => {
      options = opened;
      return { close: async () => {} } as LiveSession;
    },
  } as LiveApi);
  const session = await live.open({
    languages: { lang: 'ko', targetLang: 'en' },
    save: true,
    conversationId: null,
    handlers: { onFinal: () => {} },
  } as unknown as LiveOpenOptions);
  for (const { text, speaker } of lines) {
    options.handlers.onFinal({
      type: 'final',
      original: text,
      translation: `(${text})`,
      language: 'ko',
      speaker,
    });
  }
  await session.close();
  return session.conversationId!;
};

const namesIn = async (id: string) =>
  Object.fromEntries((await records.get(id)).speakers.map(({ id: label, name }) => [label, name]));

beforeEach(() => mockStore.reset());

describe('names in a mocked record', () => {
  it('keeps each line’s speaker, and names, renames and clears them', async () => {
    const id = await recordConversation(
      { text: '하나', speaker: 'Speaker 1' },
      { text: '둘', speaker: 'Speaker 2' },
      { text: '셋' },
    );
    expect((await records.get(id)).paragraphs.map(({ speakerId }) => speakerId)).toEqual([
      'Speaker 1',
      'Speaker 2',
      'ko',
    ]);
    await records.nameSpeakers(id, { 'Speaker 1': 'Minji', 'Speaker 2': 'Kim', 'Speaker 9': 'X' });
    expect(await namesIn(id)).toMatchObject({ 'Speaker 1': 'Minji', 'Speaker 2': 'Kim' });
    expect(await namesIn(id)).not.toHaveProperty(['Speaker 9']);
    await records.nameSpeakers(id, { 'Speaker 1': 'Minsu' });
    expect(await namesIn(id)).toMatchObject({ 'Speaker 1': 'Minsu', 'Speaker 2': undefined });
  });

  it('deletes the names with the record and does not bring it back', async () => {
    const id = await recordConversation({ text: '하나', speaker: 'Speaker 1' });
    await records.nameSpeakers(id, { 'Speaker 1': 'Minji' });
    await records.remove(id);
    await expect(records.nameSpeakers(id, { 'Speaker 1': 'Minji' })).rejects.toMatchObject({
      kind: 'notFound',
    });
    expect(JSON.stringify(await mockStore.read())).not.toContain('Minji');
  });

  it('opens records saved without names', async () => {
    const { items } = await records.list({});
    for (const { id } of items) {
      const { speakers } = await records.get(id);
      expect(speakers.length).toBeGreaterThan(0);
      expect(speakers.every(({ name }) => name === undefined)).toBe(true);
    }
  });
});

describe('the live contract', () => {
  it('accepts a record from a server that knows no names', () => {
    const speaker = { id: 'Speaker 1', label: 'Speaker 1', language: 'ko', isMe: false };
    const document = {
      id: 'r',
      title: '',
      startedAt: '',
      endedAt: '',
      languages: ['ko', 'en'],
      myLanguage: 'ko',
      speakers: [speaker],
      paragraphs: [],
      summary: { status: 'unavailable' },
    };
    expect(transcriptDocumentSchema.parse(document).speakers).toEqual([speaker]);
    const named = { ...document, speakers: [{ ...speaker, name: 'Minji' }] };
    expect(transcriptDocumentSchema.parse(named).speakers[0]!.name).toBe('Minji');
  });

  it('sends names in the body, never in the address', async () => {
    const request = jest.fn(async () => undefined);
    const live = createLiveConversations({ request } as unknown as HttpClient);
    await live.nameSpeakers('rec 1', { 'Speaker 1': 'Minji' });
    expect(request).toHaveBeenCalledWith({
      method: 'PATCH',
      path: '/conversations/rec%201',
      body: { speakerNames: { 'Speaker 1': 'Minji' } },
      auth: true,
    });
  });
});
