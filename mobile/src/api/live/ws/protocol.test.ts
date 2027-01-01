import { encodeClientMessage, parseServerMessage } from './protocol';

describe('parseServerMessage', () => {
  it('parses a final and fills missing fields', () => {
    expect(
      parseServerMessage(JSON.stringify({ type: 'final', original: 'hi', language: 'en' })),
    ).toEqual({ type: 'final', original: 'hi', translation: '', language: 'en' });
  });

  it('keeps an empty partial, which clears the live line', () => {
    expect(parseServerMessage(JSON.stringify({ type: 'partial', text: '' }))).toMatchObject({
      type: 'partial',
      text: '',
    });
  });

  it('reads the languages the server took, and who heard a line', () => {
    const langMap = { ko: ['en'], en: ['ko'] };
    expect(
      parseServerMessage(
        JSON.stringify({
          type: 'config_ok',
          lang: 'ko',
          targetLang: 'en',
          langMap,
          recording: false,
        }),
      ),
    ).toEqual({ type: 'config_ok', lang: 'ko', targetLang: 'en', langMap });
    const sources = [{ participantId: 'p1', share: 0.8 }];
    expect(parseServerMessage(JSON.stringify({ type: 'final', sources }))).toMatchObject({
      sources: [{ participantId: 'p1' }],
    });
    expect(parseServerMessage(JSON.stringify({ type: 'final', sources: 'x' }))).toMatchObject({
      type: 'final',
      sources: [],
    });
  });

  it('ignores binary frames, bad JSON, unknown and invalid messages', () => {
    expect(parseServerMessage(new ArrayBuffer(4))).toBeNull();
    expect(parseServerMessage('{not json')).toBeNull();
    expect(parseServerMessage(JSON.stringify({ type: 'displays' }))).toBeNull();
    expect(parseServerMessage(JSON.stringify({ type: 'capacity', active: 1, max: 0 }))).toBeNull();
  });
});

describe('error', () => {
  it('parses the server reason and code', () => {
    expect(
      parseServerMessage(JSON.stringify({ type: 'error', message: 'busy', code: 'capacity' })),
    ).toEqual({ type: 'error', message: 'busy', code: 'capacity' });
    expect(parseServerMessage(JSON.stringify({ type: 'error' }))).toEqual({
      type: 'error',
      message: '',
    });
  });
});

describe('session additions', () => {
  it('reads the conversation id from ready, and null from servers that send none', () => {
    expect(
      parseServerMessage(JSON.stringify({ type: 'ready', conversationId: 'c-1' })),
    ).toMatchObject({ conversationId: 'c-1' });
    expect(parseServerMessage(JSON.stringify({ type: 'ready' }))).toMatchObject({
      conversationId: null,
    });
  });

  it('keeps segment ids and speakers on a final', () => {
    expect(
      parseServerMessage(
        JSON.stringify({ type: 'final', original: 'hi', segmentId: 7, speaker: 'spk-2' }),
      ),
    ).toMatchObject({ segmentId: '7', speaker: 'spk-2' });
  });

  it('parses provisional translations on partial and unclear flag on final', () => {
    expect(
      parseServerMessage(
        JSON.stringify({
          type: 'partial',
          text: '어제 카페에 갔는데',
          language: 'ko',
          committedTranslation: 'Yesterday I went to a cafe,',
          translation: 'and it was crowded',
          targetLang: 'en',
        }),
      ),
    ).toMatchObject({
      type: 'partial',
      text: '어제 카페에 갔는데',
      committedTranslation: 'Yesterday I went to a cafe,',
      translation: 'and it was crowded',
      targetLang: 'en',
    });
    expect(
      parseServerMessage(
        JSON.stringify({
          type: 'final',
          original: '아이고.',
          translation: 'Oh dear.',
          language: 'ko',
          unclear: true,
        }),
      ),
    ).toMatchObject({ type: 'final', unclear: true });
  });
});

describe('speech', () => {
  const speech = {
    type: 'speech',
    utteranceId: '17',
    seq: 0,
    last: true,
    sampleRate: 24_000,
    audio: 'AAA=',
  };

  it('reads whether the server speaks from ready, and false from servers that say nothing', () => {
    expect(parseServerMessage(JSON.stringify({ type: 'ready', speech: true }))).toMatchObject({
      speech: true,
    });
    expect(parseServerMessage(JSON.stringify({ type: 'ready' }))).toMatchObject({ speech: false });
  });

  it('tells an older server, which says nothing about the sound it got, from one that got none', () => {
    expect(parseServerMessage(JSON.stringify({ type: 'ready' }))).toMatchObject({
      audioReceived: null,
    });
    expect(parseServerMessage(JSON.stringify({ type: 'ready', audioReceived: 0 }))).toMatchObject({
      audioReceived: 0,
    });
  });

  it('parses audio and failures', () => {
    expect(parseServerMessage(JSON.stringify(speech))).toEqual(speech);
    const failed = { type: 'speech_failed', utteranceId: '17', reason: 'busy' };
    expect(parseServerMessage(JSON.stringify(failed))).toEqual(failed);
  });

  it('ignores audio it could not play', () => {
    expect(parseServerMessage(JSON.stringify({ ...speech, sampleRate: 0 }))).toBeNull();
    expect(parseServerMessage(JSON.stringify({ ...speech, audio: undefined }))).toBeNull();
  });
});

describe('encodeClientMessage', () => {
  it('serializes the start handshake', () => {
    expect(
      JSON.parse(
        encodeClientMessage({ type: 'start', lang: 'en', targetLang: 'ko', translate: true }),
      ),
    ).toEqual({ type: 'start', lang: 'en', targetLang: 'ko', translate: true });
  });
});
