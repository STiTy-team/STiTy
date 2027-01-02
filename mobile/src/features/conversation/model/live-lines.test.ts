import {
  closeAllLines,
  closeLine,
  correctedWords,
  giveUpLine,
  hearPartial,
  hearPiece,
  isEarlyPiece,
  NO_LIVE_LINES,
  translationOf,
  type HeardPartial,
  type HeardPiece,
  type LiveLines,
} from './live-lines';

const heard = (text: string, extra: Partial<HeardPartial> = {}): HeardPartial => ({
  text,
  language: 'ko',
  ...extra,
});

const hear = (...messages: HeardPartial[]): LiveLines =>
  messages.reduce(hearPartial, NO_LIVE_LINES);

const piece = (state: LiveLines, translation: string, segmentId?: string) =>
  hearPiece(state, { language: 'ko', translation, segmentId });

const shownLines = (state: LiveLines) =>
  state.lines.map((line) => {
    const { text: translation, draft } = translationOf(line);
    return { ...line, translation, draft };
  });

const newest = (state: LiveLines) => shownLines(state).at(-1)!;

const settledWords = (state: LiveLines) => {
  const { text, settledLength } = newest(state);
  return text.slice(0, settledLength);
};

describe('heard words', () => {
  it('opens one line and replaces its words', () => {
    const state = hear(heard('어제'), heard('어제 카페에'));
    expect(state.lines).toHaveLength(1);
    expect(newest(state)).toMatchObject({ text: '어제 카페에', language: 'ko', closing: false });
  });

  it('settles words that did not change, except the newest', () => {
    expect(settledWords(hear(heard('I want')))).toBe('');
    expect(settledWords(hear(heard('I want'), heard('I want to go')))).toBe('I want');
    expect(settledWords(hear(heard('I want'), heard('I want')))).toBe('I');
    expect(settledWords(hear(heard('I want to'), heard('I went to the')))).toBe('I');
  });

  it('settles characters in a language written without spaces', () => {
    const state = hear(
      heard('昨日カフ', { language: 'ja' }),
      heard('昨日カフェに', { language: 'ja' }),
    );
    expect(settledWords(state)).toBe('昨日カフ');
  });

  it('starts the next line when its words begin before the last final came', () => {
    const state = hear(
      heard('네 좋아요'),
      heard('네 좋아요 그럼 내일'),
      heard(''),
      heard('그럼 내일 봐요'),
    );
    expect(state.lines.map(({ text, closing }) => [text, closing])).toEqual([
      ['네 좋아요 그럼 내일', true],
      ['그럼 내일 봐요', false],
    ]);
  });

  it('starts the next line even without an empty partial in between', () => {
    const state = hear(heard('네 좋아요'), heard('네 좋아요 그럼 내일'), heard('그럼 내일'));
    expect(state.lines.map(({ closing }) => closing)).toEqual([true, false]);
  });

  it('goes on with a line that was only thought to be finished', () => {
    const state = hear(heard('네 좋아요'), heard(''), heard('네 좋아요 그럼'));
    expect(state.lines).toHaveLength(1);
    expect(newest(state)).toMatchObject({ text: '네 좋아요 그럼', closing: false });
  });
});

describe('translations of a live line', () => {
  it('takes a settled translation only when it is longer', () => {
    const state = hear(
      heard('어제', { committedTranslation: 'Yesterday I went', translation: 'to a' }),
      heard('어제 카페', { committedTranslation: 'Yesterday', translation: 'to a cafe' }),
      heard('어제 카페에', { committedTranslation: '', translation: 'to a cafe and' }),
    );
    expect(newest(state)).toMatchObject({
      translation: 'Yesterday I went',
      draft: 'to a cafe and',
    });
  });

  it('keeps the grey tail when only the heard words change', () => {
    const state = hear(heard('어제', { translation: 'Yesterday' }), heard('어제 카페에'));
    expect(newest(state).draft).toBe('Yesterday');
  });

  it('does not bring back older words with a slow translation', () => {
    const state = hear(
      heard('어제', { seq: 1 }),
      heard('어제 카페에 갔는데', { seq: 3 }),
      heard('어제', { seq: 1, translation: 'Yesterday' }),
    );
    expect(newest(state)).toMatchObject({ text: '어제 카페에 갔는데', draft: 'Yesterday' });
  });

  it('gives a slow translation to the line it is about', () => {
    const state = hear(
      heard('첫 줄', { seq: 1 }),
      heard('', { seq: 2 }),
      heard('둘째 줄', { seq: 3 }),
      heard('첫 줄', { seq: 1, translation: 'First line' }),
    );
    expect(shownLines(state).map(({ text, draft }) => [text, draft])).toEqual([
      ['첫 줄', 'First line'],
      ['둘째 줄', ''],
    ]);
  });

  it('ignores the translator’s empty partial about an earlier line', () => {
    const state = hear(
      heard('첫 줄', { seq: 1 }),
      heard('', { seq: 2 }),
      heard('둘째 줄', { seq: 3 }),
      heard('', { seq: 2, translation: '', committedTranslation: '' }),
    );
    expect(newest(state)).toMatchObject({ text: '둘째 줄', closing: false });
  });

  it('ignores a translation of a line that is already closed', () => {
    const closed = closeLine(hear(heard('첫 줄', { seq: 1 })), {
      original: '첫 줄',
      translation: 'First line',
    }).state;
    const state = [
      heard('둘째 줄', { seq: 3 }),
      heard('첫 줄', { seq: 1, translation: 'First' }),
    ].reduce(hearPartial, closed);
    expect(state.lines).toHaveLength(1);
    expect(newest(state)).toMatchObject({ text: '둘째 줄', draft: '' });
  });
});

describe('early pieces', () => {
  it.each(['lcp', 'early'])('knows a piece by its empty original and the reason %s', (reason) => {
    expect(isEarlyPiece({ original: '', translation: 'Hi', commitReason: reason })).toBe(true);
    expect(isEarlyPiece({ original: '말', translation: 'Hi', commitReason: reason })).toBe(false);
    expect(isEarlyPiece({ original: '', translation: '', commitReason: reason })).toBe(false);
  });

  it('keeps several pieces through an empty partial just before the final', () => {
    let state = hear(heard('어제 카페에 갔는데'));
    state = piece(state, 'Yesterday I went', '7').state;
    state = piece(state, 'to a cafe,', '7').state;
    state = hearPartial(state, heard('', { translation: '', committedTranslation: '' }));
    const closed = closeLine(state, {
      original: '어제 카페에 갔는데 사람이 많았어요.',
      translation: 'and it was crowded.',
      segmentId: '7',
    });
    expect(closed.translation).toBe('Yesterday I went to a cafe, and it was crowded.');
    expect(closed.state.lines).toEqual([]);
  });

  it('takes a piece that arrives after the empty partial', () => {
    const state = piece(hear(heard('정말이에요'), heard('')), 'Really.').state;
    expect(closeLine(state, { original: '정말이에요.', translation: '' }).translation).toBe(
      'Really.',
    );
  });

  it('holds a piece that is delivered twice only once', () => {
    const message = { language: 'ko', translation: 'I went', segmentId: '3', end: '0:00:04.00' };
    const once = hearPiece(hear(heard('네')), message).state;
    expect(hearPiece(once, message)).toEqual({
      state: once,
      added: false,
      lineId: newest(once).id,
    });
  });

  it('keeps words that were really said twice', () => {
    const message = { language: 'ko', segmentId: '19' };
    const first = { ...message, translation: '오, 오, 괜찮아요.', end: '0:01:03.00' };
    const second = { ...message, translation: '괜찮아요.', end: '0:01:03.40' };
    const { state, added } = hearPiece(hearPiece(NO_LIVE_LINES, first).state, second);
    expect(added).toBe(true);
    expect(newest(state).translation).toBe('오, 오, 괜찮아요. 괜찮아요.');
  });

  it('opens a line when the piece comes before any words', () => {
    const state = piece(NO_LIVE_LINES, 'Hello').state;
    expect(newest(state)).toMatchObject({ text: '', translation: 'Hello' });
  });

  it('removes the piece from the start of the grey tail', () => {
    const state = piece(hear(heard('어제', { translation: 'Yesterday I went' })), 'Yesterday I');
    expect(newest(state.state)).toMatchObject({ translation: 'Yesterday I', draft: 'went' });
  });

  it('goes to the line being translated, not to the next one', () => {
    const state = piece(hear(heard('첫 줄'), heard(''), heard('둘째 줄')), 'First').state;
    expect(shownLines(state).map(({ translation }) => translation)).toEqual(['First', '']);
  });
});

describe('a settled translation and the pieces it is made of', () => {
  const settled = (committedTranslation: string, translation = '') =>
    heard('옛날에', { committedTranslation, translation });
  const pieceAt = (translation: string, end: string) => ({
    language: 'ko',
    segmentId: '4',
    translation,
    end,
  });
  const A = pieceAt('I used to learn Spanish,', '0:04.00');
  const B = pieceAt('but now', '0:06.00');

  type Step = HeardPartial | HeardPiece;
  const play = (...steps: Step[]) =>
    steps.reduce<LiveLines>(
      (state, step) => ('text' in step ? hearPartial(state, step) : hearPiece(state, step).state),
      NO_LIVE_LINES,
    );
  const shown = (...steps: Step[]) => newest(play(...steps)).translation;
  const AB = 'I used to learn Spanish, but now';

  it.each<[string, Step[], string]>([
    ['piece first', [A, settled(A.translation), B, settled(AB)], AB],
    ['partial first', [settled(A.translation), A, settled(AB), B], AB],
    ['partial ahead of both pieces', [settled(AB), A, B], AB],
    ['pieces only', [A, B], AB],
    ['partials only', [settled(A.translation), settled(AB)], AB],
  ])('shows every word once, %s', (_, steps, expected) => {
    expect(shown(...steps)).toBe(expected);
  });

  it('adds a piece to what was settled before this phone joined', () => {
    expect(shown(settled(A.translation), B)).toBe(AB);
    expect(shown(settled(A.translation), B, settled(AB))).toBe(AB);
  });

  it('goes on after a reconnect in the middle of a line', () => {
    const before = play(A, settled(A.translation));
    const closing = closeAllLines(before);
    const replayed = hearPiece(hearPiece(closing, A).state, B).state;
    expect(newest(replayed).translation).toBe(AB);
    const closed = closeLine(hearPartial(replayed, settled(AB)), {
      original: '옛날에 스페인어를 배웠는데 지금은 아니에요.',
      translation: 'I do not.',
      segmentId: '4',
    });
    expect(closed.translation).toBe(`${AB} I do not.`);
  });

  it('holds a piece that is delivered again after a later one only once', () => {
    expect(shown(A, B, A, B)).toBe(AB);
  });

  it('keeps words that were really said twice, in either order', () => {
    const first = pieceAt('오, 오, 괜찮아요.', '1:03.00');
    const second = pieceAt('괜찮아요.', '1:03.40');
    const both = '오, 오, 괜찮아요. 괜찮아요.';
    expect(shown(first, settled(first.translation), second, settled(both))).toBe(both);
    expect(shown(first, settled(first.translation), second)).toBe(both);
    expect(shown(settled(first.translation), first, settled(both), second)).toBe(both);
    const yes = pieceAt('네.', '0:01.00');
    const yesAgain = pieceAt('네.', '0:02.00');
    expect(shown(yes, settled('네.'), yesAgain)).toBe('네. 네.');
  });
});

describe('a line translated into two languages', () => {
  const into = (targetLang: string, translation: string, segmentId: string, end = '1') => ({
    language: 'ja',
    translation,
    segmentId,
    targetLang,
    end,
  });
  const texts = ({ translations }: LiveLines['lines'][number]) =>
    Object.fromEntries(translations.map(({ language, text, draft }) => [language, [text, draft]]));

  it('keeps each language’s pieces and drafts apart, however they are mixed', () => {
    const heardFirst = hear({ text: '昨日カフェに', language: 'ja', seq: 1 });
    const state = [
      into('en', 'Yesterday I', '1'),
      into('ko', '어제 저는', '1'),
      into('en', 'went to a cafe', '1', '2'),
    ].reduce((lines, message) => hearPiece(lines, message).state, heardFirst);
    const drafted = hearPartial(state, {
      text: '昨日カフェに',
      language: 'ja',
      seq: 1,
      targetLang: 'ko',
      translation: '카페에',
      committedTranslation: '어제 저는',
    });
    expect(drafted.lines).toHaveLength(1);
    expect(texts(drafted.lines[0]!)).toEqual({
      en: ['Yesterday I went to a cafe', ''],
      ko: ['어제 저는', '카페에'],
    });
  });

  it('closes the segment it is for and hands over the other language’s words', () => {
    const state = [
      into('en', 'First', '1'),
      into('ko', '첫째', '1'),
      into('ko', '둘째', '2'),
      into('en', 'Second', '2'),
    ].reduce((lines, message) => hearPiece(lines, message).state, NO_LIVE_LINES);
    expect(state.lines.map(({ segmentId }) => segmentId)).toEqual(['1', '2']);
    const closed = closeLine(state, {
      original: '一番目',
      translation: 'line',
      segmentId: '1',
      targetLang: 'en',
    });
    expect(closed).toMatchObject({
      translation: 'First line',
      others: [{ language: 'ko', text: '첫째' }],
    });
    expect(closed.state.lines.map(texts)).toEqual([{ ko: ['둘째', ''], en: ['Second', ''] }]);
  });

  it('leaves a line alone that belongs to another segment', () => {
    const state = hearPiece(NO_LIVE_LINES, into('en', 'Second', '2')).state;
    const closed = closeLine(state, { original: 'x', translation: 'First', segmentId: '1' });
    expect(closed).toMatchObject({ translation: 'First', state });
  });

  it('joins a Korean continuation starting with a bare particle without inserting a space', () => {
    const state = [
      into('ko', '좋은 서비스', '1', '1'),
      into('ko', '를 제공합니다.', '1', '2'),
    ].reduce((lines, message) => hearPiece(lines, message).state, NO_LIVE_LINES);
    expect(texts(state.lines[0]!)).toEqual({ ko: ['좋은 서비스를 제공합니다.', ''] });
  });
});

describe('closing a line', () => {
  it('leaves the next speaker’s line open', () => {
    const state = hear(heard('첫 줄'), heard(''), heard('둘째 줄'));
    const closed = closeLine(state, { original: '첫 줄.', translation: 'First.' });
    expect(closed.lineId).toBe(state.lines[0]!.id);
    expect(closed.state.lines.map(({ text }) => text)).toEqual(['둘째 줄']);
  });

  it('drops an earlier line that never got a final', () => {
    const state = hear(heard('울림 소리'), heard(''), heard('진짜 말'));
    const closed = closeLine(state, { original: '진짜 말.', translation: 'Real words.' });
    expect(closed.state.lines).toEqual([]);
  });

  it('leaves the open line alone for a second voice heard under it', () => {
    const state = piece(hear(heard('긴 이야기를')), 'A long').state;
    const closed = closeLine(state, {
      original: '잠깐만요.',
      translation: 'Wait.',
      commitReason: 'overlap',
    });
    expect(closed).toMatchObject({ translation: 'Wait.', state });
    expect(closed.lineId).toBeUndefined();
  });

  it('works for a final that no line was open for', () => {
    expect(closeLine(NO_LIVE_LINES, { original: '네', translation: 'Yes' })).toEqual({
      state: NO_LIVE_LINES,
      translation: 'Yes',
      shown: '',
      others: [],
    });
  });

  it('gives up a closing line, unless part of its translation was already said', () => {
    const silent = hear(heard('기침'), heard(''));
    expect(giveUpLine(silent, newest(silent).id).lines).toEqual([]);

    const open = hear(heard('말'));
    expect(giveUpLine(open, newest(open).id).lines).toHaveLength(1);

    const said = closeAllLines(piece(hear(heard('말')), 'Words').state);
    expect(giveUpLine(said, newest(said).id).lines).toHaveLength(1);
  });
});

describe('corrected words', () => {
  it.each([
    ['I eat', 'I don’t really eat', ['don’t']],
    ['3시에 만나요', '4시에 만나요.', ['4시에']],
    ['저는 먹어요', '저는 안 먹어요.', ['안']],
    ['I eat', 'I eat 3 apples', []],
    ['I eat ap', 'I eat apples at home', []],
    ['', 'No.', []],
  ])('from %j to %j marks %j', (shown, final, marked) => {
    expect(correctedWords(shown, final)).toEqual(marked);
  });
});

describe('a sentence whose translation was given early', () => {
  const early = 'The English came out through the voice, but it is not being written';

  it.each([
    ['out right now.', `${early} out right now.`],
    ['', early],
  ])('keeps it when the live line is emptied before the final "%s"', (rest, whole) => {
    const begun = hear(heard('이게 그 음성으로 영어는 나왔는데', { seq: 1 }));
    const spoken = piece(begun, early, '1').state;
    const emptied = hearPartial(spoken, heard('', { seq: 2 }));
    expect(newest(emptied).translation).toBe(early);
    const closed = closeLine(emptied, {
      original: '이게 그 음성으로 영어는 나왔는데 지금 안 받아 적어졌어요.',
      translation: rest,
      segmentId: '1',
    });
    expect(closed.translation).toBe(whole);
  });
});
