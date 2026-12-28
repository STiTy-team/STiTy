import type { LanguageSettings } from '@/stores/preferences-store';

import { entryTableLine, partialTableLine, tableLanguages, type TableLine } from './table-line';

const settings: LanguageSettings = { languages: ['ko', 'en'], myLanguage: 'ko' };
const korean = { language: 'ko', text: '안녕', translation: 'Hello' };
const english = { language: 'en', text: 'Hello', translation: '안녕' };

const brief = ({ cells, others }: TableLine) => ({
  cells: cells.map(({ language, state, text }) => `${language} ${state} ${text}`.trim()),
  others: others.map(({ language, text }) => `${language} ${text}`),
});

describe('tableLanguages', () => {
  it('keeps each language in its place when "mine" changes', () => {
    expect(tableLanguages(settings)).toEqual(['ko', 'en']);
    expect(tableLanguages({ ...settings, myLanguage: 'en' })).toEqual(['ko', 'en']);
  });

  it('shows my language and the one it is translated to when there are more', () => {
    expect(tableLanguages({ languages: ['ja', 'ko', 'en'], myLanguage: 'en' })).toEqual([
      'ja',
      'en',
    ]);
  });
});

describe('entryTableLine', () => {
  it('puts each language in the same place whoever spoke', () => {
    expect(brief(entryTableLine(korean, settings)).cells).toEqual([
      'ko said 안녕',
      'en translated Hello',
    ]);
    expect(brief(entryTableLine(english, settings)).cells).toEqual([
      'ko translated 안녕',
      'en said Hello',
    ]);
  });

  it('tells a translation that is coming from one that is not', () => {
    const line = { ...korean, translation: '' };
    expect(brief(entryTableLine({ ...line, pending: true }, settings)).cells[1]).toBe('en waiting');
    expect(brief(entryTableLine(line, settings)).cells[1]).toBe('en missing');
  });

  it('keeps the words of a third language beside the translation', () => {
    const line = { language: 'ja', text: 'はい', translation: '네', translationLanguage: 'ko' };
    expect(brief(entryTableLine(line, settings))).toEqual({
      cells: ['ko translated 네', 'en missing'],
      others: ['ja はい'],
    });
  });

  it('keeps a translation into a language that is no longer on screen', () => {
    const line = { ...korean, translation: 'こんにちは', translationLanguage: 'ja' };
    expect(brief(entryTableLine(line, settings)).others).toEqual(['ja こんにちは']);
  });

  it('shows what is left of a folded line once, as the translation it is', () => {
    const line = { ...korean, text: 'Hello', translation: 'Hello', folded: true };
    expect(brief(entryTableLine(line, settings)).cells).toEqual([
      'ko folded',
      'en translated Hello',
    ]);
  });
});

it('separates the firm and the changing part of a live line', () => {
  const live = {
    language: 'ko',
    text: '어제 카페에',
    committedTranslation: 'Yesterday',
    translation: 'at',
  };
  expect(partialTableLine(live, settings).cells).toEqual([
    { language: 'ko', state: 'said', text: '', draft: '어제 카페에' },
    { language: 'en', state: 'translated', text: 'Yesterday', draft: 'at' },
  ]);
  expect(partialTableLine({ language: 'ko', text: '어제' }, settings).cells[1]?.state).toBe(
    'waiting',
  );
});
