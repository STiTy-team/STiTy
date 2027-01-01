import {
  hearLine,
  LanguageSuggester,
  refuse,
  SUGGESTION_SHOWN_MS,
  type Evidence,
} from './language-suggestion';

const LISTED = ['ko', 'en'];
const FRENCH = 'Je voudrais un café maintenant';
const MINUTE = 60_000;

const french = (at: number, text = FRENCH) => ({ language: 'fr', text, unclear: false, at });

const hearAll = (lines: Parameters<typeof hearLine>[1][], start: Evidence = {}) => {
  let evidence = start;
  return lines.map((line) => {
    const heard = hearLine(evidence, line, LISTED);
    evidence = heard.evidence;
    return heard.suggestion;
  });
};

describe('hearLine', () => {
  it('suggests a language at its second clear line within 3 minutes', () => {
    expect(hearAll([french(0), french(3 * MINUTE)])).toEqual([null, 'fr']);
    expect(hearAll([french(0), french(3 * MINUTE + 1)])).toEqual([null, null]);
    expect(hearAll([french(0), french(4 * MINUTE), french(5 * MINUTE)])).toEqual([
      null,
      null,
      'fr',
    ]);
  });

  it('counts each language by itself', () => {
    const german = { ...french(1), language: 'de', text: 'Ich möchte jetzt einen Kaffee' };
    expect(hearAll([french(0), german, french(2)])).toEqual([null, null, 'fr']);
  });

  it('ignores short lines, unclear lines and lines in a listed or unknown language', () => {
    const short = french(0, 'Oui, merci beaucoup !');
    const unclear = { ...french(0), unclear: true };
    const english = { ...french(0), language: 'en' };
    const greek = { ...french(0), language: 'el' };
    for (const line of [short, unclear, english, greek]) {
      expect(hearAll([line, line, line])).toEqual([null, null, null]);
    }
  });

  it('counts two characters as a word where words are not spaced', () => {
    const japanese = (text: string) => ({ ...french(0), language: 'ja', text });
    const long = japanese('会議を始めましょう。');
    const short = japanese('はい、そうです。');
    expect(hearAll([long, long])).toEqual([null, 'ja']);
    expect(hearAll([short, short])).toEqual([null, null]);
  });

  it('needs five more lines after a no, over any time', () => {
    const lines = [1, 2, 3, 4, 5].map((n) => french(n * 10 * MINUTE));
    expect(hearAll(lines, refuse({}, 'fr'))).toEqual([null, null, null, null, 'fr']);
  });
});

describe('LanguageSuggester', () => {
  const show = jest.fn();
  let suggester: LanguageSuggester;
  const hear = (times: number) => {
    for (let n = 0; n < times; n += 1) suggester.hear(french(Date.now()), LISTED);
  };

  beforeEach(() => {
    jest.useFakeTimers();
    show.mockClear();
    suggester = new LanguageSuggester(show);
  });
  afterEach(() => jest.useRealTimers());

  it('takes the suggestion away after 20 seconds, as a no', () => {
    hear(2);
    expect(show.mock.calls).toEqual([['fr']]);
    jest.advanceTimersByTime(SUGGESTION_SHOWN_MS);
    expect(show).toHaveBeenLastCalledWith(null);
    show.mockClear();
    hear(4);
    expect(show).not.toHaveBeenCalled();
    hear(1);
    expect(show).toHaveBeenLastCalledWith('fr');
  });

  it('shows one suggestion at a time', () => {
    hear(2);
    const german = { ...french(0), language: 'de' };
    suggester.hear(german, LISTED);
    suggester.hear(german, LISTED);
    expect(show).toHaveBeenCalledTimes(1);
  });

  it('goes away once its language is in the list, and counts taking it out as a no', () => {
    hear(2);
    suggester.followList(['ko', 'en', 'fr'], ['ko', 'en']);
    expect(show).toHaveBeenLastCalledWith(null);
    suggester.followList(['ko', 'en'], ['ko', 'en', 'fr']);
    show.mockClear();
    hear(4);
    expect(show).not.toHaveBeenCalled();
  });

  it('forgets everything with the conversation', () => {
    hear(2);
    suggester.forget();
    expect(show).toHaveBeenLastCalledWith(null);
    show.mockClear();
    hear(1);
    jest.advanceTimersByTime(SUGGESTION_SHOWN_MS);
    expect(show).not.toHaveBeenCalled();
  });
});
