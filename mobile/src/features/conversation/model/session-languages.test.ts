import { sameLanguages, sessionLanguages } from './session-languages';

it('leaves two languages to the pair rule, and clears an earlier map', () => {
  expect(
    sessionLanguages({ languages: ['ko', 'en'], myLanguage: 'ko', peerLanguage: 'en' }),
  ).toEqual({ lang: 'ko', targetLang: 'en', langMap: {} });
});

it('translates a third language into both on screen', () => {
  expect(
    sessionLanguages({ languages: ['ko', 'en', 'ja'], myLanguage: 'ko', peerLanguage: 'en' })
      .langMap,
  ).toEqual({ ko: ['en'], en: ['ko'], ja: ['ko', 'en'] });
});

it('tells an answer to the latest change from one to an earlier change', () => {
  const two = { lang: 'ko', targetLang: 'en', langMap: {} };
  const three = { ...two, langMap: { ko: ['en'], en: ['ko'], ja: ['ko', 'en'] } };
  const reordered = { ...two, langMap: { ja: ['ko', 'en'], en: ['ko'], ko: ['en'] } };
  expect(sameLanguages(two, three)).toBe(false);
  expect(sameLanguages(three, reordered)).toBe(true);
});
