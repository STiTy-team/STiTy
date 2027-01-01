import de from './locales/de.json';
import en from './locales/en.json';
import es from './locales/es.json';
import fr from './locales/fr.json';
import id from './locales/id.json';
import ja from './locales/ja.json';
import ko from './locales/ko.json';
import th from './locales/th.json';
import vi from './locales/vi.json';
import zh from './locales/zh.json';

const prefixed = (name: string, group: object) =>
  Object.fromEntries(Object.entries(group).map(([key, value]) => [`${name}.${key}`, value]));

const shape = ({
  conversation,
  glossary,
  screenLayout,
  home,
  languages,
}: Pick<typeof en, 'conversation' | 'glossary' | 'screenLayout' | 'home' | 'languages'>) =>
  Object.entries({
    ...conversation,
    ...conversation.audioHints,
    ...glossary,
    ...prefixed('home', home),
    ...prefixed('languages', languages),
    ...prefixed('screenLayout', screenLayout),
  })
    .map(([key, value]) => [
      key,
      String(value)
        .match(/\{\{\w+\}\}/g)
        ?.sort() ?? [],
    ])
    .sort();

it.each(Object.entries({ de, es, fr, id, ja, ko, th, vi, zh }))(
  '%s has every conversation, home, language, glossary and screen layout string, with the same variables',
  (_, locale) => {
    expect(shape(locale)).toEqual(shape(en));
  },
);
