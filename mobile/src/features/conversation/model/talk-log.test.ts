import type { LanguageSettings } from '@/stores/preferences-store';

import { talkLog } from './talk-log';
import type { TranscriptEntry } from './transcript';

const settings: LanguageSettings = { languages: ['ko', 'en'], myLanguage: 'ko' };
const line = (id: string, extra: Partial<TranscriptEntry> = {}): TranscriptEntry => ({
  id,
  language: 'en',
  text: 'Hello',
  translation: '안녕',
  time: 0,
  ...extra,
});

it('has each finished line in the reader’s language, and a late one once it is complete', () => {
  const entries = [
    line('1'),
    line('2', { language: 'ko', text: '네', translation: 'Yes' }),
    line('3', { translation: '', pending: true }),
    line('4', { translation: '' }),
  ];
  expect(talkLog(entries, settings)).toEqual([
    { id: '1', text: '안녕' },
    { id: '2', text: '네' },
    { id: '4', text: null },
  ]);
});
