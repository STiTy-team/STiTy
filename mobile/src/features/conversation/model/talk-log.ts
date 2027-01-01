import type { LanguageSettings } from '@/stores/preferences-store';

import { entryTableLine, readerLine } from './table-line';
import type { TranscriptEntry } from './transcript';

export type LoggedLine = { id: string; text: string | null };

export const talkLog = (entries: TranscriptEntry[], settings: LanguageSettings): LoggedLine[] =>
  entries
    .filter(({ pending }) => !pending)
    .map((entry) => {
      const { large } = readerLine(entryTableLine(entry, settings), settings.myLanguage);
      return { id: entry.id, text: large.text || null };
    });
