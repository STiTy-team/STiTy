import type { FeedEvent, LivePartial, TranscriptEntry } from './transcript';

export type FeedItem =
  | { kind: 'entry'; key: string; entry: TranscriptEntry }
  | { kind: 'live'; key: string; line: LivePartial }
  | { kind: 'event'; key: string; event: FeedEvent };

/** Interleaves changes with sentences, each after the sentences before it, also unfinished ones. */
export const buildFeed = (
  entries: TranscriptEntry[],
  events: FeedEvent[],
  live: LivePartial[] = [],
): FeedItem[] => {
  const lines: FeedItem[] = [
    ...entries.map((entry) => ({
      kind: 'entry' as const,
      key: entry.lineId ?? entry.id,
      entry,
    })),
    ...live.map((line) => ({ kind: 'live' as const, key: line.lineId ?? 'live', line })),
  ];
  const placeOf = ({ after, afterLine }: FeedEvent) =>
    Math.max(after, lines.findLastIndex(({ key }) => key === afterLine) + 1);
  const items: FeedItem[] = [];
  let placed = 0;
  for (const event of events) {
    const place = placeOf(event);
    while (placed < Math.min(place, lines.length)) items.push(lines[placed++]!);
    items.push({ kind: 'event', key: event.id, event });
  }
  return [...items, ...lines.slice(placed)];
};

export const splitFeed = (items: FeedItem[]): { history: FeedItem[]; newest: FeedItem[] } => {
  const start = items.findLastIndex(({ kind }) => kind !== 'event');
  return start === -1
    ? { history: items, newest: [] }
    : { history: items.slice(0, start), newest: items.slice(start) };
};

const speakerOf = (item: FeedItem | undefined): string | undefined =>
  item?.kind === 'entry' && !item.entry.formerSpeaker ? item.entry.speaker : undefined;

export const continuesSpeaker = (item: FeedItem, previous: FeedItem | undefined): boolean => {
  const speaker = speakerOf(item);
  return speaker !== undefined && speaker === speakerOf(previous);
};
