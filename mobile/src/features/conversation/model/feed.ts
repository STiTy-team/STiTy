import type { FeedEvent, LivePartial, TranscriptEntry } from './transcript';

export type FeedItem =
  | { kind: 'entry'; key: string; entry: TranscriptEntry }
  | { kind: 'live'; key: string; line: LivePartial }
  | { kind: 'event'; key: string; event: FeedEvent };

/** Interleaves setting changes with sentences, each change after the sentences before it. */
export const buildFeed = (
  entries: TranscriptEntry[],
  events: FeedEvent[],
  live: LivePartial[] = [],
): FeedItem[] => {
  const items: FeedItem[] = [];
  let next = 0;
  const placeEvents = (before: number) => {
    while (next < events.length && events[next]!.after <= before) {
      const event = events[next++]!;
      items.push({ kind: 'event', key: event.id, event });
    }
  };
  entries.forEach((entry, index) => {
    placeEvents(index);
    items.push({ kind: 'entry', key: entry.lineId ?? entry.id, entry });
  });
  placeEvents(Infinity);
  live.forEach((line) => items.push({ kind: 'live', key: line.lineId ?? 'live', line }));
  return items;
};

/**
 * The newest line keeps the live space, also once it is finished, until the next one begins.
 * Changes made after it stay below it.
 */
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
