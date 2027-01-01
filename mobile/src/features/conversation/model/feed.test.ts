import { buildFeed, continuesSpeaker, splitFeed } from './feed';
import type { FeedEvent, TranscriptEntry } from './transcript';

const entry = (id: string): TranscriptEntry => ({
  id,
  language: 'en',
  text: id,
  translation: '',
  time: 0,
});

const event = (id: string, after: number): FeedEvent => ({
  id,
  after,
  time: 0,
  change: { kind: 'muted', muted: true },
});

const ids = (items: ReturnType<typeof buildFeed>) => items.map((item) => item.key);

describe('buildFeed', () => {
  it('places each change after the sentences committed before it', () => {
    const feed = buildFeed([entry('a'), entry('b'), entry('c')], [event('x', 1), event('y', 3)]);
    expect(ids(feed)).toEqual(['a', 'x', 'b', 'c', 'y']);
  });

  it('shows changes made before anyone spoke', () => {
    expect(ids(buildFeed([], [event('x', 0)]))).toEqual(['x']);
    expect(ids(buildFeed([entry('a')], [event('x', 0)]))).toEqual(['x', 'a']);
  });
});

describe('splitFeed', () => {
  const live = { lineId: 'line-9', text: 'now', language: 'en' };
  const keys = (items: { key: string }[]) => items.map(({ key }) => key);

  it('keeps a finished line in the live space until the next one begins', () => {
    const finished = { ...entry('b'), lineId: 'line-8' };
    const before = splitFeed(buildFeed([entry('a'), finished], []));
    expect([keys(before.history), keys(before.newest)]).toEqual([['a'], ['line-8']]);

    const after = splitFeed(buildFeed([entry('a'), finished], [], [live]));
    expect([keys(after.history), keys(after.newest)]).toEqual([['a', 'line-8'], ['line-9']]);
  });

  it('gives a line one key while it is live and once it is saved', () => {
    const open = splitFeed(buildFeed([], [], [live])).newest;
    const saved = splitFeed(buildFeed([{ ...entry('c'), lineId: 'line-9' }], [])).newest;
    expect(keys(open)).toEqual(keys(saved));
  });

  it('keeps a change made after the newest line below it', () => {
    const { history, newest } = splitFeed(buildFeed([entry('a')], [event('x', 1)]));
    expect([keys(history), keys(newest)]).toEqual([[], ['a', 'x']]);
  });
});

it('knows when the same speaker goes on', () => {
  const said = (speaker?: string) => buildFeed([{ ...entry('a'), speaker }], [])[0]!;
  expect(continuesSpeaker(said('Speaker 1'), said('Speaker 1'))).toBe(true);
  expect(continuesSpeaker(said('Speaker 2'), said('Speaker 1'))).toBe(false);
  expect(continuesSpeaker(said(), said())).toBe(false);
  expect(continuesSpeaker(said('Speaker 1'), undefined)).toBe(false);
});
