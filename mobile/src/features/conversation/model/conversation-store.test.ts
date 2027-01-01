import { conversationActions, elapsedMsOf, useConversationStore } from './conversation-store';

beforeEach(() => {
  jest.useFakeTimers({ now: 0 });
  conversationActions.reset();
});

afterEach(() => jest.useRealTimers());

describe('recording clock', () => {
  it('counts only time spent recording', () => {
    conversationActions.setPhase('recording');
    jest.advanceTimersByTime(5_000);
    conversationActions.setPhase('paused');
    jest.advanceTimersByTime(60_000);
    conversationActions.setPhase('recording');
    jest.advanceTimersByTime(2_000);
    conversationActions.setPhase('paused');

    expect(useConversationStore.getState().recordedMs).toBe(7_000);
    expect(useConversationStore.getState().recordingSince).toBeNull();
  });
});

describe('without a connection', () => {
  it('goes on counting, because the microphone stays on', () => {
    conversationActions.setPhase('recording');
    jest.advanceTimersByTime(5_000);
    conversationActions.setPhase('reconnecting');
    jest.advanceTimersByTime(3_000);
    conversationActions.setPhase('recording');
    expect(elapsedMsOf(useConversationStore.getState())).toBe(8_000);
  });
});

describe('setting changes', () => {
  it('remembers how many sentences came before each change', () => {
    conversationActions.commit('en', 'Hello', '안녕하세요');
    conversationActions.recordChange({ kind: 'outputMode', mode: 'earphone' });

    const [event] = useConversationStore.getState().events;
    expect(event).toMatchObject({ after: 1, change: { kind: 'outputMode', mode: 'earphone' } });
  });

  it('forgets changes when the conversation ends', () => {
    conversationActions.recordChange({ kind: 'muted', muted: true });
    conversationActions.reset();
    expect(useConversationStore.getState().events).toEqual([]);
  });
});

describe('speaker numbers', () => {
  const say = (speaker?: string) => conversationActions.commit('ko', '말', 'word', false, speaker);
  const shown = () => useConversationStore.getState().entries.map((entry) => entry.speakerNumber);

  beforeEach(() => conversationActions.reset());

  it('counts by first appearance and leaves the label and names as the server has them', () => {
    ['Speaker 3', undefined, 'Speaker 1', 'Speaker 3', 'Speaker C'].forEach((label) => say(label));
    conversationActions.nameSpeaker('Speaker 3', 'Minji');
    expect(shown()).toEqual([1, undefined, 2, 1, undefined]);
    const { entries, speakerNames } = useConversationStore.getState();
    expect(entries[0]?.speaker).toBe('Speaker 3');
    expect(speakerNames).toEqual({ 'Speaker 3': 'Minji' });
  });

  it('keeps a number after the first line of that speaker is folded away', () => {
    const first = say('Speaker 3');
    say('Speaker 5');
    conversationActions.removeEntry(first);
    say('Speaker 3');
    say('Speaker 7');
    expect(shown()).toEqual([2, 1, 3]);
  });

  it('goes on counting when the labels start over, as they may be other people', () => {
    say('Speaker 1');
    say('Speaker 2');
    conversationActions.restartSpeakers();
    say('Speaker 1');
    say('Speaker 1');
    expect(shown()).toEqual([1, 2, 3, 3]);
    conversationActions.reset();
    say('Speaker 4');
    expect(shown()).toEqual([1]);
  });
});
