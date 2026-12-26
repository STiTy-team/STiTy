import { AUDIO_HINT_MIN_MS, AudioHintDisplay } from './audio-hint';

beforeEach(() => jest.useFakeTimers());
afterEach(() => jest.useRealTimers());

const setup = () => {
  const show = jest.fn();
  return { show, display: new AudioHintDisplay(show) };
};

describe('AudioHintDisplay', () => {
  it('shows a hint at once and keeps it up for the minimum time', () => {
    const { show, display } = setup();
    display.receive('move_closer');
    expect(show).toHaveBeenLastCalledWith('move_closer');

    jest.advanceTimersByTime(500);
    display.receive('');
    jest.advanceTimersByTime(AUDIO_HINT_MIN_MS - 501);
    expect(show).toHaveBeenCalledTimes(1);
    jest.advanceTimersByTime(1);
    expect(show).toHaveBeenLastCalledWith('');
  });

  it('does not blink when the same hint comes back', () => {
    const { show, display } = setup();
    display.receive('audio_clipping');
    display.receive('');
    display.receive('audio_clipping');
    jest.advanceTimersByTime(AUDIO_HINT_MIN_MS * 2);
    expect(show).toHaveBeenCalledTimes(1);
  });

  it('clears at once and drops a waiting hint', () => {
    const { show, display } = setup();
    display.receive('audio_clipping');
    display.receive('move_closer');
    display.clear();
    jest.advanceTimersByTime(AUDIO_HINT_MIN_MS * 2);
    expect(show.mock.calls).toEqual([['audio_clipping'], ['']]);
  });
});
