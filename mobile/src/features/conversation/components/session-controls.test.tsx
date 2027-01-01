import { act, fireEvent, render, screen } from '@testing-library/react-native';

import { getConversationController } from '@/features/conversation/conversation-runtime';
import { conversationActions } from '@/features/conversation/model/conversation-store';
import type { ConversationPhase } from '@/features/conversation/model/conversation-machine';

import { SessionControls } from './session-controls';

jest.mock('react-native-reanimated', () => ({
  __esModule: true,
  default: { View: jest.requireActual('react-native').View },
  Easing: { out: () => undefined, cubic: undefined },
  useAnimatedStyle: () => ({}),
  useReducedMotion: () => true,
  useSharedValue: (value: unknown) => jest.requireActual('react').useRef({ value }).current,
  withTiming: (value: unknown) => value,
}));
jest.mock('@expo/vector-icons', () => ({ Ionicons: () => null }));
jest.mock('react-native-safe-area-context', () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0, left: 0, right: 0 }),
}));

const controller = getConversationController();

const renderPresent = async (phase: ConversationPhase) => {
  conversationActions.setPhase(phase);
  const onExit = jest.fn();
  await render(<SessionControls present={{ scheme: 'dark', onExit }} />);
  return { onExit };
};

afterEach(() => jest.restoreAllMocks());

describe('SessionControls in Present', () => {
  it('retries a failed start', async () => {
    const start = jest.spyOn(controller, 'start').mockResolvedValue();
    await renderPresent('failed');

    await fireEvent.press(screen.getByLabelText('conversation.retry'));

    expect(start).toHaveBeenCalled();
  });

  it('resumes when paused and shows connecting while starting', async () => {
    const resume = jest.spyOn(controller, 'resume').mockResolvedValue();
    await renderPresent('paused');
    await fireEvent.press(screen.getByLabelText('conversation.resume'));
    expect(resume).toHaveBeenCalled();

    await renderPresent('starting');
    expect(screen.getByLabelText('conversation.connecting')).toBeDisabled();
  });

  it('shows Exit in place of the languages', async () => {
    const { onExit } = await renderPresent('recording');
    await fireEvent.press(screen.getByLabelText('present.exit'));
    expect(onExit).toHaveBeenCalled();
    expect(screen.queryByLabelText('conversation.languages')).toBeNull();
  });
});

describe('SessionControls for a guest', () => {
  it('has their own microphone in the middle, and no pause', async () => {
    const on = jest.spyOn(controller, 'turnMicrophoneOn').mockResolvedValue();
    const off = jest.spyOn(controller, 'turnMicrophoneOff').mockReturnValue();
    conversationActions.setPhase('recording');
    conversationActions.setGuest(true);
    conversationActions.setReading(true);
    const { rerender } = await render(<SessionControls />);
    await fireEvent.press(screen.getByLabelText('conversation.turnMicrophoneOn'));
    expect(on).toHaveBeenCalled();

    conversationActions.setReading(false);
    await rerender(<SessionControls />);
    await fireEvent.press(screen.getByLabelText('conversation.turnMicrophoneOff'));
    expect(off).toHaveBeenCalled();
    expect(screen.queryByLabelText('conversation.pause')).toBeNull();
    conversationActions.reset();
  });
});

describe('languages on a phone', () => {
  it('open from the controls, and say when a change is being applied', async () => {
    conversationActions.reset();
    conversationActions.setPhase('recording');
    await render(<SessionControls />);
    await fireEvent.press(screen.getByLabelText('conversation.languages'));
    expect(screen.getByText('home.languagesHint')).toBeTruthy();
    expect(screen.queryByText('home.add')).toBeNull();
    await act(() => conversationActions.setApplyingLanguages(true));
    expect(screen.getByLabelText('conversation.applying')).toBeTruthy();
  });
});
