import { act, fireEvent, render, screen } from '@testing-library/react-native';

import type { ConversationPhase } from '@/features/conversation/model/conversation-machine';
import {
  conversationActions,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';

import { LiveSpace } from './live-space';

const mockTryAgain = jest.fn();
const mockStart = jest.fn();
jest.mock('@/features/conversation/conversation-runtime', () => ({
  getConversationController: () => ({ start: mockStart, tryAgain: mockTryAgain }),
}));
jest.mock('react-native-reanimated', () => ({
  __esModule: true,
  default: { View: jest.requireActual('react-native').View },
  useAnimatedStyle: () => ({}),
  useReducedMotion: () => true,
  useSharedValue: (value: unknown) => jest.requireActual('react').useRef({ value }).current,
}));
jest.mock('@expo/vector-icons', () => ({ Ionicons: () => null }));

const enter = (phase: ConversationPhase) => act(() => conversationActions.setPhase(phase));

beforeEach(() => {
  jest.useFakeTimers();
  conversationActions.reset();
  conversationActions.setPhase('idle');
});
afterEach(() => jest.useRealTimers());

it('asks for speech only once the microphone is heard, and never after a failure', async () => {
  await render(<LiveSpace />);
  const invited = () => screen.queryByText('conversation.emptyTitle') !== null;

  await enter('starting');
  expect(invited()).toBe(false);
  expect(screen.getByText('conversation.connectingServer')).toBeTruthy();

  await act(() => conversationActions.setReady({ server: true }));
  expect(screen.getByText('conversation.serverConnected')).toBeTruthy();
  expect(screen.getByText('conversation.startingMicrophone')).toBeTruthy();

  await enter('recording');
  expect(invited()).toBe(false);
  await act(() => conversationActions.setReady({ microphone: true }));
  expect(invited()).toBe(true);

  await act(() => conversationActions.markSpeechPending());
  expect(invited()).toBe(false);
  expect(screen.getByText('conversation.hearing')).toBeTruthy();

  await act(() => useConversationStore.setState({ phase: 'failed', speechPending: false }));
  expect(invited()).toBe(false);
});

it('says when the server is slow to answer, and lets the reader try again', async () => {
  await enter('starting');
  await render(<LiveSpace />);
  expect(screen.queryByText('conversation.serverSlow')).toBeNull();
  await act(() => jest.advanceTimersByTime(5_000));
  expect(screen.getByText('conversation.serverSlow')).toBeTruthy();
  await fireEvent.press(screen.getByText('conversation.retry'));
  expect(mockTryAgain).toHaveBeenCalledTimes(1);

  expect(screen.queryByText('conversation.serverSlow')).toBeNull();
  await act(() => jest.advanceTimersByTime(5_000));
  expect(screen.getByText('conversation.serverSlow')).toBeTruthy();
});

it('offers to start again after a failure', async () => {
  await enter('starting');
  await enter('failed');
  await render(<LiveSpace />);
  await fireEvent.press(screen.getByText('conversation.retry'));
  expect(mockStart).toHaveBeenCalledTimes(1);
});
