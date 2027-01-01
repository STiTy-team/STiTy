import { act, render, screen } from '@testing-library/react-native';

import { conversationActions } from '@/features/conversation/model/conversation-store';

import { StatusStrip } from './status-strip';

jest.mock('@expo/vector-icons', () => ({ Ionicons: () => null }));

beforeEach(() => conversationActions.reset());

it('shows one thing at a time, and the lost connection only until it is back', async () => {
  conversationActions.setPhase('recording');
  await render(<StatusStrip />);
  expect(screen.toJSON()).toBeNull();

  await act(() => conversationActions.setPhase('reconnecting'));
  expect(screen.getByText('conversation.connectionLost')).toBeTruthy();
  expect(screen.getByText('conversation.connectionLostDetail')).toBeTruthy();

  await act(() => conversationActions.setPhase('recording'));
  expect(screen.toJSON()).toBeNull();

  await act(() => conversationActions.fail('serverUnreachable'));
  expect(screen.getByText('errors.serverUnreachable')).toBeTruthy();
});
