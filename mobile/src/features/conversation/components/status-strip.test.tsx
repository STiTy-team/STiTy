import { act, render, screen } from '@testing-library/react-native';

import { joinRoom, newRoom } from '@/domain/rooms';
import { useConversationPreferences } from '@/features/conversation/model/conversation-preferences';
import { conversationActions } from '@/features/conversation/model/conversation-store';

import { StatusStrip } from './status-strip';

jest.mock('@expo/vector-icons', () => ({ Ionicons: () => null }));

beforeEach(() => {
  conversationActions.reset();
  useConversationPreferences.getState().reset();
});

it('shows one thing at a time, and the lost connection only until it is back', async () => {
  conversationActions.setRoom(joinRoom('ABC234'));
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

it('promises a translation only where the sound is kept', async () => {
  conversationActions.setRoom(newRoom());
  conversationActions.setPhase('reconnecting');
  await render(<StatusStrip />);
  expect(screen.getByText('conversation.connectionLostKept')).toBeTruthy();

  await act(() => useConversationPreferences.getState().setAddOn('holdToTalk', true));
  expect(screen.getByText('conversation.connectionLostDetail')).toBeTruthy();

  await act(() => useConversationPreferences.getState().setAddOn('holdToTalk', false));
  await act(() => conversationActions.setRoom(joinRoom('ABC234')));
  expect(screen.getByText('conversation.connectionLostDetail')).toBeTruthy();
});
