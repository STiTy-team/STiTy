import { router } from 'expo-router';

import { getApi } from '@/api';

import {
  getConversationController,
  joinConversation,
  openConversation,
} from './conversation-runtime';
import { conversationActions } from './model/conversation-store';

jest.mock('expo-router', () => ({ router: { push: jest.fn() } }));

describe('joinConversation', () => {
  beforeEach(() => {
    conversationActions.setPhase('idle');
    jest.mocked(router.push).mockClear();
    jest.spyOn(getConversationController(), 'prepareMicrophone').mockReturnValue();
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('opens nothing when the server has no such room', async () => {
    jest.spyOn(getApi().live, 'isRoomOpen').mockResolvedValue(false);
    const start = jest.spyOn(getConversationController(), 'start');

    await expect(joinConversation('ABC234')).resolves.toBe('roomNotFound');

    expect(start).not.toHaveBeenCalled();
    expect(router.push).not.toHaveBeenCalled();
  });

  it('opens nothing when the server cannot be reached', async () => {
    jest.spyOn(getApi().live, 'isRoomOpen').mockRejectedValue(new Error('offline'));

    await expect(joinConversation('ABC234')).resolves.toBe('serverUnreachable');

    expect(router.push).not.toHaveBeenCalled();
  });

  it('joins an open room', async () => {
    jest.spyOn(getApi().live, 'isRoomOpen').mockResolvedValue(true);
    const start = jest
      .spyOn(getConversationController(), 'start')
      .mockImplementation(async () => conversationActions.setPhase('starting'));

    await expect(joinConversation('ABC234')).resolves.toBeNull();

    expect(start).toHaveBeenCalledWith({
      demo: false,
      room: { code: 'ABC234', joining: true, shared: true },
      reading: false,
    });
    expect(router.push).toHaveBeenCalledWith('/conversation');
  });

  it('starts the microphone in the press to speak, never to read, and stops it when refused', async () => {
    jest.spyOn(getApi().live, 'isRoomOpen').mockResolvedValue(false);
    const prepare = jest.mocked(getConversationController().prepareMicrophone);
    const release = jest.spyOn(getConversationController(), 'releaseMicrophone').mockReturnValue();

    await joinConversation('ABC234', { reading: true });
    expect(prepare).not.toHaveBeenCalled();

    const joining = joinConversation('ABC234');
    expect(prepare).toHaveBeenCalledTimes(1);
    await joining;
    expect(release).toHaveBeenCalled();
  });
});

describe('openConversation', () => {
  beforeEach(() => {
    conversationActions.setPhase('idle');
    jest.mocked(router.push).mockClear();
  });

  it('opens one screen and starts once when Start is tapped twice', () => {
    const start = jest
      .spyOn(getConversationController(), 'start')
      .mockImplementation(async () => conversationActions.setPhase('starting'));

    openConversation();
    openConversation();

    expect(start).toHaveBeenCalledTimes(1);
    expect(router.push).toHaveBeenCalledTimes(1);
    expect(router.push).toHaveBeenCalledWith('/conversation');
  });

  it('opens nothing while a conversation is running', () => {
    conversationActions.setPhase('recording');
    openConversation({ demo: true });
    expect(router.push).not.toHaveBeenCalled();
  });
});
