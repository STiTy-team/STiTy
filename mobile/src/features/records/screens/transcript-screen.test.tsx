import { fireEvent, render, screen } from '@testing-library/react-native';
import { Share } from 'react-native';

import type { TranscriptDocument } from '@/domain/records';

import { TranscriptScreen } from './transcript-screen';

const mockGet = jest.fn();
jest.mock('@/api', () => ({
  getApi: () => ({ conversations: { get: mockGet } }),
  apiErrorKind: () => 'server',
}));
jest.mock('@/components/bottom-sheet', () => ({
  BottomSheet: ({ visible, children }: { visible: boolean; children: unknown }) =>
    visible ? children : null,
}));
jest.mock('expo-router', () => ({ useLocalSearchParams: () => ({ id: 'r' }) }));
jest.mock('@/components/go-back', () => ({ goBack: jest.fn() }));
jest.mock('expo-clipboard', () => ({ setStringAsync: jest.fn() }));
jest.mock('react-i18next', () => {
  const t = (key: string, values?: { number?: number }) =>
    values?.number ? `${key} ${values.number}` : key;
  return { useTranslation: () => ({ t, i18n: { language: 'en' } }) };
});
jest.mock('@expo/vector-icons', () => ({ Ionicons: () => null }));
jest.mock('react-native-safe-area-context', () => ({
  SafeAreaView: jest.requireActual('react-native').View,
  useSafeAreaInsets: () => ({ top: 0, bottom: 0, left: 0, right: 0 }),
}));

const speaker = (number: number, name?: string) => ({
  id: `Speaker ${number}`,
  label: `Speaker ${number}`,
  language: 'ko',
  isMe: false,
  ...(name && { name }),
});

const record = (...speakers: TranscriptDocument['speakers']): TranscriptDocument => ({
  id: 'r',
  title: 'Lease',
  startedAt: '2026-12-27T09:00:00Z',
  endedAt: '2026-12-27T09:05:00Z',
  languages: ['ko', 'en'],
  myLanguage: 'ko',
  speakers,
  paragraphs: speakers.map(({ id }, index) => ({
    id: `p${index}`,
    speakerId: id,
    startMs: index * 60_000,
    endMs: index * 60_000 + 1_000,
    language: 'ko',
    original: `문장 ${index}`,
    translation: '',
  })),
  summary: { status: 'ready', actionItems: [{ text: 'Send it', owner: 'Speaker 1' }] },
});

const shareText = async () => {
  const share = jest
    .spyOn(Share, 'share')
    .mockResolvedValue({ action: 'sharedAction', activityType: undefined });
  await fireEvent.press(screen.getByLabelText('viewer.more'));
  await fireEvent.press(screen.getByText('viewer.share'));
  return (share.mock.calls[0]![0] as { message: string }).message;
};

afterEach(() => jest.restoreAllMocks());

it('shows names on lines, action items and shared text; one name can cover two labels', async () => {
  mockGet.mockResolvedValue(record(speaker(1, 'Minji'), speaker(2), speaker(3, 'Minji')));
  await render(<TranscriptScreen />);
  expect(await screen.findByText('Minji · 00:00')).toBeTruthy();
  expect(screen.getByText('Minji · 02:00')).toBeTruthy();
  expect(screen.getByText('Send it — Minji')).toBeTruthy();
  const text = await shareText();
  expect(text).toContain('Minji · 00:00\n문장 0');
  expect(text).toContain('Minji · 02:00\n문장 2');
  expect(text).not.toMatch(/Speaker [13]/);
});

it('opens a record saved without names, with the labels it had', async () => {
  mockGet.mockResolvedValue(
    record({ ...speaker(1), isMe: true }, speaker(2), { ...speaker(3), label: 'Speaker C' }),
  );
  await render(<TranscriptScreen />);
  expect(await screen.findByText('viewer.me · 00:00')).toBeTruthy();
  expect(screen.getByText(/^conversation\.speaker.* · 01:00$/)).toBeTruthy();
  expect(screen.getByText('Speaker C · 02:00')).toBeTruthy();
  expect(screen.getByText('Send it — Speaker 1')).toBeTruthy();
});

it('numbers speakers as the live screen did, also in action items and shared text', async () => {
  const saved = record(speaker(3), speaker(1), { ...speaker(5), label: 'Speaker C' });
  mockGet.mockResolvedValue(saved);
  await render(<TranscriptScreen />);
  expect(await screen.findByText('conversation.speaker 1 · 00:00')).toBeTruthy();
  expect(screen.getByText('conversation.speaker 2 · 01:00')).toBeTruthy();
  expect(screen.getByText('Speaker C · 02:00')).toBeTruthy();
  expect(screen.getByText('Send it — conversation.speaker 2')).toBeTruthy();
  expect(await shareText()).toContain('conversation.speaker 1 · 00:00\n문장 0');
  expect(saved.speakers[0]?.label).toBe('Speaker 3');
});
