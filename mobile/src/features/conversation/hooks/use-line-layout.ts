import { useWindowDimensions, type TextStyle } from 'react-native';

import { useConversationPreferences } from '@/features/conversation/model/conversation-preferences';
import { typography } from '@/theme';

const WIDE_MIN_WIDTH = 1_000;
const LIVE_SHARE = 0.35;

export const TALK_MAX_WIDTH = 820;

export type LineLayout = {
  wide: boolean;
  reader: TextStyle & { lineHeight: number };
  other: TextStyle;
  table?: TextStyle & { lineHeight: number };
  margin: number;
  liveHeight: number;
};

const PHONE: LineLayout = {
  wide: false,
  reader: typography.reader,
  other: typography.other,
  margin: 38,
  liveHeight: 200,
};

const WIDE: LineLayout = {
  wide: true,
  reader: typography.readerWide,
  other: typography.otherWide,
  margin: 112,
  liveHeight: 196,
};

const PHONE_LARGER: LineLayout = {
  ...PHONE,
  reader: typography.readerLarger,
  other: typography.otherLarger,
  table: typography.readerLarger,
};

const WIDE_LARGER: LineLayout = {
  ...WIDE,
  reader: typography.readerWideLarger,
  other: typography.otherWideLarger,
  table: typography.readerWideLarger,
};

export const useWideScreen = (): boolean => useWindowDimensions().width >= WIDE_MIN_WIDTH;

const layoutFor = (wide: boolean, larger: boolean): LineLayout => {
  if (larger) return wide ? WIDE_LARGER : PHONE_LARGER;
  return wide ? WIDE : PHONE;
};

/** On a low window, as a phone on its side, the live space shrinks so the newest line fits. */
export const useLineLayout = (): LineLayout => {
  const { height } = useWindowDimensions();
  const larger = useConversationPreferences((state) => state.largerText);
  const layout = layoutFor(useWideScreen(), larger);
  return { ...layout, liveHeight: Math.min(layout.liveHeight, Math.round(height * LIVE_SHARE)) };
};
