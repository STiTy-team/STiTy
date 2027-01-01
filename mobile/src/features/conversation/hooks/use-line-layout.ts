import { useWindowDimensions, type TextStyle } from 'react-native';

import { typography } from '@/theme';

const WIDE_MIN_WIDTH = 1_000;

export const TALK_MAX_WIDTH = 820;

export type LineLayout = {
  wide: boolean;
  reader: TextStyle & { lineHeight: number };
  other: TextStyle;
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

export const useLineLayout = (): LineLayout =>
  useWindowDimensions().width >= WIDE_MIN_WIDTH ? WIDE : PHONE;
