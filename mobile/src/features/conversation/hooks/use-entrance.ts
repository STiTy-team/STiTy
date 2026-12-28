import { useEffect } from 'react';
import { Easing, useAnimatedStyle, useSharedValue, withTiming } from 'react-native-reanimated';

import {
  APPEAR_MS,
  APPEAR_OFFSET,
} from '@/features/conversation/components/transcript-item.constants';

/**
 * - appear: a new final slides up and fades in.
 * - firm: a final that replaces the partial in place; it is already on screen.
 * - partial: a live sentence that is still being transcribed.
 */
export type ItemEntrance = 'appear' | 'firm' | 'partial';

export const useEntrance = (entrance: ItemEntrance) => {
  const opacity = useSharedValue(entrance === 'firm' ? 1 : 0);
  const offset = useSharedValue(entrance === 'firm' ? 0 : APPEAR_OFFSET);
  useEffect(() => {
    const config = { duration: APPEAR_MS, easing: Easing.out(Easing.cubic) };
    opacity.value = withTiming(1, config);
    offset.value = withTiming(0, config);
  }, [opacity, offset]);
  return useAnimatedStyle(() => ({
    opacity: opacity.value,
    transform: [{ translateY: offset.value }],
  }));
};
