import { useEffect } from 'react';
import { View } from 'react-native';
import Animated, {
  useAnimatedStyle,
  useReducedMotion,
  useSharedValue,
  withDelay,
  withRepeat,
  withTiming,
} from 'react-native-reanimated';

import { makeStyles } from '@/theme';

const DELAYS_MS = [0, 160, 320, 80];
const REST_SCALE = 0.35;

const Bar = ({ delay }: { delay: number }) => {
  const styles = useStyles();
  const reducedMotion = useReducedMotion();
  const scale = useSharedValue(REST_SCALE);
  useEffect(() => {
    scale.value = reducedMotion
      ? 0.7
      : withDelay(delay, withRepeat(withTiming(1, { duration: 420 }), -1, true));
  }, [delay, reducedMotion, scale]);
  const animated = useAnimatedStyle(() => ({ transform: [{ scaleY: scale.value }] }));
  return <Animated.View style={[styles.bar, animated]} />;
};

export const LevelBars = () => {
  const styles = useStyles();
  return (
    <View style={styles.bars}>
      {DELAYS_MS.map((delay) => (
        <Bar key={delay} delay={delay} />
      ))}
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  bars: { flexDirection: 'row', alignItems: 'center', gap: 3, height: 18 },
  bar: { width: 3, height: 18, borderRadius: 2, backgroundColor: colors.accent },
}));
