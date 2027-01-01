import { View } from 'react-native';

import { makeStyles } from '@/theme';

export const WaitingDots = ({ height }: { height?: number }) => {
  const styles = useStyles();
  return (
    <View style={[styles.dots, { height }]} accessibilityElementsHidden aria-hidden>
      {[0, 1, 2].map((index) => (
        <View key={index} style={styles.dot} />
      ))}
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  dots: { flexDirection: 'row', alignItems: 'center', gap: 6 },
  dot: { width: 6, height: 6, borderRadius: 3, backgroundColor: colors.textTertiary },
}));
