import { Ionicons } from '@expo/vector-icons';
import type { TFunction } from 'i18next';
import { useTranslation } from 'react-i18next';
import { Pressable, Text, View } from 'react-native';

import { makeStyles, radius, spacing, typography, useColors } from '@/theme';

type Props = { newLines: number; onPress: () => void; t?: TFunction };

export const ReturnButton = ({ newLines, onPress, t: readerT }: Props) => {
  const { t: appT } = useTranslation();
  const t = readerT ?? appT;
  const styles = useStyles();
  const colors = useColors();
  return (
    <View style={styles.place} pointerEvents="box-none">
      <Pressable
        onPress={onPress}
        accessibilityRole="button"
        style={({ pressed }) => [styles.button, pressed && styles.pressed]}
      >
        <Text style={styles.label}>
          {newLines === 0
            ? t('conversation.backToLive')
            : t(newLines === 1 ? 'conversation.newSentence' : 'conversation.newSentences', {
                count: newLines,
              })}
        </Text>
        <Ionicons name="arrow-down" size={16} color={colors.onAccent} />
      </Pressable>
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  place: {
    position: 'absolute',
    bottom: spacing.md,
    left: 0,
    right: 0,
    alignItems: 'center',
  },
  button: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
    minHeight: 44,
    paddingHorizontal: spacing.lg,
    borderRadius: radius.pill,
    backgroundColor: colors.accent,
  },
  pressed: { opacity: 0.85 },
  label: { ...typography.label, color: colors.onAccent },
}));
