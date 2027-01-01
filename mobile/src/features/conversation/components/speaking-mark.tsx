import { Ionicons } from '@expo/vector-icons';
import type { TFunction } from 'i18next';
import { useTranslation } from 'react-i18next';
import { Text, View } from 'react-native';

import { useConversationStore } from '@/features/conversation/model/conversation-store';
import { makeStyles, spacing, typography, useColors } from '@/theme';

type Props = { line?: string; showLabel?: boolean; t?: TFunction };

export const SpeakingMark = ({ line, showLabel = false, t: readerT }: Props) => {
  const { t: appT } = useTranslation();
  const t = readerT ?? appT;
  const styles = useStyles();
  const colors = useColors();
  const speaking = useConversationStore(
    ({ speakingLines }) => line !== undefined && speakingLines.includes(line),
  );
  if (!speaking) return null;
  return (
    <View style={styles.mark} accessible accessibilityLabel={t('conversation.speaking')}>
      <Ionicons name="volume-high" size={16} color={colors.accent} />
      {showLabel && <Text style={styles.label}>{t('conversation.speaking')}</Text>}
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  mark: { flexDirection: 'row', alignItems: 'center', gap: spacing.xs },
  label: { ...typography.small, color: colors.accent },
}));
