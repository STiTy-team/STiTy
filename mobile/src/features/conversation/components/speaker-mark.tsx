import { useTranslation } from 'react-i18next';
import { Pressable, Text, View } from 'react-native';

import { languageName } from '@/features/conversation/language-name';
import { speakerBadge, speakerLabel } from '@/features/conversation/speaker-label';
import { makeStyles, spacing, typography, useColors } from '@/theme';

type Props = {
  language: string;
  speaker?: string;
  number?: number;
  name?: string;
  showName: boolean;
  /** In a room, said into this phone. */
  mine?: boolean;
  onNameSpeaker?: (speaker: string) => void;
};

export const SpeakerMark = ({
  language,
  speaker,
  number,
  name,
  showName,
  mine = false,
  onNameSpeaker,
}: Props) => {
  const { t } = useTranslation();
  const styles = useStyles();
  const { speakers } = useColors();
  const tint = number ? speakers[(number - 1) % speakers.length] : undefined;
  const label =
    mine && !name ? t('conversation.me') : speaker && speakerLabel(t, speaker, { name, number });
  const naming = Boolean(speaker && onNameSpeaker);

  return (
    <Pressable
      style={styles.mark}
      disabled={!naming}
      onPress={() => {
        if (speaker) onNameSpeaker?.(speaker);
      }}
      hitSlop={10}
      accessibilityRole={naming ? 'button' : 'text'}
      accessibilityLabel={[label, languageName(t, language)].filter(Boolean).join(' · ')}
      accessibilityHint={naming ? t('conversation.nameSpeaker') : undefined}
    >
      <View style={[styles.badge, tint && { backgroundColor: tint.background }]}>
        <Text style={[styles.badgeText, tint && { color: tint.text }]}>
          {mine && !name
            ? t('conversation.me')
            : speaker
              ? speakerBadge(speaker, { name, number })
              : language.toUpperCase()}
        </Text>
      </View>
      {showName && !!label && (
        <Text style={styles.name} numberOfLines={2}>
          {label}
        </Text>
      )}
    </Pressable>
  );
};

const useStyles = makeStyles((colors) => ({
  mark: { flexDirection: 'row', alignItems: 'center', gap: spacing.sm, paddingTop: spacing.xs },
  badge: {
    minWidth: 24,
    height: 24,
    borderRadius: 12,
    paddingHorizontal: spacing.xs,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: colors.surfaceStrong,
  },
  badgeText: { ...typography.badge, color: colors.textSecondary },
  name: {
    ...typography.small,
    color: colors.textSecondary,
    flexShrink: 1,
    paddingRight: spacing.sm,
  },
}));
