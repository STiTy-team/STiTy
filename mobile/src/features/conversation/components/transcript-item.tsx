import { memo, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { Text, View } from 'react-native';
import Animated, {
  Easing,
  useAnimatedStyle,
  useSharedValue,
  withTiming,
} from 'react-native-reanimated';

import { languageName } from '@/features/conversation/language-name';
import { makeStyles, radius, spacing, typography } from '@/theme';
import { APPEAR_MS, APPEAR_OFFSET } from './transcript-item.constants';

/**
 * - appear: a new final slides up and fades in.
 * - firm: a final that replaces the partial in place; it is already on screen.
 * - partial: a live sentence that is still being transcribed.
 */
export type ItemEntrance = 'appear' | 'firm' | 'partial';

type Props = {
  language: string;
  text: string;
  translation: string;
  committedTranslation?: string;
  unclear?: boolean;
  speaker?: string;
  mine: boolean;
  /** False in a room: its mics are mixed, so my language doesn't mean I said it. */
  speakerKnown: boolean;
  entrance: ItemEntrance;
};

/**
 * Someone else's sentence leads with the translation, since that is what this phone's owner
 * reads. My own sentence leads with what I said, so I can check it was heard right.
 */
export const TranscriptItem = memo(function TranscriptItem({
  language,
  text,
  translation,
  committedTranslation,
  unclear,
  speaker,
  mine,
  speakerKnown,
  entrance,
}: Props) {
  const { t } = useTranslation();
  const styles = useStyles();
  const live = entrance === 'partial';

  const opacity = useSharedValue(entrance === 'firm' ? 1 : 0);
  const offset = useSharedValue(entrance === 'firm' ? 0 : APPEAR_OFFSET);
  useEffect(() => {
    const config = { duration: APPEAR_MS, easing: Easing.out(Easing.cubic) };
    opacity.value = withTiming(1, config);
    offset.value = withTiming(0, config);
  }, [opacity, offset]);
  const animated = useAnimatedStyle(() => ({
    opacity: opacity.value,
    transform: [{ translateY: offset.value }],
  }));

  const hasLiveTranslation = live && Boolean(committedTranslation || translation);
  const liveCombinedTranslation = [committedTranslation, translation].filter(Boolean).join(' ');
  const headline = mine ? text : liveCombinedTranslation || text;
  const secondary = mine ? liveCombinedTranslation : liveCombinedTranslation ? text : '';
  const code = language.toUpperCase();
  const me = mine && speakerKnown && !speaker;
  const speakerBadge = speaker ? speaker.replace(/^Speaker\s+/i, 'S').slice(0, 3).toUpperCase() : '';

  return (
    <Animated.View style={[styles.item, me && styles.mine, animated]}>
      <View style={styles.who}>
        <View style={[styles.avatar, me && styles.avatarMine]}>
          <Text style={[styles.avatarText, me && styles.avatarTextMine]}>
            {me ? t('conversation.me') : speakerBadge || code}
          </Text>
        </View>
        <Text style={styles.whoText} numberOfLines={1}>
          {live
            ? t('conversation.transcribing')
            : speaker
              ? `${speaker} · ${languageName(t, language)}`
              : languageName(t, language)}
        </Text>
      </View>
      {hasLiveTranslation && !mine ? (
        <Text style={styles.translation} accessibilityLiveRegion="polite">
          {!!committedTranslation && <Text>{committedTranslation}</Text>}
          {!!committedTranslation && !!translation && ' '}
          {!!translation && <Text style={styles.live}>{translation}</Text>}
          <Text style={styles.ellipsis}> …</Text>
        </Text>
      ) : (
        <Text
          style={[
            mine ? styles.spoken : styles.translation,
            live && styles.live,
            unclear && styles.unclear,
          ]}
          accessibilityLiveRegion={live ? 'polite' : 'none'}
        >
          {headline}
          {live && <Text style={styles.ellipsis}> …</Text>}
        </Text>
      )}
      {!!secondary && (
        <Text style={[styles.secondary, unclear && styles.unclear]}>{secondary}</Text>
      )}
    </Animated.View>
  );
});

const useStyles = makeStyles((colors) => ({
  item: { marginHorizontal: spacing.lg, marginBottom: spacing.xl },
  mine: {
    marginLeft: spacing.xxxl + spacing.xs,
    backgroundColor: colors.surface,
    borderRadius: radius.card,
    paddingVertical: spacing.md,
    paddingHorizontal: 14,
  },
  who: { flexDirection: 'row', alignItems: 'center', gap: 6, marginBottom: 6 },
  avatar: {
    minWidth: 22,
    height: 22,
    borderRadius: 11,
    paddingHorizontal: 4,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: colors.surfaceStrong,
  },
  avatarMine: { backgroundColor: colors.accent },
  avatarText: { ...typography.badge, fontSize: 9, color: colors.textSecondary },
  avatarTextMine: { color: colors.onAccent },
  whoText: { ...typography.small, color: colors.textTertiary, flexShrink: 1 },
  translation: { ...typography.translation, color: colors.text },
  spoken: { ...typography.bodyStrong, color: colors.text },
  live: { color: colors.textTertiary },
  unclear: { color: colors.textTertiary, fontStyle: 'italic' },
  ellipsis: { color: colors.textTertiary },
  secondary: { ...typography.caption, color: colors.textTertiary, marginTop: spacing.xs },
}));
