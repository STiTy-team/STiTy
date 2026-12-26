import { Ionicons } from '@expo/vector-icons';
import { memo, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { Pressable, Text, View } from 'react-native';
import Animated, {
  Easing,
  useAnimatedStyle,
  useSharedValue,
  withTiming,
} from 'react-native-reanimated';

import { languageName } from '@/features/conversation/language-name';
import { speakerBadge, speakerLabel } from '@/features/conversation/speaker-label';
import { makeStyles, radius, spacing, typography, useColors } from '@/theme';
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
  /** The server's label; `speakerName` is what the user calls them. */
  speaker?: string;
  speakerName?: string;
  mine: boolean;
  /** False in a room: its mics are mixed, so my language doesn't mean I said it. */
  speakerKnown: boolean;
  entrance: ItemEntrance;
  onNameSpeaker?: (speaker: string) => void;
  /** Long press: pick a term out of what was said. */
  onPinTerm?: (text: string) => void;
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
  speakerName,
  mine,
  speakerKnown,
  entrance,
  onNameSpeaker,
  onPinTerm,
}: Props) {
  const { t } = useTranslation();
  const styles = useStyles();
  const colors = useColors();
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
  const badge = speaker ? speakerBadge(speaker, speakerName) : code;
  const label = speaker && speakerLabel(t, speaker, speakerName ? { [speaker]: speakerName } : {});
  const whoText = [label, languageName(t, language)].filter(Boolean).join(' · ');

  return (
    <Animated.View style={[styles.item, me && styles.mine, animated]}>
      <View style={styles.who}>
        <Pressable
          style={styles.whoChip}
          disabled={!speaker || !onNameSpeaker}
          onPress={() => {
            if (speaker) onNameSpeaker?.(speaker);
          }}
          hitSlop={10}
          accessibilityRole={speaker && onNameSpeaker ? 'button' : 'text'}
          accessibilityHint={speaker && onNameSpeaker ? t('conversation.nameSpeaker') : undefined}
        >
          <View style={[styles.avatar, me && styles.avatarMine]}>
            <Text style={[styles.avatarText, me && styles.avatarTextMine]}>
              {me ? t('conversation.me') : badge}
            </Text>
          </View>
          <Text style={styles.whoText} numberOfLines={1}>
            {live ? t('conversation.transcribing') : whoText}
          </Text>
          {speaker && !speakerName && onNameSpeaker && (
            <Ionicons name="pencil" size={11} color={colors.textTertiary} />
          )}
        </Pressable>
        {unclear && <Text style={styles.unclearLabel}>{t('conversation.unclear')}</Text>}
      </View>
      <Pressable
        disabled={live || !onPinTerm}
        onLongPress={() => onPinTerm?.(text)}
        accessible={!live}
        accessibilityActions={
          live || !onPinTerm ? undefined : [{ name: 'longpress', label: t('glossary.add') }]
        }
        onAccessibilityAction={() => onPinTerm?.(text)}
      >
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
      </Pressable>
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
  whoChip: { flexDirection: 'row', alignItems: 'center', gap: 6, flexShrink: 1 },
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
  unclearLabel: { ...typography.small, color: colors.warning },
  translation: { ...typography.translation, color: colors.text },
  spoken: { ...typography.bodyStrong, color: colors.text },
  live: { color: colors.textTertiary },
  unclear: { color: colors.textTertiary, fontStyle: 'italic' },
  ellipsis: { color: colors.textTertiary },
  secondary: { ...typography.caption, color: colors.textTertiary, marginTop: spacing.xs },
}));
