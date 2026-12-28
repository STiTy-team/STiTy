import { memo } from 'react';
import { useTranslation } from 'react-i18next';
import { Pressable, Text } from 'react-native';
import Animated from 'react-native-reanimated';

import { useEntrance, type ItemEntrance } from '@/features/conversation/hooks/use-entrance';
import { makeStyles, radius, spacing, typography } from '@/theme';

import { LineHeader } from './line-header';

type Props = {
  language: string;
  text: string;
  translation: string;
  committedTranslation?: string;
  unclear?: boolean;
  /** The server's label; `speakerName` is what the user calls them, `speakerNumber` what shows. */
  speaker?: string;
  speakerNumber?: number;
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
  speakerNumber,
  speakerName,
  mine,
  speakerKnown,
  entrance,
  onNameSpeaker,
  onPinTerm,
}: Props) {
  const { t } = useTranslation();
  const styles = useStyles();
  const live = entrance === 'partial';

  const animated = useEntrance(entrance);

  const hasLiveTranslation = live && Boolean(committedTranslation || translation);
  const liveCombinedTranslation = [committedTranslation, translation].filter(Boolean).join(' ');
  const headline = mine ? text : liveCombinedTranslation || text;
  const secondary = mine ? liveCombinedTranslation : liveCombinedTranslation ? text : '';
  const me = mine && speakerKnown && !speaker;

  return (
    <Animated.View style={[styles.item, me && styles.mine, animated]}>
      <LineHeader
        language={language}
        live={live}
        unclear={unclear}
        speaker={speaker}
        speakerNumber={speakerNumber}
        speakerName={speakerName}
        me={me}
        onNameSpeaker={onNameSpeaker}
      />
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
  translation: { ...typography.translation, color: colors.text },
  spoken: { ...typography.bodyStrong, color: colors.text },
  live: { color: colors.textTertiary },
  unclear: { color: colors.textTertiary, fontStyle: 'italic' },
  ellipsis: { color: colors.textTertiary },
  secondary: { ...typography.caption, color: colors.textTertiary, marginTop: spacing.xs },
}));
