import { Ionicons } from '@expo/vector-icons';
import type { TFunction } from 'i18next';
import { useTranslation } from 'react-i18next';
import { Pressable, Text, View } from 'react-native';

import { languageName } from '@/features/conversation/language-name';
import { speakerBadge, speakerLabel } from '@/features/conversation/speaker-label';
import { makeStyles, spacing, typography, useColors } from '@/theme';

import { SpeakingMark } from './speaking-mark';

type Props = {
  line?: string;
  language: string;
  live: boolean;
  unclear?: boolean;
  /** The server's label; `speakerName` is what the user calls them, `speakerNumber` what shows. */
  speaker?: string;
  speakerNumber?: number;
  speakerName?: string;
  /** The line is this phone's owner's. */
  me?: boolean;
  onNameSpeaker?: (speaker: string) => void;
  /** The words of another language, for a reader who doesn't share this phone's. */
  t?: TFunction;
};

/** Who said a line, in what language, and whether it may be misheard. */
export const LineHeader = ({
  line,
  language,
  live,
  unclear,
  speaker,
  speakerNumber: number,
  speakerName: name,
  me = false,
  onNameSpeaker,
  t: readerT,
}: Props) => {
  const { t: appT } = useTranslation();
  const t = readerT ?? appT;
  const styles = useStyles();
  const colors = useColors();
  const badge = speaker ? speakerBadge(speaker, { name, number }) : language.toUpperCase();
  const label = speaker && speakerLabel(t, speaker, { name, number });
  const whoText = [label, languageName(t, language)].filter(Boolean).join(' · ');

  return (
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
        {speaker && !name && onNameSpeaker && (
          <Ionicons name="pencil" size={11} color={colors.textTertiary} />
        )}
      </Pressable>
      <SpeakingMark line={line} showLabel t={t} />
      {unclear && <Text style={styles.unclearLabel}>{t('conversation.unclear')}</Text>}
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  who: { flexDirection: 'row', alignItems: 'center', gap: 6, marginBottom: 6 },
  whoChip: { flexDirection: 'row', alignItems: 'center', gap: 6, flexShrink: 1 },
  avatar: {
    minWidth: 22,
    height: 22,
    borderRadius: 11,
    paddingHorizontal: spacing.xs,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: colors.surfaceStrong,
  },
  avatarMine: { backgroundColor: colors.accent },
  avatarText: { ...typography.badge, fontSize: 9, color: colors.textSecondary },
  avatarTextMine: { color: colors.onAccent },
  whoText: { ...typography.small, color: colors.textTertiary, flexShrink: 1 },
  unclearLabel: { ...typography.small, color: colors.warning },
}));
