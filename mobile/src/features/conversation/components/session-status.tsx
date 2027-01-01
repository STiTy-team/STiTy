import { useTranslation } from 'react-i18next';
import { Text, View } from 'react-native';

import { formatElapsed, useElapsedSeconds } from '@/features/conversation/hooks/use-elapsed';
import { isConnecting } from '@/features/conversation/model/conversation-machine';
import {
  selectMicOff,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { makeStyles, typography } from '@/theme';

/**
 * "● Listening 04:12 · Saving", "Paused 04:40", "Connecting…" or "Reconnecting…", with the red dot only while
 * recording and "Saving" while the server writes a record.
 */
export const SessionStatusLine = ({ prefix }: { prefix?: string }) => {
  const { t } = useTranslation();
  const styles = useStyles();
  const phase = useConversationStore((state) => state.phase);
  const demo = useConversationStore((state) => state.demo);
  const saving = useConversationStore((state) => state.conversationId !== null);
  const micOff = useConversationStore(selectMicOff);
  const reading = useConversationStore((state) => state.reading);
  const people = useConversationStore((state) => state.roster?.participants.length ?? 0);
  const seconds = useElapsedSeconds();

  if (phase === 'reconnecting') {
    return <Text style={styles.text}>{t('conversation.reconnecting')}</Text>;
  }
  if (isConnecting(phase)) return <Text style={styles.text}>{t('conversation.connecting')}</Text>;
  if (phase !== 'recording' && phase !== 'paused') return null;

  const recording = phase === 'recording';
  return (
    <View style={styles.row}>
      {recording && !micOff && !reading && <View style={styles.dot} />}
      <Text style={styles.text} numberOfLines={1}>
        {prefix ??
          (demo
            ? t('conversation.demo')
            : t(
                !recording
                  ? 'conversation.paused'
                  : reading
                    ? 'conversation.reading'
                    : micOff
                      ? 'conversation.micOff'
                      : 'conversation.listening',
              ))}{' '}
        <Text style={styles.time}>{formatElapsed(seconds)}</Text>
        {saving && <Text style={styles.saving}> · {t('conversation.saving')}</Text>}
        {people > 1 && (
          <Text style={styles.saving}> · {t('conversation.roomPeople', { count: people })}</Text>
        )}
      </Text>
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  row: { flexDirection: 'row', alignItems: 'center', gap: 5 },
  dot: { width: 6, height: 6, borderRadius: 3, backgroundColor: colors.recording },
  text: { ...typography.small, color: colors.textTertiary },
  time: { fontVariant: ['tabular-nums'] },
  saving: { color: colors.accent },
}));
