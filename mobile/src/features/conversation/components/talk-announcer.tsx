import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AccessibilityInfo, Platform, StyleSheet, Text, View } from 'react-native';

import { useLanguageSettings } from '@/features/conversation/hooks/use-table-settings';
import { useConversationStore } from '@/features/conversation/model/conversation-store';
import { talkLog } from '@/features/conversation/model/talk-log';

const LINES_KEPT = 20;

export const TalkAnnouncer = () => {
  const { t } = useTranslation();
  const entries = useConversationStore((state) => state.entries);
  const phase = useConversationStore((state) => state.phase);
  const settings = useLanguageSettings();
  const [connection, setConnection] = useState<'same' | 'lost' | 'restored'>('same');
  if (phase === 'reconnecting' && connection !== 'lost') setConnection('lost');
  if (phase === 'recording' && connection === 'lost') setConnection('restored');

  const lines = useMemo(
    () =>
      talkLog(entries, settings).map(({ id, text }) => ({
        id,
        text: text ?? t('conversation.noTranslation'),
      })),
    [entries, settings, t],
  );
  const status =
    connection === 'same'
      ? ''
      : t(
          connection === 'lost' ? 'conversation.connectionLost' : 'conversation.connectionRestored',
        );

  useNativeAnnouncements(lines, status);
  if (Platform.OS !== 'web') return null;

  return (
    <View style={styles.hidden}>
      <View role="log" aria-live="polite">
        {lines.slice(-LINES_KEPT).map(({ id, text }) => (
          <Text key={id}>{text}</Text>
        ))}
      </View>
      <Text role="status" aria-live="polite">
        {status}
      </Text>
    </View>
  );
};

const useNativeAnnouncements = (lines: { id: string; text: string }[], status: string) => {
  const [alreadyThere] = useState(() => lines.map(({ id }) => id));
  const announced = useRef(new Set(alreadyThere));
  useEffect(() => {
    if (Platform.OS === 'web') return;
    for (const { id, text } of lines) {
      if (announced.current.has(id)) continue;
      announced.current.add(id);
      AccessibilityInfo.announceForAccessibility(text);
    }
  }, [lines]);
  useEffect(() => {
    if (Platform.OS !== 'web' && status) AccessibilityInfo.announceForAccessibility(status);
  }, [status]);
};

const styles = StyleSheet.create({
  hidden: { position: 'absolute', width: 1, height: 1, overflow: 'hidden' },
});
