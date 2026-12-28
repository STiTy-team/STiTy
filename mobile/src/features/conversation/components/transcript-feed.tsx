import { useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { FlatList, Text, View, type ListRenderItem } from 'react-native';

import { useNameSpeaker } from '@/features/conversation/hooks/use-name-speaker';
import {
  useLanguageSettings,
  useReaderTranslation,
  useTableColumns,
} from '@/features/conversation/hooks/use-table-settings';
import { useTypewriter } from '@/features/conversation/hooks/use-typewriter';
import {
  selectCanSetContext,
  selectInRoom,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { buildFeed, type FeedItem } from '@/features/conversation/model/feed';
import { languageName } from '@/features/conversation/language-name';
import { tableLanguages } from '@/features/conversation/model/table-line';
import { speakerNameOf } from '@/features/conversation/model/transcript';
import { makeStyles, spacing, typography } from '@/theme';

import { AddTermSheet } from './add-term-sheet';
import { FeedEventRow } from './feed-event';
import { LiveTableItem, TableItem } from './table-item';
import { TranscriptItem } from './transcript-item';

/** Every line so far. `table` gives both languages the same size and a fixed place. */
export const TranscriptFeed = ({ table = false }: { table?: boolean }) => {
  const { t } = useTranslation();
  const styles = useStyles();
  const listRef = useRef<FlatList<FeedItem>>(null);
  const entries = useConversationStore((state) => state.entries);
  const events = useConversationStore((state) => state.events);
  const partial = useConversationStore((state) => state.partial);
  const speechPending = useConversationStore((state) => state.speechPending);
  const settings = useLanguageSettings();
  const { myLanguage } = settings;
  const columns = useTableColumns();
  const inRoom = useConversationStore(selectInRoom);
  const speakerNames = useConversationStore((state) => state.speakerNames);
  const canPin = useConversationStore(selectCanSetContext);
  const nameSpeaker = useNameSpeaker();
  const [pinning, setPinning] = useState({ open: false, text: '' });
  const pinTerm = useCallback((text: string) => setPinning({ open: true, text }), []);
  const { shown } = useTypewriter(partial?.text ?? '');

  const items = useMemo(() => buildFeed(entries, events), [entries, events]);

  const renderItem: ListRenderItem<FeedItem> = ({ item }) =>
    item.kind === 'event' ? (
      <FeedEventRow event={item.event} />
    ) : table ? (
      <TableItem
        entry={item.entry}
        speakerName={speakerNameOf(item.entry, speakerNames)}
        entrance={item.entry.fromPartial ? 'firm' : 'appear'}
        onNameSpeaker={item.entry.formerSpeaker ? undefined : nameSpeaker}
        onPinTerm={canPin ? pinTerm : undefined}
      />
    ) : (
      <TranscriptItem
        language={item.entry.language}
        text={item.entry.text}
        translation={item.entry.translation}
        unclear={item.entry.unclear}
        speaker={item.entry.speaker}
        speakerNumber={item.entry.speakerNumber}
        speakerName={speakerNameOf(item.entry, speakerNames)}
        mine={item.entry.language === myLanguage}
        speakerKnown={!inRoom}
        entrance={item.entry.fromPartial ? 'firm' : 'appear'}
        onNameSpeaker={item.entry.formerSpeaker ? undefined : nameSpeaker}
        onPinTerm={canPin ? pinTerm : undefined}
      />
    );

  const live =
    partial && table ? (
      <LiveTableItem partial={{ ...partial, text: shown }} />
    ) : partial ? (
      <TranscriptItem
        language={partial.language}
        text={shown}
        translation={partial.translation ?? ''}
        committedTranslation={partial.committedTranslation}
        mine={partial.language === myLanguage}
        speakerKnown={!inRoom}
        entrance="partial"
      />
    ) : speechPending ? (
      <View style={styles.pending} accessibilityLabel={t('conversation.transcribing')}>
        <Text style={styles.pendingText}>…</Text>
      </View>
    ) : null;

  return (
    <>
      {table && columns && (
        <View style={styles.headings}>
          {tableLanguages(settings).map((language) => (
            <ColumnHeading key={language} language={language} />
          ))}
        </View>
      )}
      <FlatList
        ref={listRef}
        data={items}
        keyExtractor={(item) => (item.kind === 'entry' ? item.entry.id : item.event.id)}
        renderItem={renderItem}
        style={styles.list}
        contentContainerStyle={styles.content}
        onContentSizeChange={(_, height) =>
          listRef.current?.scrollToOffset({ offset: height, animated: true })
        }
        ListEmptyComponent={
          live ? undefined : (
            <View style={styles.empty}>
              <Text style={styles.emptyTitle}>{t('conversation.emptyTitle')}</Text>
              <Text style={styles.emptyHint}>{t('conversation.emptyHint')}</Text>
            </View>
          )
        }
        ListFooterComponent={live ?? undefined}
      />
      <AddTermSheet
        visible={pinning.open}
        sentence={pinning.text}
        onClose={() => setPinning(({ text }) => ({ open: false, text }))}
      />
    </>
  );
};

const ColumnHeading = ({ language }: { language: string }) => {
  const styles = useStyles();
  const t = useReaderTranslation(language);
  return (
    <Text style={styles.heading} accessibilityRole="header">
      {languageName(t, language)}
    </Text>
  );
};

const useStyles = makeStyles((colors) => ({
  headings: {
    flexDirection: 'row',
    gap: spacing.xxl,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.sm,
    borderBottomWidth: 1,
    borderBottomColor: colors.border,
  },
  heading: { ...typography.label, flex: 1, color: colors.textSecondary },
  list: { flex: 1 },
  content: { flexGrow: 1, justifyContent: 'flex-end', paddingTop: spacing.lg },
  empty: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: spacing.xxxl },
  emptyTitle: { ...typography.title, color: colors.text, textAlign: 'center' },
  emptyHint: {
    ...typography.caption,
    color: colors.textTertiary,
    textAlign: 'center',
    marginTop: spacing.xs,
  },
  pending: { marginHorizontal: spacing.lg, marginBottom: spacing.xl },
  pendingText: { ...typography.translation, color: colors.textTertiary },
}));
