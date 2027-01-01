import { Fragment, useCallback, useMemo, useState } from 'react';
import { Text, View } from 'react-native';

import { useLineLayout } from '@/features/conversation/hooks/use-line-layout';
import { useNameSpeaker } from '@/features/conversation/hooks/use-name-speaker';
import {
  useLanguageSettings,
  useReaderTranslation,
  useTableColumns,
} from '@/features/conversation/hooks/use-table-settings';
import {
  selectCanSetContext,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import {
  buildFeed,
  continuesSpeaker,
  splitFeed,
  type FeedItem,
} from '@/features/conversation/model/feed';
import { languageName } from '@/features/conversation/language-name';
import { tableLanguages } from '@/features/conversation/model/table-line';
import { speakerNameOf } from '@/features/conversation/model/transcript';
import { makeStyles, spacing, typography } from '@/theme';

import { AddTermSheet } from './add-term-sheet';
import { FeedEventRow } from './feed-event';
import { LiveSpace } from './live-space';
import { LiveTableItem, TableItem } from './table-item';
import { TalkList } from './talk-list';
import { LiveTranscriptItem, TranscriptItem } from './transcript-item';

/** Every line so far. `table` gives both languages the same size and a fixed place. */
export const TranscriptFeed = ({ table = false }: { table?: boolean }) => {
  const styles = useStyles();
  const entries = useConversationStore((state) => state.entries);
  const events = useConversationStore((state) => state.events);
  const closingLines = useConversationStore((state) => state.closingLines);
  const partial = useConversationStore((state) => state.partial);
  const settings = useLanguageSettings();
  const columns = useTableColumns();
  const { liveHeight, margin } = useLineLayout();
  const speakerNames = useConversationStore((state) => state.speakerNames);
  const canPin = useConversationStore(selectCanSetContext);
  const nameSpeaker = useNameSpeaker();
  const [pinning, setPinning] = useState({ open: false, text: '' });
  const pinTerm = useCallback((text: string) => setPinning({ open: true, text }), []);

  const { history, newest } = useMemo(
    () => splitFeed(buildFeed(entries, events, partial ? [...closingLines, partial] : [])),
    [entries, events, closingLines, partial],
  );

  const renderItem = (item: FeedItem, previous: FeedItem | undefined, isNewest = false) => {
    if (item.kind === 'event') return <FeedEventRow event={item.event} />;
    if (item.kind === 'live') {
      return table ? (
        <LiveTableItem partial={item.line} />
      ) : (
        <LiveTranscriptItem line={item.line} />
      );
    }
    const { entry } = item;
    const shared = {
      entry,
      speakerName: speakerNameOf(entry, speakerNames),
      onNameSpeaker: entry.formerSpeaker ? undefined : nameSpeaker,
      onPinTerm: canPin ? pinTerm : undefined,
    };
    return table ? (
      <TableItem {...shared} />
    ) : (
      <TranscriptItem
        {...shared}
        sameSpeaker={continuesSpeaker(item, previous)}
        newest={isNewest}
      />
    );
  };

  return (
    <>
      {table && columns && (
        <View style={styles.headings}>
          {tableLanguages(settings).map((language) => (
            <ColumnHeading key={language} language={language} />
          ))}
        </View>
      )}
      <TalkList
        history={history}
        renderItem={renderItem}
        liveHeight={liveHeight}
        lineCount={entries.length}
      >
        {newest.map((item, index) => (
          <Fragment key={item.key}>
            {renderItem(item, newest[index - 1] ?? history[history.length - 1], true)}
          </Fragment>
        ))}
        <View style={[styles.space, !table && { marginLeft: spacing.lg + margin }]}>
          <LiveSpace hasLine={newest.length > 0} />
        </View>
      </TalkList>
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
  space: { marginHorizontal: spacing.lg },
  heading: { ...typography.label, flex: 1, color: colors.textSecondary },
}));
