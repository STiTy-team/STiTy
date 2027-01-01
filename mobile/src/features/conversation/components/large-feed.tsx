import { useTranslation } from 'react-i18next';
import { ScrollView, Text, View } from 'react-native';

import { languageName } from '@/features/conversation/language-name';
import {
  useLanguageSettings,
  useTableColumns,
} from '@/features/conversation/hooks/use-table-settings';
import {
  selectInRoom,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import {
  entryTableLine,
  partialTableLine,
  readerLine,
} from '@/features/conversation/model/table-line';
import { speakerNameOf } from '@/features/conversation/model/transcript';
import { speakerLabel } from '@/features/conversation/speaker-label';
import { makeStyles, spacing, typography } from '@/theme';

import { LiveSpace } from './live-space';
import { SpeakingMark } from './speaking-mark';
import { CellText, TableCells } from './table-cells';

/**
 * One sentence at a time, as large as the screen allows, for when the phone is held up between
 * two people in a loud place. The live partial takes over while someone is speaking. `table` shows
 * both languages at that size.
 */
export const LargeFeed = ({ table = false }: { table?: boolean }) => {
  const { t } = useTranslation();
  const styles = useStyles();
  const last = useConversationStore((state) => state.entries[state.entries.length - 1]);
  const partial = useConversationStore((state) => state.partial);
  const settings = useLanguageSettings();
  const { myLanguage } = settings;
  const columns = useTableColumns();
  const speakerNames = useConversationStore((state) => state.speakerNames);
  const inRoom = useConversationStore(selectInRoom);

  if (partial && table) {
    return (
      <ScrollView contentContainerStyle={styles.stage}>
        <Text style={styles.who}>{t('conversation.transcribing')}</Text>
        <TableCells
          line={partialTableLine(partial, settings)}
          columns={columns}
          tagged
          live
          size={typography.display}
        />
      </ScrollView>
    );
  }

  if (partial) {
    const { large, small } = readerLine(partialTableLine(partial, settings), myLanguage);
    return (
      <ScrollView contentContainerStyle={styles.stage}>
        <Text style={styles.who}>{t('conversation.transcribing')}</Text>
        <CellText {...large} live size={typography.display} />
        {small && <CellText {...small} live size={styles.secondary} />}
      </ScrollView>
    );
  }

  if (!last) {
    return (
      <View style={styles.stage}>
        <LiveSpace />
      </View>
    );
  }

  const mine = last.language === myLanguage;
  const { large, small } = readerLine(entryTableLine(last, settings), myLanguage);
  const who = last.speaker
    ? `${speakerLabel(t, last.speaker, { name: speakerNameOf(last, speakerNames), number: last.speakerNumber })} · ${languageName(t, last.language)}`
    : mine && !inRoom && !table
      ? t('conversation.me')
      : languageName(t, last.language);

  return (
    <ScrollView contentContainerStyle={styles.stage}>
      <Text style={styles.who}>
        {who}
        {last.unclear && <Text style={styles.unclear}> · {t('conversation.unclear')}</Text>}
      </Text>
      <SpeakingMark line={last.lineId ?? last.id} showLabel />
      {table ? (
        <TableCells
          line={entryTableLine(last, settings)}
          columns={columns}
          tagged
          unclear={last.unclear}
          size={typography.display}
        />
      ) : (
        <>
          <CellText {...large} unclear={last.unclear} size={typography.display} />
          {small && <CellText {...small} unclear={last.unclear} size={styles.secondary} />}
        </>
      )}
    </ScrollView>
  );
};

const useStyles = makeStyles((colors) => ({
  stage: {
    flexGrow: 1,
    justifyContent: 'center',
    paddingHorizontal: spacing.xxl,
    paddingVertical: spacing.xxl,
    gap: spacing.md,
  },
  who: { ...typography.label, color: colors.textSecondary },
  unclear: { color: colors.warning },
  secondary: { ...typography.body, fontSize: 17, lineHeight: 25, color: colors.textSecondary },
}));
