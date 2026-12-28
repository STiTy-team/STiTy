import { useTranslation } from 'react-i18next';
import { ScrollView, Text, View } from 'react-native';

import { languageName } from '@/features/conversation/language-name';
import {
  useLanguageSettings,
  useTableColumns,
} from '@/features/conversation/hooks/use-table-settings';
import { useConversationPreferences } from '@/features/conversation/model/conversation-preferences';
import {
  selectInRoom,
  useConversationStore,
} from '@/features/conversation/model/conversation-store';
import { entryTableLine, partialTableLine } from '@/features/conversation/model/table-line';
import { speakerNameOf } from '@/features/conversation/model/transcript';
import { speakerLabel } from '@/features/conversation/speaker-label';
import { makeStyles, spacing, typography } from '@/theme';

import { TableCells } from './table-cells';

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
  const talking = useConversationStore((state) => state.talking);
  const settings = useLanguageSettings();
  const { myLanguage } = settings;
  const columns = useTableColumns();
  const speakerNames = useConversationStore((state) => state.speakerNames);
  const inRoom = useConversationStore(selectInRoom);
  const holdToTalk = useConversationPreferences((state) => state.holdToTalk);

  if (partial && table) {
    return (
      <ScrollView contentContainerStyle={styles.stage} accessibilityLiveRegion="polite">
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
    const partialMine = partial.language === myLanguage;
    const hasLiveTrans = Boolean(partial.committedTranslation || partial.translation);
    return (
      <View style={styles.stage}>
        <Text style={styles.who}>{t('conversation.transcribing')}</Text>
        {!partialMine && hasLiveTrans ? (
          <>
            <Text style={styles.headline} accessibilityLiveRegion="polite">
              {!!partial.committedTranslation && <Text>{partial.committedTranslation}</Text>}
              {!!partial.committedTranslation && !!partial.translation && ' '}
              {!!partial.translation && <Text style={styles.live}>{partial.translation}</Text>}
              <Text style={styles.live}> …</Text>
            </Text>
            {!!partial.text && <Text style={styles.secondary}>{partial.text}</Text>}
          </>
        ) : (
          <>
            <Text style={[styles.headline, styles.live]} accessibilityLiveRegion="polite">
              {partial.text} …
            </Text>
            {hasLiveTrans && (
              <Text style={styles.secondary}>
                {[partial.committedTranslation, partial.translation].filter(Boolean).join(' ')}
              </Text>
            )}
          </>
        )}
      </View>
    );
  }

  if (!last) {
    return (
      <View style={styles.stage}>
        <Text style={styles.prompt}>
          {t(
            talking
              ? 'conversation.talking'
              : holdToTalk
                ? 'conversation.holdPrompt'
                : 'conversation.emptyTitle',
          )}
        </Text>
      </View>
    );
  }

  const mine = last.language === myLanguage;
  const headline = mine ? last.text : last.translation || last.text;
  const secondary = mine ? last.translation : last.translation ? last.text : '';

  const who = last.speaker
    ? `${speakerLabel(t, last.speaker, { name: speakerNameOf(last, speakerNames), number: last.speakerNumber })} · ${languageName(t, last.language)}`
    : mine && !inRoom && !table
      ? t('conversation.me')
      : languageName(t, last.language);

  return (
    <ScrollView contentContainerStyle={styles.stage} accessibilityLiveRegion="polite">
      <Text style={styles.who}>
        {who}
        {last.unclear && <Text style={styles.unclear}> · {t('conversation.unclear')}</Text>}
      </Text>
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
          <Text style={[styles.headline, last.unclear && styles.live]}>{headline}</Text>
          {!!secondary && <Text style={styles.secondary}>{secondary}</Text>}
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
  headline: { ...typography.display, color: colors.text },
  unclear: { color: colors.warning },
  live: { color: colors.textSecondary },
  secondary: { ...typography.body, fontSize: 17, lineHeight: 25, color: colors.textSecondary },
  prompt: {
    ...typography.title,
    fontSize: 22,
    lineHeight: 30,
    color: colors.textTertiary,
    textAlign: 'center',
  },
}));
