import { useRef, type ReactNode } from 'react';
import { FlatList, Text, View } from 'react-native';
import Animated from 'react-native-reanimated';

import { useEntrance, type ItemEntrance } from '@/features/conversation/hooks/use-entrance';
import { useNameSpeaker } from '@/features/conversation/hooks/use-name-speaker';
import {
  useLanguageSettings,
  useReaderTranslation,
} from '@/features/conversation/hooks/use-table-settings';
import { useTypewriter } from '@/features/conversation/hooks/use-typewriter';
import { useConversationStore } from '@/features/conversation/model/conversation-store';
import {
  entryTableLine,
  partialTableLine,
  type TableLine,
} from '@/features/conversation/model/table-line';
import { speakerNameOf } from '@/features/conversation/model/transcript';
import { peerLanguageOf } from '@/stores/preferences-store';
import { makeStyles, spacing, typography } from '@/theme';

import { LineHeader } from './line-header';
import { CellText } from './table-cells';

/**
 * The phone lies between two sides: the near half is in this phone's language, the far half in the
 * other one and turned around. `large` leaves one sentence in each half.
 */
export const FaceToFaceFeed = ({ large }: { large: boolean }) => {
  const styles = useStyles();
  const settings = useLanguageSettings();
  return (
    <View style={styles.screen}>
      <Half language={peerLanguageOf(settings)} far large={large} />
      <View style={styles.fold} />
      <Half language={settings.myLanguage} large={large} />
    </View>
  );
};

const cellFor = (line: TableLine, language: string) =>
  line.cells.find((cell) => cell.language === language);

const Half = ({
  language,
  far = false,
  large,
}: {
  language: string;
  far?: boolean;
  large: boolean;
}) => {
  const styles = useStyles();
  const settings = useLanguageSettings();
  const t = useReaderTranslation(language);
  const entries = useConversationStore((state) => state.entries);
  const partial = useConversationStore((state) => state.partial);
  const speechPending = useConversationStore((state) => state.speechPending);
  const speakerNames = useConversationStore((state) => state.speakerNames);
  const nameSpeaker = useNameSpeaker();
  const { shown } = useTypewriter(partial?.text ?? '');
  const listRef = useRef<FlatList>(null);
  const size = large ? typography.display : undefined;

  const lines = entries.flatMap((entry) => {
    const cell = cellFor(entryTableLine(entry, settings), language);
    return cell && cell.state !== 'folded' ? [{ entry, cell }] : [];
  });
  const liveCell =
    partial && cellFor(partialTableLine({ ...partial, text: shown }, settings), language);

  const live =
    partial && liveCell ? (
      <HalfLine entrance="partial">
        <LineHeader language={partial.language} live t={t} />
        <CellText {...liveCell} live size={size} />
      </HalfLine>
    ) : speechPending ? (
      <Text style={styles.pending} accessibilityLabel={t('conversation.transcribing')}>
        …
      </Text>
    ) : null;

  return (
    <View style={[styles.half, far && styles.far]}>
      <FlatList
        ref={listRef}
        data={large ? (live ? [] : lines.slice(-1)) : lines}
        keyExtractor={({ entry }) => entry.id}
        renderItem={({ item: { entry, cell } }) => (
          <HalfLine entrance={entry.fromPartial ? 'firm' : 'appear'}>
            <LineHeader
              language={entry.language}
              live={false}
              unclear={entry.unclear}
              speaker={entry.speaker}
              speakerNumber={entry.speakerNumber}
              speakerName={speakerNameOf(entry, speakerNames)}
              onNameSpeaker={far || entry.formerSpeaker ? undefined : nameSpeaker}
              t={t}
            />
            <CellText {...cell} unclear={entry.unclear} size={size} />
          </HalfLine>
        )}
        contentContainerStyle={styles.content}
        onContentSizeChange={(_, height) =>
          listRef.current?.scrollToOffset({ offset: height, animated: true })
        }
        ListEmptyComponent={
          live ? undefined : <Text style={styles.empty}>{t('conversation.emptyTitle')}</Text>
        }
        ListFooterComponent={live ?? undefined}
      />
    </View>
  );
};

const HalfLine = ({ entrance, children }: { entrance: ItemEntrance; children: ReactNode }) => {
  const styles = useStyles();
  const animated = useEntrance(entrance);
  return (
    <Animated.View
      style={[styles.item, animated]}
      accessibilityLiveRegion={entrance === 'partial' ? 'polite' : 'none'}
    >
      {children}
    </Animated.View>
  );
};

const useStyles = makeStyles((colors) => ({
  screen: { flex: 1 },
  half: { flex: 1, minHeight: 0 },
  far: { transform: [{ rotate: '180deg' }], backgroundColor: colors.surface },
  fold: { height: 1, backgroundColor: colors.border },
  content: { flexGrow: 1, justifyContent: 'flex-end', paddingTop: spacing.lg },
  item: { marginHorizontal: spacing.lg, marginBottom: spacing.xl },
  pending: {
    ...typography.translation,
    color: colors.textTertiary,
    marginHorizontal: spacing.lg,
    marginBottom: spacing.xl,
  },
  empty: {
    ...typography.title,
    color: colors.textTertiary,
    textAlign: 'center',
    margin: 'auto',
  },
}));
