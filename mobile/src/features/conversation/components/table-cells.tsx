import { Text, View, type TextStyle } from 'react-native';

import { useReaderTranslation } from '@/features/conversation/hooks/use-table-settings';
import { wordGap } from '@/features/conversation/model/live-lines';
import type { TableLine } from '@/features/conversation/model/table-line';
import { UNCLEAR_LINE, wrapFor } from '@/features/conversation/text-wrap';
import { makeStyles, spacing, typography, type ColorScheme } from '@/theme';

const STAND_IN_MIN = 13;

const standInSize = ({ fontSize = 0, lineHeight }: TextStyle): TextStyle => ({
  fontSize: Math.max(STAND_IN_MIN, Math.round(fontSize * 0.6)),
  lineHeight,
});

type CellTextProps = {
  /** The reader's language, for the words that stand in for a translation. */
  language: string;
  state?: TableLine['cells'][number]['state'];
  text: string;
  draft?: string;
  live?: boolean;
  unclear?: boolean;
  size?: TextStyle;
  scheme?: ColorScheme;
};

/** One language's text of a line: firm words strong, words that may still change dimmed. */
export const CellText = ({
  language,
  state = 'said',
  text,
  draft,
  live = false,
  unclear = false,
  size,
  scheme,
}: CellTextProps) => {
  const styles = useStyles(scheme);
  const t = useReaderTranslation(language);
  const wrap = wrapFor(language);
  const standIn = [styles.missing, size && standInSize(size)];
  if (state === 'folded') return null;
  if (state === 'missing') {
    return <Text style={standIn}>{t('conversation.noTranslation')}</Text>;
  }
  if (state === 'waiting' && !live && !text) {
    return <Text style={standIn}>{t('conversation.translating')}</Text>;
  }
  return (
    <Text
      style={[styles.text, size, unclear && styles.unclear, wrap.style]}
      lineBreakStrategyIOS={wrap.lineBreakStrategyIOS}
    >
      {text}
      {!!text && !!draft && wordGap(language)}
      {!!draft && <Text style={styles.dim}>{draft}</Text>}
      {(live || state === 'waiting') && (
        <Text style={styles.dim}>{text || draft ? ' …' : '…'}</Text>
      )}
    </Text>
  );
};

type Props = {
  line: TableLine;
  columns: boolean;
  /** Mark each text with its language; columns under a heading don't need it. */
  tagged?: boolean;
  live?: boolean;
  unclear?: boolean;
  size?: TextStyle;
  scheme?: ColorScheme;
};

/** Both languages of a line at the same size, each in the same place on every line. */
export const TableCells = ({
  line,
  columns,
  tagged = !columns,
  live,
  unclear,
  size,
  scheme,
}: Props) => {
  const styles = useStyles(scheme);
  const text = { live, unclear, size, scheme };
  const tag = (language: string, said: boolean) => (
    <Text
      style={[
        styles.tag,
        { lineHeight: size?.lineHeight ?? typography.translation.lineHeight },
        said && styles.tagSaid,
      ]}
    >
      {language.toUpperCase()}
    </Text>
  );

  return (
    <View style={styles.line}>
      <View style={[styles.cells, columns && styles.columns]}>
        {line.cells
          .filter(({ state }) => columns || state !== 'folded')
          .map((cell) => (
            <View key={cell.language} style={[styles.cell, columns && styles.column]}>
              {tagged && tag(cell.language, cell.state === 'said')}
              <View style={styles.cellText}>
                <CellText {...cell} {...text} />
              </View>
            </View>
          ))}
      </View>
      {line.others.map((other) => (
        <View key={other.language} style={styles.cell}>
          {tag(other.language, true)}
          <View style={styles.cellText}>
            <CellText {...other} {...text} />
          </View>
        </View>
      ))}
    </View>
  );
};

const useStyles = makeStyles((colors) => ({
  line: { gap: spacing.sm },
  cells: { gap: spacing.sm },
  columns: { flexDirection: 'row', gap: spacing.xxl },
  cell: { flexDirection: 'row', gap: spacing.sm },
  column: { flex: 1, minWidth: 0 },
  cellText: { flex: 1, minWidth: 0 },
  tag: { ...typography.badge, minWidth: 22, textAlign: 'center', color: colors.textTertiary },
  tagSaid: { color: colors.accent },
  text: { ...typography.translation, color: colors.text },
  dim: { color: colors.textTertiary },
  unclear: { ...UNCLEAR_LINE, textDecorationColor: colors.warning },
  missing: { ...typography.caption, lineHeight: 26, color: colors.textTertiary },
}));
