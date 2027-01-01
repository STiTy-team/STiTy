import { Text, type TextStyle } from 'react-native';

import { wordGap } from '@/features/conversation/model/live-lines';
import { UNCLEAR_LINE, webStyle, wrapFor } from '@/features/conversation/text-wrap';
import { makeStyles } from '@/theme';

const CHANGING = webStyle({ transitionProperty: 'background-color', transitionDuration: '600ms' });
const SETTLING = webStyle({ transitionProperty: 'color', transitionDuration: '200ms' });

type Props = {
  language: string;
  text: string;
  draft?: string;
  unclear?: boolean;
  corrected?: string[];
  highlight?: boolean;
  style?: TextStyle;
};

export const Words = ({
  language,
  text,
  draft = '',
  unclear = false,
  corrected = [],
  highlight = false,
  style,
}: Props) => {
  const styles = useStyles();
  const wrap = wrapFor(language);
  const words = (part: string) => part.match(/\S+\s*/g) ?? [];
  const settled = words(text && draft ? `${text}${wordGap(language)}` : text);
  return (
    <Text
      style={[style, unclear && styles.unclear, wrap.style]}
      lineBreakStrategyIOS={wrap.lineBreakStrategyIOS}
    >
      {draft
        ? [...settled, ...words(draft)].map((word, index) => (
            <Text key={index} style={[SETTLING, index >= settled.length && styles.unsettled]}>
              {word}
            </Text>
          ))
        : corrected.length > 0
          ? settled.map((word, index) =>
              corrected.includes(word.trim()) ? (
                <Text key={index} style={[CHANGING, highlight && styles.corrected]}>
                  {word}
                </Text>
              ) : (
                word
              ),
            )
          : text}
    </Text>
  );
};

const useStyles = makeStyles((colors) => ({
  unclear: { ...UNCLEAR_LINE, textDecorationColor: colors.warning },
  corrected: { backgroundColor: colors.accentSoft },
  unsettled: { color: colors.textTertiary },
}));
