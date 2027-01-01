import { Platform, Text, type TextStyle } from 'react-native';

import { wordGap } from '@/features/conversation/model/live-lines';
import { makeStyles } from '@/theme';

const webStyle = (style: object): TextStyle => (Platform.OS === 'web' ? style : {});

const KOREAN_WRAPPING = webStyle({ wordBreak: 'keep-all', overflowWrap: 'anywhere' });
const SETTLING = webStyle({ transitionProperty: 'color', transitionDuration: '200ms' });

type Props = {
  language: string;
  text: string;
  draft?: string;
  style?: TextStyle;
};

export const Words = ({ language, text, draft = '', style }: Props) => {
  const styles = useStyles();
  const words = (part: string) => part.match(/\S+\s*/g) ?? [];
  const settled = words(text && draft ? `${text}${wordGap(language)}` : text);
  return (
    <Text
      style={[style, language === 'ko' && KOREAN_WRAPPING]}
      lineBreakStrategyIOS={language === 'ko' ? 'hangul-word' : 'standard'}
    >
      {draft
        ? [...settled, ...words(draft)].map((word, index) => (
            <Text key={index} style={[SETTLING, index >= settled.length && styles.unsettled]}>
              {word}
            </Text>
          ))
        : text}
    </Text>
  );
};

const useStyles = makeStyles((colors) => ({
  unsettled: { color: colors.textTertiary },
}));
