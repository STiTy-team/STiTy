import { Platform, type TextStyle } from 'react-native';

export const webStyle = (style: object): TextStyle => (Platform.OS === 'web' ? style : {});

const WHOLE_WORDS = webStyle({ wordBreak: 'keep-all', overflowWrap: 'anywhere' });

export const wrapFor = (language: string) =>
  language === 'ko'
    ? { style: WHOLE_WORDS, lineBreakStrategyIOS: 'hangul-word' as const }
    : { style: undefined, lineBreakStrategyIOS: 'standard' as const };

export const UNCLEAR_LINE: TextStyle = {
  textDecorationLine: 'underline',
  textDecorationStyle: 'dotted',
  ...webStyle({ textUnderlineOffset: 5 }),
};
