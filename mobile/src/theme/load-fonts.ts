import { useFonts } from 'expo-font';

import { fonts } from './typography';

const FONT_FILES = {
  [fonts.regular]: require('../../assets/fonts/Pretendard-Regular.otf'),
  [fonts.medium]: require('../../assets/fonts/Pretendard-Medium.otf'),
  [fonts.semibold]: require('../../assets/fonts/Pretendard-SemiBold.otf'),
  [fonts.bold]: require('../../assets/fonts/Pretendard-Bold.otf'),
};

export const useAppFonts = (): boolean => {
  const [loaded, error] = useFonts(FONT_FILES);
  return loaded || error !== null;
};
