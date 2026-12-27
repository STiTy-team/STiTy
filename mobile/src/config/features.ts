import Constants from 'expo-constants';
import { Platform } from 'react-native';

import { resolveFeatures } from '@/config/feature-switches';

export const features = resolveFeatures(Constants.expoConfig?.extra?.features, Platform.OS);

/** Where the app has no voice of its own, only the server's is used; without it, text stays. */
export const hasOwnVoice = Platform.OS !== 'web';
