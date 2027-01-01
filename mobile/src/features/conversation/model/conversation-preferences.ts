import { z } from 'zod';
import { create } from 'zustand';
import { persist } from 'zustand/middleware';

import { appInfo } from '@/config/app-info';
import { hasOwnVoice } from '@/config/features';
import { speaksWithOpenMicrophone } from '@/config/open-microphone';
import type { OutputMode } from '@/domain/output-modes';
import { peerLanguageOf, type LanguageSettings } from '@/stores/preferences-store';
import { persistedStorage, savedField } from '@/stores/persisted-storage';

import type { SessionPreferences } from './ports';

/** Optional behaviours layered on the one conversation screen, switched in its settings. */
export type AddOns = {
  /** The mic sends audio only while the button is held. */
  holdToTalk: boolean;
  largerText: boolean;
  /** The live screen shows one sentence at a time, filling the screen. */
  largeText: boolean;
  /** A short vibration when a translation into my language arrives. */
  vibrate: boolean;
};

/**
 * How the live screen is laid out.
 * - reader: for this phone's owner, whose language leads.
 * - table: both languages alike, each always in the same place.
 * - faceToFace: one half per language, the far half turned around.
 */
export const SCREEN_LAYOUTS = ['reader', 'table', 'faceToFace'] as const;
export type ScreenLayout = (typeof SCREEN_LAYOUTS)[number];

export const ADD_ONS = [
  'holdToTalk',
  'largerText',
  'largeText',
  'vibrate',
] as const satisfies readonly (keyof AddOns)[];

const DEFAULT_ADD_ONS: AddOns = {
  holdToTalk: false,
  largerText: false,
  largeText: false,
  vibrate: false,
};

type ConversationPreferencesState = AddOns & {
  screenLayout: ScreenLayout;
  outputMode: OutputMode;
  muted: boolean;
  /** Translations are read by the server's voice when it has one. */
  serverVoice: boolean;
  /** Ask the server to save the next conversation; chosen before Start and kept across runs. */
  saveRequested: boolean;
  /** Development builds: the server saves this phone's audio and messages for debugging. */
  serverRecording: boolean;
  setAddOn: (addOn: keyof AddOns, on: boolean) => void;
  setScreenLayout: (screenLayout: ScreenLayout) => void;
  setOutputMode: (mode: OutputMode) => void;
  setMuted: (muted: boolean) => void;
  setServerVoice: (serverVoice: boolean) => void;
  setSaveRequested: (saveRequested: boolean) => void;
  setServerRecording: (serverRecording: boolean) => void;
  reset: () => void;
};

const DEFAULTS: AddOns &
  Pick<
    ConversationPreferencesState,
    'screenLayout' | 'outputMode' | 'muted' | 'serverVoice' | 'saveRequested' | 'serverRecording'
  > = {
  ...DEFAULT_ADD_ONS,
  screenLayout: 'reader',
  outputMode: 'speaker',
  muted: false,
  serverVoice: !hasOwnVoice && speaksWithOpenMicrophone(navigator.userAgent),
  saveRequested: true,
  serverRecording: false,
};

const savedSchema = z
  .object({
    holdToTalk: savedField(z.boolean()),
    largerText: savedField(z.boolean()),
    largeText: savedField(z.boolean()),
    vibrate: savedField(z.boolean()),
    screenLayout: savedField(z.enum(SCREEN_LAYOUTS)),
    serverVoice: savedField(z.boolean()),
    saveRequested: savedField(z.boolean()),
    serverRecording: savedField(z.boolean()),
  })
  .catch({});

/** How conversations run on this phone. */
export const useConversationPreferences = create<ConversationPreferencesState>()(
  persist(
    (set) => ({
      ...DEFAULTS,
      setAddOn: (addOn, on) => set({ [addOn]: on }),
      setScreenLayout: (screenLayout) => set({ screenLayout }),
      setOutputMode: (outputMode) => set({ outputMode }),
      setMuted: (muted) => set({ muted }),
      setServerVoice: (serverVoice) => set({ serverVoice }),
      setSaveRequested: (saveRequested) => set({ saveRequested }),
      setServerRecording: (serverRecording) => set({ serverRecording }),
      reset: () => set(DEFAULTS),
    }),
    {
      name: 'stity.conversation-preferences',
      version: 1,
      storage: persistedStorage(1),
      merge: (saved, current) => {
        const restored = savedSchema.parse(saved);
        return {
          ...current,
          holdToTalk: restored.holdToTalk ?? current.holdToTalk,
          largerText: restored.largerText ?? current.largerText,
          largeText: restored.largeText ?? current.largeText,
          vibrate: restored.vibrate ?? current.vibrate,
          screenLayout: restored.screenLayout ?? current.screenLayout,
          serverVoice: restored.serverVoice ?? current.serverVoice,
          saveRequested: restored.saveRequested ?? current.saveRequested,
          serverRecording: restored.serverRecording ?? current.serverRecording,
        };
      },
      // The output mode follows whether an earphone is plugged in at launch, and mute is per
      // conversation, so neither is saved.
      partialize: ({
        holdToTalk,
        largerText,
        largeText,
        vibrate,
        screenLayout,
        serverVoice,
        saveRequested,
        serverRecording,
      }) => ({
        holdToTalk,
        largerText,
        largeText,
        vibrate,
        screenLayout,
        serverVoice,
        saveRequested,
        serverRecording,
      }),
    },
  ),
);

export const sessionPreferences = (
  languages: LanguageSettings,
  conversation: ConversationPreferencesState,
): SessionPreferences => ({
  languages: languages.languages,
  myLanguage: languages.myLanguage,
  peerLanguage: peerLanguageOf(languages),
  outputMode: conversation.outputMode,
  muted: conversation.muted,
  serverVoice: conversation.serverVoice,
  holdToTalk: conversation.holdToTalk,
  vibrate: conversation.vibrate,
  saveRequested: conversation.saveRequested,
  serverRecording: appInfo.variant === 'development' && conversation.serverRecording,
});
