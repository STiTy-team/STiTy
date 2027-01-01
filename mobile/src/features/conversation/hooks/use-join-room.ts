import { useState } from 'react';

import { joinConversation } from '@/features/conversation/conversation-runtime';
import type { ConversationErrorCode } from '@/features/conversation/model/conversation-error';

export const useJoinRoom = (options?: { replace?: boolean }) => {
  const [checking, setChecking] = useState<'reading' | 'speaking' | null>(null);
  const [error, setError] = useState<ConversationErrorCode | null>(null);

  /** Resolves true once the room is joined; a refusal stays on this screen, in `error`. */
  const join = async (code: string, { reading = false }: { reading?: boolean } = {}) => {
    setChecking(reading ? 'reading' : 'speaking');
    setError(null);
    const failure = await joinConversation(code, { ...options, reading });
    setChecking(null);
    setError(failure);
    return failure === null;
  };

  return { checking, error, join, clearError: () => setError(null) };
};
