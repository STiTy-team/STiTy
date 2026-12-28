export type ConversationErrorCode =
  | 'sameLanguage'
  | 'serverUnreachable'
  | 'serverFull'
  | 'connectionLost'
  | 'roomNotFound'
  | 'removedFromRoom'
  | 'roomEnded'
  | 'microphoneDenied'
  | 'microphoneUnavailable';

export class ConversationError extends Error {
  constructor(readonly code: ConversationErrorCode) {
    super(code);
  }
}
