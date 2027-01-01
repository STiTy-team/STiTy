import type { ConversationPhase } from './conversation-machine';

export type Readiness = { server: boolean; microphone: boolean };

export const NOT_READY: Readiness = { server: false, microphone: false };

export type LiveSpaceState =
  | 'empty'
  | 'connecting'
  | 'startingMicrophone'
  | 'readyToRead'
  | 'ready'
  | 'hearing'
  | 'holdPrompt'
  | 'talking'
  | 'paused'
  | 'failed';

type Situation = {
  phase: ConversationPhase;
  readiness: Readiness;
  speechPending: boolean;
  micOff: boolean;
  demo: boolean;
  reading?: boolean;
  holdToTalk: boolean;
  talking: boolean;
};

export const liveSpaceState = ({
  phase,
  readiness,
  speechPending,
  micOff,
  demo,
  reading = false,
  holdToTalk,
  talking,
}: Situation): LiveSpaceState => {
  if (demo) return 'empty';
  if (phase === 'starting' || phase === 'resuming') return 'connecting';
  if (phase === 'failed') return 'failed';
  if (phase === 'paused') return 'paused';
  if (phase === 'recording' && reading) return 'readyToRead';
  if (phase !== 'recording' || micOff) return 'empty';
  if (!readiness.microphone) return 'startingMicrophone';
  if (speechPending) return 'hearing';
  if (holdToTalk) return talking ? 'talking' : 'holdPrompt';
  return 'ready';
};
