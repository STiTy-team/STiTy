import type { ConversationPhase } from './conversation-machine';
import { liveSpaceState, NOT_READY } from './live-space';

const listening = {
  phase: 'recording' as ConversationPhase,
  readiness: { server: true, microphone: true },
  speechPending: false,
  micOff: false,
  demo: false,
  holdToTalk: false,
  talking: false,
};

it('invites speech only while sound is being taken in', () => {
  expect(liveSpaceState(listening)).toBe('ready');
  const phases: ConversationPhase[] = [
    'idle',
    'starting',
    'resuming',
    'reconnecting',
    'paused',
    'ending',
    'failed',
  ];
  phases.forEach((phase) => expect(liveSpaceState({ ...listening, phase })).not.toBe('ready'));
  const readiness = { server: true, microphone: false };
  expect(liveSpaceState({ ...listening, readiness })).toBe('startingMicrophone');
  expect(liveSpaceState({ ...listening, micOff: true })).toBe('empty');
  expect(liveSpaceState({ ...listening, holdToTalk: true })).toBe('holdPrompt');
  expect(liveSpaceState({ ...listening, demo: true })).toBe('empty');
  expect(liveSpaceState({ ...listening, reading: true, micOff: true })).toBe('readyToRead');
});

it('says what is happening', () => {
  const starting = { ...listening, phase: 'starting' as const, readiness: NOT_READY };
  expect(liveSpaceState(starting)).toBe('connecting');
  expect(liveSpaceState({ ...listening, speechPending: true })).toBe('hearing');
  expect(liveSpaceState({ ...listening, holdToTalk: true, talking: true })).toBe('talking');
  expect(liveSpaceState({ ...listening, phase: 'paused' })).toBe('paused');
  expect(liveSpaceState({ ...listening, phase: 'failed' })).toBe('failed');
});
