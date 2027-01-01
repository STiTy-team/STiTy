import { hasVoice } from './features';

it('has a voice for every language on a phone, and for most with only the server’s', () => {
  expect(hasVoice('zh', true)).toBe(true);
  expect(hasVoice('ja', false)).toBe(true);
  expect(hasVoice('zh', false)).toBe(false);
});
