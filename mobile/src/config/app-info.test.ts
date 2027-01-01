import { getConfig } from 'expo/config';

import { parseWebUrl } from './app-info';

describe('parseWebUrl', () => {
  it('has no address in a local run', () => {
    expect(parseWebUrl(undefined)).toBe('');
  });

  it('refuses something that is not a web address', () => {
    expect(() => parseWebUrl('wss://example.com')).toThrow();
  });

  it('accepts what the real app config produces', () => {
    const { exp } = getConfig(process.cwd(), { skipSDKVersionRequirement: true });
    expect(parseWebUrl(exp.extra?.webUrl)).toMatch(/^https?:\/\//);
  });
});

describe('the build number', () => {
  it('is the commit the real app config is built from', () => {
    const { exp } = getConfig(process.cwd(), { skipSDKVersionRequirement: true });
    expect(exp.extra?.build).toMatch(/^([0-9a-f]{8,}\+?|unknown)$/);
  });
});
