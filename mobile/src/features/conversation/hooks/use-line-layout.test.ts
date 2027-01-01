import { renderHook } from '@testing-library/react-native';

import { useLineLayout } from './use-line-layout';

let mockWindow = { width: 0, height: 0 };
jest.mock('react-native/Libraries/Utilities/useWindowDimensions', () => ({
  __esModule: true,
  default: () => mockWindow,
}));

it.each([
  ['a phone', 390, 780, 200],
  ['a laptop', 1_280, 800, 196],
  ['a phone on its side', 640, 320, 112],
])('leaves room for the newest line on %s', async (_, width, height, liveHeight) => {
  mockWindow = { width, height };
  const { result } = await renderHook(() => useLineLayout());
  expect(result.current.liveHeight).toBe(liveHeight);
});
