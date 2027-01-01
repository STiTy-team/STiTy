import { presentSizes } from './present-sizes';

it('has the designed sizes on a 720-pixel screen and grows with a larger one', () => {
  expect(presentSizes(1_280, 720)).toMatchObject({
    text: { fontSize: 36, lineHeight: 50 },
    liveHeight: 230,
  });
  expect(presentSizes(1_920, 1_080).text.fontSize).toBe(54);
});

it('leaves room for a few lines on a phone turned sideways', () => {
  const { text, liveHeight } = presentSizes(844, 390);
  expect(text.fontSize).toBeGreaterThanOrEqual(16);
  expect(liveHeight).toBeLessThan(390 / 2);
});
