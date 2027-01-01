const DESIGN_HEIGHT = 720;
const SMALLEST = 0.45;
const LARGEST = 1.5;

export const presentSizes = (width: number, height: number) => {
  const frame = Math.min(height, (width * 9) / 16);
  const scale = Math.min(LARGEST, Math.max(SMALLEST, frame / DESIGN_HEIGHT));
  const scaled = (size: number) => Math.round(size * scale);
  return {
    text: { fontSize: scaled(36), lineHeight: scaled(50) },
    small: { fontSize: Math.max(13, scaled(18)), lineHeight: Math.max(18, scaled(26)) },
    gap: scaled(28),
    liveHeight: scaled(230),
    largeQr: scaled(320),
    smallQr: Math.max(72, scaled(96)),
  };
};
