import { describe, expect, it } from 'vitest';
import { CONTRAST_PAIRS, THEMES, contrast, cssVars } from '../../src/lib/tokens';

describe('design tokens', () => {
  for (const [name, p] of Object.entries(THEMES)) {
    it(`${name}: every contrast pair meets WCAG AA`, () => {
      const failures = CONTRAST_PAIRS.filter(([fg, bg, min]) => contrast(p[fg], p[bg]) < min).map(
        ([fg, bg, min]) => `${fg} on ${bg}: ${contrast(p[fg], p[bg]).toFixed(2)} < ${min}`,
      );
      expect(failures).toEqual([]);
    });
  }

  it('contrast is symmetric and black on white is 21', () => {
    expect(contrast('#000000', '#ffffff')).toBeCloseTo(21, 5);
    expect(contrast('#123456', '#abcdef')).toBeCloseTo(contrast('#abcdef', '#123456'), 10);
  });

  it('themes share every variable name', () => {
    const names = Object.values(THEMES).map((p) => Object.keys(cssVars(p)).sort().join());
    expect(new Set(names).size).toBe(1);
  });
});
