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
  it('layer colours never read as a status (a layer must not look failed or warned)', () => {
    const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
    const dist = (a: string, b: string) => Math.hypot(...rgb(a).map((v, i) => v - rgb(b)[i]));
    for (const [name, t] of Object.entries(THEMES)) {
      for (const layer of ['source', 'words', 'safety', 'picture', 'gate', 'derived'] as const) {
        for (const status of ['warn', 'bad'] as const) {
          expect(dist(t[layer], t[status]), `${name}: ${layer} vs ${status}`).toBeGreaterThan(40);
        }
      }
    }
  });
});
