// Design tokens: the single source of colour, type, spacing, radii, elevation and motion. A theme is a colour set;
// everything else is shared. `applyTheme` writes them as CSS custom properties; tests check the contrast pairs.

export interface Palette {
  bg: string;
  surface: string; // panels (opaque, so contrast is checkable)
  raised: string; // controls and cards inside panels
  hover: string;
  line: string;
  text: string;
  muted: string;
  faint: string;
  accent: string;
  accentText: string; // text on an accent fill
  accentSoft: string;
  ok: string;
  warn: string;
  bad: string;
  // pipeline layers (stepper and timeline)
  source: string;
  words: string;
  safety: string;
  picture: string;
  gate: string;
  derived: string;
}

/** Direction C, "Signal" (the owner's pick, called "Guided"): deep indigo, one colour per pipeline layer. */
export const signal: Palette = {
  bg: '#0a0c16',
  surface: '#11142a',
  raised: '#181c36',
  hover: '#20254a',
  line: '#272c4d',
  text: '#e9ecf8',
  muted: '#a3a9c6',
  faint: '#8089ad',
  accent: '#9d90ff',
  accentText: '#0a0c16',
  accentSoft: 'rgba(157, 144, 255, 0.16)',
  ok: '#9ece6a',
  warn: '#e0af68',
  bad: '#f7768e',
  source: '#7aa2f7',
  words: '#bb9af7',
  safety: '#ff7a45',
  picture: '#2ac3de',
  gate: '#9ece6a',
  derived: '#7dcfff',
};

/** Direction A, "Console": graphite, one azure accent. */
export const consoleTheme: Palette = {
  bg: '#0d0e10',
  surface: '#15171a',
  raised: '#1c1f23',
  hover: '#24282d',
  line: '#2a2e34',
  text: '#e8eaed',
  muted: '#a1a7b0',
  faint: '#868d97',
  accent: '#4cc2ff',
  accentText: '#04121c',
  accentSoft: 'rgba(76, 194, 255, 0.14)',
  ok: '#3fb950',
  warn: '#e3b341',
  bad: '#ff6b61',
  source: '#8b949e',
  words: '#7cc4ff',
  safety: '#ff9b7a',
  picture: '#4cc2ff',
  gate: '#3fb950',
  derived: '#d2a8ff',
};

/** Direction B, "Darkroom": warm black, amber accent. */
export const darkroom: Palette = {
  bg: '#110f0d',
  surface: '#191613',
  raised: '#221e1a',
  hover: '#2d2823',
  line: '#3a332c',
  text: '#f3ece2',
  muted: '#b3a99c',
  faint: '#958b7e',
  accent: '#f2a84b',
  accentText: '#1a1209',
  accentSoft: 'rgba(242, 168, 75, 0.13)',
  ok: '#8fc79a',
  warn: '#e0954a',
  bad: '#ef7b6a',
  source: '#a39a8e',
  words: '#d9b98c',
  safety: '#f0c674',
  picture: '#7fb8c9',
  gate: '#8fc79a',
  derived: '#c9a5e0',
};

export const THEMES = { signal, console: consoleTheme, darkroom } as const;
export type ThemeName = keyof typeof THEMES;

export const scale = {
  font: { xs: '11px', sm: '12px', md: '13px', lg: '15px', xl: '18px', '2xl': '24px', '3xl': '32px' },
  space: { 1: '4px', 2: '8px', 3: '12px', 4: '16px', 5: '20px', 6: '24px', 8: '32px' },
  radius: { sm: '6px', md: '10px', lg: '14px', xl: '18px', pill: '999px' },
  elevation: {
    1: '0 1px 2px rgba(0,0,0,.35)',
    2: '0 4px 14px rgba(0,0,0,.35), 0 1px 3px rgba(0,0,0,.3)',
    3: '0 18px 48px rgba(0,0,0,.5), 0 2px 6px rgba(0,0,0,.35)',
  },
  motion: { fast: '150ms', base: '200ms', slow: '250ms', ease: 'cubic-bezier(.2,.8,.2,1)', exit: 'cubic-bezier(.4,0,1,1)' },
};

/** Text/background pairs that must meet WCAG AA (4.5:1 for text, 3:1 for large text and UI parts). */
export const CONTRAST_PAIRS: [keyof Palette, keyof Palette, number][] = [
  ['text', 'bg', 4.5], ['text', 'surface', 4.5], ['text', 'raised', 4.5], ['text', 'hover', 4.5],
  ['muted', 'bg', 4.5], ['muted', 'surface', 4.5], ['muted', 'raised', 4.5],
  ['faint', 'bg', 4.5], ['faint', 'surface', 4.5], ['faint', 'raised', 3],
  ['accent', 'bg', 4.5], ['accent', 'surface', 4.5], ['accentText', 'accent', 4.5],
  ['ok', 'surface', 4.5], ['warn', 'surface', 4.5], ['bad', 'surface', 4.5],
  ['source', 'surface', 3], ['words', 'surface', 3], ['safety', 'surface', 3], ['picture', 'surface', 3],
  ['gate', 'surface', 3], ['derived', 'surface', 3], ['line', 'surface', 1.2],
];

function channel(c: number): number {
  const s = c / 255;
  return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
}
export function luminance(hex: string): number {
  const m = /^#([0-9a-f]{6})$/i.exec(hex);
  if (!m) throw new Error(`not an opaque hex colour: ${hex}`);
  const n = parseInt(m[1], 16);
  return 0.2126 * channel((n >> 16) & 255) + 0.7152 * channel((n >> 8) & 255) + 0.0722 * channel(n & 255);
}
export function contrast(a: string, b: string): number {
  const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

const kebab = (s: string) => s.replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`);

export function cssVars(p: Palette): Record<string, string> {
  const v: Record<string, string> = {};
  for (const [k, val] of Object.entries(p)) v[`--c-${kebab(k)}`] = val;
  for (const [k, val] of Object.entries(scale.font)) v[`--fs-${k}`] = val;
  for (const [k, val] of Object.entries(scale.space)) v[`--sp-${k}`] = val;
  for (const [k, val] of Object.entries(scale.radius)) v[`--r-${k}`] = val;
  for (const [k, val] of Object.entries(scale.elevation)) v[`--e-${k}`] = val;
  for (const [k, val] of Object.entries(scale.motion)) v[`--m-${k}`] = val;
  return v;
}

export function applyTheme(name: ThemeName, el: HTMLElement = document.documentElement): void {
  for (const [k, v] of Object.entries(cssVars(THEMES[name]))) el.style.setProperty(k, v);
  el.dataset.theme = name;
}
