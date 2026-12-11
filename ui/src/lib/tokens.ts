// Design tokens: the single source of colour, type, spacing, radii, elevation and motion. A theme is a colour set
// (black and white: dark by default, light as its mirror); everything else is shared. `applyTheme` writes them as CSS custom properties; tests check the contrast pairs.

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

/** Dark (the default): near-black surfaces, white text and primary actions. Hierarchy comes from contrast, weight,
 * size and spacing, never from hue. The only non-neutral colours are a restrained red for errors and destructive
 * actions and a muted amber for "needs attention"; done reads from an icon and text, so `ok` stays neutral. */
export const dark: Palette = {
  bg: '#0a0a0a',
  surface: '#111111',
  raised: '#1a1a1a',
  hover: '#242424',
  line: '#2a2a2a',
  text: '#f5f5f5',
  muted: '#a3a3a3',
  faint: '#8c8c8c',
  accent: '#fafafa',
  accentText: '#0a0a0a',
  accentSoft: 'rgba(255, 255, 255, 0.08)',
  ok: '#e5e5e5',
  warn: '#d4b06a',
  bad: '#f2726f',
  // pipeline layers: a grey ramp (the stepper and timeline also label every layer in words)
  source: '#8c8c8c',
  words: '#d4d4d4',
  safety: '#a3a3a3',
  picture: '#f5f5f5',
  gate: '#bdbdbd',
  derived: '#767676',
};

/** Light: the mirror of dark. */
export const light: Palette = {
  bg: '#ffffff',
  surface: '#fafafa',
  raised: '#f2f2f2',
  hover: '#e8e8e8',
  line: '#dcdcdc',
  text: '#0a0a0a',
  muted: '#4d4d4d',
  faint: '#666666',
  accent: '#0a0a0a',
  accentText: '#fafafa',
  accentSoft: 'rgba(0, 0, 0, 0.06)',
  ok: '#262626',
  warn: '#7a5a00',
  bad: '#c0262d',
  source: '#666666',
  words: '#262626',
  safety: '#525252',
  picture: '#0a0a0a',
  gate: '#3d3d3d',
  derived: '#757575',
};

export const THEMES = { dark, light } as const;
export type ThemeName = keyof typeof THEMES;
export const DEFAULT_THEME: ThemeName = 'dark';

/** The only tokens allowed a hue (every other token is a neutral grey, r = g = b; a unit test checks it). */
export const STATUS_HUES = new Set<keyof Palette>(['warn', 'bad']);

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

/** The names the shadcn-svelte components read (their Tailwind theme maps --color-* to these), from the palette, so
 * one palette drives both. */
export function shadcnVars(p: Palette): Record<string, string> {
  return {
    '--background': p.bg,
    '--foreground': p.text,
    '--card': p.surface,
    '--card-foreground': p.text,
    '--popover': p.raised,
    '--popover-foreground': p.text,
    '--primary': p.accent,
    '--primary-foreground': p.accentText,
    '--secondary': p.raised,
    '--secondary-foreground': p.text,
    '--muted': p.raised,
    '--muted-foreground': p.muted,
    '--accent': p.hover,
    '--accent-foreground': p.text,
    '--destructive': p.bad,
    '--border': p.line,
    '--input': p.line,
    '--ring': p.text,
  };
}

export function applyTheme(name: ThemeName, el: HTMLElement = document.documentElement): void {
  const p = THEMES[name];
  for (const [k, v] of Object.entries({ ...cssVars(p), ...shadcnVars(p) })) el.style.setProperty(k, v);
  el.dataset.theme = name;
  el.classList.toggle('dark', name === 'dark');
  el.style.colorScheme = name;
}

export function savedTheme(): ThemeName {
  try {
    const v = localStorage.getItem('rushes.theme');
    if (v && v in THEMES) return v as ThemeName;
  } catch {
    /* storage blocked: the default */
  }
  return DEFAULT_THEME;
}
