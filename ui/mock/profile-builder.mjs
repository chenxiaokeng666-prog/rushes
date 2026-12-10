import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const PROFILE_QUESTIONS = JSON.parse(fs.readFileSync(path.join(HERE, 'profile-questions.json'), 'utf8'));
const DEFAULTS = Object.fromEntries(PROFILE_QUESTIONS.map((q) => [q.id, q.default]));
const BY_ID = Object.fromEntries(PROFILE_QUESTIONS.map((q) => [q.id, q]));
const POSITION = { top: 0.16, middle: 0.7, bottom: 0.915 };
const PACING = {
  calm: { 'cut.max_pause': 1.1, 'cut.pre_roll': 0.35, 'cut.post_roll': 0.45, 'cut.max_cuts_per_min': 8 },
  natural: { 'cut.max_pause': 0.75, 'cut.pre_roll': 0.25, 'cut.post_roll': 0.32, 'cut.max_cuts_per_min': 12 },
  tight: { 'cut.max_pause': 0.5, 'cut.pre_roll': 0.15, 'cut.post_roll': 0.2, 'cut.max_cuts_per_min': 20 },
};
const BASES = {
  'talking-head': [0.915, 'clean', 'rounded', 'auto', 'auto', 'auto', 0.75, 0.25, 0.32, 12, 1920, 1080],
  'screen-tutorial': [0.94, 'clean', 'rounded', 'auto', 'auto', 'auto', 0.9, 0.25, 0.45, 12, 1920, 1080],
  'podcast-2cam': [0.915, 'clean', 'rounded', 'auto', 'auto', 'none', 1, 0.3, 0.4, 12, 1920, 1080],
  vlog: [0.915, 'clean', 'rounded', 'auto', 'auto', 'auto', 1.1, 0.35, 0.5, 12, 1920, 1080],
  gameplay: [0.915, 'clean', 'rounded', 'auto', 'auto', 'none', 1.5, 0.25, 0.32, 12, 1920, 1080],
  'short-vertical': [0.72, 'highlight', 'rounded', 'auto', 'auto', 'auto', 0.45, 0.12, 0.18, 12, 1080, 1920],
};
const BASE_KEYS = [
  'captions.position',
  'captions.style',
  'camoverlay.style',
  'camoverlay.corner',
  'ingest.audio_track',
  'sound.ambience',
  'cut.max_pause',
  'cut.pre_roll',
  'cut.post_roll',
  'cut.max_cuts_per_min',
  'render.width',
  'render.height',
];
const SECTIONS = ['brand_values', 'ingest', 'cut', 'camoverlay', 'sound', 'captions', 'render'];

const fail = (message) => ({ answer: null, error: message });
const oneLine = (value, label) => {
  if (typeof value !== 'string') return fail(`${label} must be text`);
  if (/[\r\n]/.test(value)) return fail(`${label} must be one line`);
  return { answer: value.trim(), error: null };
};

function normalise(given) {
  if (!given || typeof given !== 'object' || Array.isArray(given)) return fail('Answers must be a JSON object');
  const unknown = Object.keys(given).filter((key) => !(key in DEFAULTS)).sort();
  if (unknown.length) return fail(`Unknown answer '${unknown[0]}'`);
  const answer = { ...DEFAULTS, ...given };
  if (typeof answer.name !== 'string' || answer.name.trim().length > 80 || !/^[A-Za-z0-9][A-Za-z0-9 _-]*$/.test(answer.name.trim()))
    return fail('Profile name may use letters, numbers, spaces, underscores and hyphens only');
  for (const key of ['base_profile', 'caption_position', 'caption_style', 'camoverlay_style', 'camoverlay_corner', 'pacing']) {
    if (typeof answer[key] !== 'string' || !BY_ID[key].choices.includes(answer[key]))
      return fail(`${BY_ID[key].label} must be one of: ${BY_ID[key].choices.join(', ')}`);
  }
  for (const key of ['name', 'description', 'brand_font_family', 'brand_font_file', 'accent_colour', 'intro', 'outro']) {
    const checked = oneLine(answer[key], BY_ID[key].label);
    if (checked.error) return checked;
    answer[key] = checked.answer;
  }
  if (answer.accent_colour && !/^#[0-9a-f]{6}$/i.test(answer.accent_colour))
    return fail('Accent colour must be written as #RRGGBB');
  if (typeof answer.ambience !== 'boolean') return fail('Room ambience must be on or off');
  if (typeof answer.audio_track === 'string') {
    if (/[\r\n]/.test(answer.audio_track)) return fail('Audio track must be one line');
    answer.audio_track = answer.audio_track.trim();
    if (!answer.audio_track) return fail("Audio track must not be empty; use 'auto' for automatic selection");
    if (/^\d+$/.test(answer.audio_track)) answer.audio_track = Number(answer.audio_track);
  } else if (!Number.isInteger(answer.audio_track) || answer.audio_track < 0) {
    return fail("Audio track must be a title, 'auto', or a zero-based stream index");
  }
  for (const key of ['render_width', 'render_height']) {
    const value = answer[key];
    if (value !== null && (!Number.isInteger(value) || value < 16 || value > 16384))
      return fail(`${BY_ID[key].label} must be an integer from 16 to 16384`);
  }
  if (answer.render_fps !== null) {
    if (typeof answer.render_fps !== 'number' || !Number.isFinite(answer.render_fps) || answer.render_fps <= 0 || answer.render_fps > 240)
      return fail('Frame rate must be a number greater than 0 and at most 240');
    answer.render_fps = Math.round(answer.render_fps * 1e6) / 1e6;
  }
  if (answer.brand_font_file && !['.ttf', '.otf', '.ttc'].includes(path.extname(answer.brand_font_file).toLowerCase()))
    return fail('Brand font file must be a .ttf, .otf or .ttc file');
  return { answer, error: null };
}

function overrides(answer) {
  const result = {
    'captions.position': POSITION[answer.caption_position],
    'captions.style': answer.caption_style,
    'camoverlay.style': answer.camoverlay_style,
    'camoverlay.corner': answer.camoverlay_corner,
    'ingest.audio_track': answer.audio_track,
    'sound.ambience': answer.ambience ? 'auto' : 'none',
    'render.intro': answer.intro,
    'render.outro': answer.outro,
    ...PACING[answer.pacing],
  };
  if (answer.brand_font_family) result['brand_values.font'] = answer.brand_font_family;
  if (answer.brand_font_file) {
    result['brand_values.font_dir'] = path.dirname(answer.brand_font_file) || '.';
    if (!answer.brand_font_family) result['brand_values.font'] = path.basename(answer.brand_font_file, path.extname(answer.brand_font_file));
  }
  if (answer.accent_colour) result['brand_values.accent_color'] = answer.accent_colour;
  for (const [answerKey, profileKey] of [
    ['render_fps', 'render.fps'],
    ['render_width', 'render.width'],
    ['render_height', 'render.height'],
  ])
    if (answer[answerKey] !== null) result[profileKey] = answer[answerKey];
  return result;
}

const toml = (value) => (typeof value === 'string' ? JSON.stringify(value) : String(value));
const shown = (value) => {
  if (value === '' || value === null) return '(none)';
  if (typeof value === 'boolean') return value ? 'on' : 'off';
  return String(value).replace(/[\x00-\x1f\x7f]/g, (character) => `\\u${character.charCodeAt(0).toString(16).padStart(4, '0')}`);
};

export function profileDraft(given) {
  const checked = normalise(given);
  if (checked.error) return { toml: null, errors: [checked.error] };
  const answer = checked.answer;
  const base = Object.fromEntries(BASE_KEYS.map((key, index) => [key, BASES[answer.base_profile][index]]));
  Object.assign(base, { 'render.intro': '', 'render.outro': '', 'render.fps': 0 });
  const changed = Object.entries(overrides(answer)).filter(([key, value]) => base[key] !== value);
  const description = answer.description || `Profile for ${answer.name}`;
  const lines = [
    '# Built by `rushes profile new --ask`. Only settings that differ from the selected base are written.',
    ...PROFILE_QUESTIONS.map((question) => `# Answer: ${question.label} = ${shown(answer[question.id])}`),
    '',
    `name = ${toml(answer.name)}`,
    `description = ${toml(description)}`,
    `extends = ${toml(`builtin:${answer.base_profile}`)}`,
  ];
  for (const section of SECTIONS) {
    const values = changed.filter(([key]) => key.startsWith(`${section}.`));
    if (!values.length) continue;
    lines.push('', `[${section}]`, ...values.map(([key, value]) => `${key.slice(section.length + 1)} = ${toml(value)}`));
  }
  return { toml: `${lines.join('\n')}\n`, errors: [] };
}

export function profileSlug(name) {
  return name.trim().toLowerCase().replace(/[-_ ]+/g, '-');
}

export function validateDraftBody(body) {
  if (typeof body !== 'object' || body === null || Array.isArray(body)) return { error: 'Answers must be a JSON object' };
  return { answers: 'answers' in body ? body.answers : body, error: null };
}

export function validateSaveBody(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return { error: 'Answers must be a JSON object' };
  if ('answers' in body) {
    const unknown = Object.keys(body).filter((key) => !['answers', 'overwrite'].includes(key)).sort();
    if (unknown.length) return { error: `unknown profile save field '${unknown[0]}'` };
  }
  if ('overwrite' in body && typeof body.overwrite !== 'boolean') return { error: 'overwrite must be true or false' };
  const answers = 'answers' in body ? body.answers : Object.fromEntries(Object.entries(body).filter(([key]) => key !== 'overwrite'));
  return { answers, overwrite: body.overwrite ?? false, error: null };
}
