import assert from 'node:assert/strict';
import test from 'node:test';

import { profileDraft, validateDraftBody, validateSaveBody } from './profile-builder.mjs';

const valid = {
  name: 'My Channel',
  base_profile: 'talking-head',
  brand_font_family: '',
  brand_font_file: '',
  accent_colour: '#ffd400',
  caption_position: 'bottom',
  caption_style: 'clean',
  camoverlay_style: 'rounded',
  camoverlay_corner: 'auto',
  audio_track: 'auto',
  ambience: true,
  pacing: 'natural',
  intro: '',
  outro: '',
  render_fps: null,
  render_width: null,
  render_height: null,
};

test('mock draft validates the real builder scalar types and ranges', () => {
  for (const changes of [
    { ambience: 'false' },
    { render_width: 15 },
    { render_height: 16385 },
    { render_fps: true },
    { render_fps: 241 },
    { brand_font_file: 'font.woff2' },
    { audio_track: 'Mic\nllm.provider = "openai"' },
  ]) {
    assert.equal(profileDraft({ ...valid, ...changes }).toml, null, JSON.stringify(changes));
  }
});

test('mock draft mirrors tight pacing and omits values supplied by the base', () => {
  const natural = profileDraft(valid).toml;
  assert.match(natural, /extends = "builtin:talking-head"/);
  assert.doesNotMatch(natural, /\[(cut|captions|camoverlay|ingest|sound|render)\]/);

  const tight = profileDraft({ ...valid, pacing: 'tight' }).toml;
  assert.match(tight, /\[cut\]/);
  assert.match(tight, /pre_roll = 0\.15/);
  assert.match(tight, /post_roll = 0\.2/);
});

test('mock draft maps font files and numeric render values like the real builder', () => {
  const draft = profileDraft({
    ...valid,
    brand_font_file: 'assets/fonts/Display.otf',
    render_fps: 29.9700012,
    render_width: 1280,
    render_height: 720,
  }).toml;
  assert.match(draft, /font_dir = "assets\/fonts"/);
  assert.match(draft, /font = "Display"/);
  assert.match(draft, /fps = 29\.970001/);
  assert.match(draft, /width = 1280/);
  assert.match(draft, /height = 720/);
});

test('mock save validates envelope and overwrite types', () => {
  assert.equal(validateSaveBody({ answers: valid, overwrite: 'yes' }).error, 'overwrite must be true or false');
  assert.match(validateSaveBody({ answers: valid, surprise: true }).error, /unknown profile save field/);
  assert.equal(validateSaveBody({ ...valid, overwrite: false }).answers.name, 'My Channel');
});

test('mock draft rejects non-object JSON before inspecting the answers envelope', () => {
  for (const value of ['answers', [], 42, true, false, null])
    assert.equal(validateDraftBody(value).error, 'Answers must be a JSON object', JSON.stringify(value));
});
