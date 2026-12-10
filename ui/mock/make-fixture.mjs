#!/usr/bin/env node
// Builds a mock fixture root from a real run folder: `node mock/make-fixture.mjs <take-dir> <profile> <dest-root>
// [--frames N] [--media copy|ref:<path>] [--h H]`. Needs ffmpeg. The committed fixture under mock/fixtures/root comes
// from the CC0 sample take; larger roots (public-domain footage for screenshots) are built outside the repository.
//
// What it writes, under <dest-root>/<take>/:
//   _rushes/<profile>/state.json, signoff.json?, work/{edl,words_out}.json, work/draft/review.json, out/qa.json
//   _rushes/<profile>/work/peaks.json                     (rushes.peaks/1 over the master audio)
//   _rushes/<profile>/mock/sim-events.ndjson              (the run's events with device/progress/frame steps added
//                                                          to the picture stages, replayed by the mock on POST run)
//   _rushes/<profile>/mock/live/<stage>/<k>.jpg           (live frames; matte frames carry the mask, tinted)
//   _rushes/<profile>/mock/beforeafter/<stage>-<view>.png
//   mock.json                                             ({master, draft}: media files, relative to the repository)
// Absolute paths inside the JSON files are replaced by paths relative to the run folder.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const [takeDir, profile, destRoot, ...rest] = process.argv.slice(2);
if (!takeDir || !profile || !destRoot) {
  console.error('usage: make-fixture.mjs <take-dir> <profile> <dest-root> [--frames N] [--media copy|ref:<path>] [--h H]');
  process.exit(2);
}
const opt = (k, d) => {
  const i = rest.indexOf(k);
  return i >= 0 ? rest[i + 1] : d;
};
const NFRAMES = Number(opt('--frames', 6));
const MEDIA = opt('--media', 'copy');
const H = Number(opt('--h', 360));

const take = path.basename(path.resolve(takeDir));
const run = path.join(path.resolve(takeDir), '_rushes', profile);
const dest = path.join(path.resolve(destRoot), take);
const drun = path.join(dest, '_rushes', profile);
fs.mkdirSync(path.join(drun, 'work', 'draft'), { recursive: true });
fs.mkdirSync(path.join(drun, 'out'), { recursive: true });

const absPrefixes = [run, path.resolve(takeDir)].sort((a, b) => b.length - a.length);
const scrub = (txt) => absPrefixes.reduce((s, p) => s.split(p).join(p === run ? '.' : '..'), txt);
const copyJson = (rel, required = true) => {
  const src = path.join(run, rel);
  if (!fs.existsSync(src)) {
    if (required) throw new Error(`missing ${src}`);
    return null;
  }
  const out = path.join(drun, rel);
  fs.mkdirSync(path.dirname(out), { recursive: true });
  const txt = scrub(fs.readFileSync(src, 'utf8'));
  fs.writeFileSync(out, txt);
  return txt;
};
for (const rel of ['state.json', 'work/edl.json', 'work/words_out.json', 'work/draft/review.json']) copyJson(rel);
copyJson('out/qa.json', false);
copyJson('signoff.json', false);

const ff = (...args) => execFileSync('ffmpeg', ['-v', 'error', '-y', ...args], { maxBuffer: 1 << 30 });
const master = fs.existsSync(path.join(run, 'out', 'master.mp4')) ? path.join(run, 'out', 'master.mp4') : path.join(run, 'work', 'draft', 'draft.mp4');
const edl = JSON.parse(fs.readFileSync(path.join(run, 'work', 'edl.json'), 'utf8'));
const runtime = edl.runtime;

// ---- peaks over the master audio (rushes.peaks/1)
{
  const rate = 8000;
  const raw = ff('-i', master, '-ac', '1', '-ar', String(rate), '-f', 'f32le', '-');
  const a = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  const n = 2000;
  const per = Math.max(1, Math.floor(a.length / n));
  const peaks = [];
  for (let i = 0; i < n && i * per < a.length; i++) {
    let lo = 0;
    let hi = 0;
    for (let j = i * per; j < Math.min(a.length, (i + 1) * per); j++) {
      if (a[j] < lo) lo = a[j];
      if (a[j] > hi) hi = a[j];
    }
    peaks.push([Math.round(lo * 1000) / 1000, Math.round(hi * 1000) / 1000]);
  }
  fs.writeFileSync(path.join(drun, 'work', 'peaks.json'), JSON.stringify({ schema: 'rushes.peaks/1', source: 'out/master.mp4', duration: a.length / rate, rate: n / (a.length / rate), peaks }));
}

// ---- live frames per picture stage, from the master (and the matte video for matte, when there is one)
const STAGES = ['matte', 'skin', 'bokeh', 'render'];
const times = Array.from({ length: NFRAMES }, (_, k) => ((k + 0.5) / NFRAMES) * runtime);
const sourceOf = (tOut) => {
  const p = edl.pieces.find((x) => tOut >= x.out0 && tOut < x.out1) ?? edl.pieces[edl.pieces.length - 1];
  return p.src0 + (tOut - p.out0);
};
const takeVideo = (() => {
  const st = JSON.parse(fs.readFileSync(path.join(run, 'state.json'), 'utf8'));
  const vids = fs.readdirSync(path.resolve(takeDir)).filter((f) => /\.(mp4|mov|mkv)$/i.test(f));
  return vids.length ? path.join(path.resolve(takeDir), vids[0]) : st.take;
})();
for (const stage of STAGES) {
  const dir = path.join(drun, 'mock', 'live', stage);
  fs.mkdirSync(dir, { recursive: true });
  const matte = path.join(run, 'work', 'matte', '0000.mkv');
  times.forEach((t, k) => {
    const out = path.join(dir, `${k}.jpg`);
    if (stage === 'matte' && fs.existsSync(matte) && edl.pieces.length === 1) {
      // frame with the mask, tinted (the live `matte` frame kind)
      ff('-ss', String(sourceOf(t)), '-i', takeVideo, '-ss', String(t), '-i', matte, '-filter_complex',
        `[0:v]scale=-2:${H},format=rgb24,split[a][b];[b]lutrgb=r='val*0.35':g='val*0.5+100':b='val*0.45+140'[t];[1:v]scale=-2:${H},format=gray,lut=y='val*0.55'[m];[t][m]alphamerge[tm];[a][tm]overlay=format=auto`,
        '-frames:v', '1', '-q:v', '5', out);
    } else {
      ff('-ss', String(t), '-i', master, '-frames:v', '1', '-vf', `scale=-2:${H}`, '-q:v', '5', out);
    }
  });
}

// ---- before / after at the middle of the video (source frame | master frame)
{
  const dir = path.join(drun, 'mock', 'beforeafter');
  fs.mkdirSync(dir, { recursive: true });
  const t = runtime * 0.4;
  const before = path.join(dir, 'before.png');
  const after = path.join(dir, 'after.png');
  ff('-ss', String(sourceOf(t)), '-i', takeVideo, '-frames:v', '1', '-vf', `scale=-2:${H}`, before);
  const work = (stage) => {
    const v = path.join(run, 'work', stage, '0000.mkv');
    return fs.existsSync(v) && edl.pieces.length === 1 ? v : null;
  };
  for (const stage of ['skin', 'bokeh', 'render']) {
    const src = (stage !== 'render' && work(stage)) || master;
    const a = path.join(dir, `${stage}-after.png`);
    ff('-ss', String(t), '-i', src, '-frames:v', '1', '-vf', `scale=-2:${H},format=rgb24`, a);
    fs.copyFileSync(before, path.join(dir, `${stage}-before.png`));
    ff('-i', before, '-i', a, '-filter_complex', 'hstack', path.join(dir, `${stage}-side.png`));
  }
  fs.rmSync(before);
  fs.rmSync(after, { force: true });
}

// ---- simulated run: the recorded events plus device, progress and frame steps in the picture stages
{
  const src = path.join(run, 'work', 'events.ndjson');
  const evs = fs.existsSync(src) ? fs.readFileSync(src, 'utf8').trim().split('\n').map((l) => JSON.parse(l)) : [];
  const out = [];
  const pieces = Math.max(edl.pieces.length, 4);
  const backends = { matte: ['remote:worker-gpu', 'matte/birefnet'], skin: ['gpu:integrated', 'skin/bilateral'], bokeh: ['remote:worker-gpu', 'depth/depth-anything'], render: ['gpu:integrated', 'encoder/vaapi'] };
  let t = 0;
  for (const e of evs) {
    if (e.type === 'run_start') t = e.t;
    if (e.type === 'done' && STAGES.includes(e.stage) && !out.some((x) => x.stage === e.stage && x.type === 'frame')) {
      const steps = pieces;
      const per = 1.2;
      const fps = 12 + 6 * Math.random();
      if (backends[e.stage]) out.push({ ...e, type: 'device', backend: backends[e.stage][0], engine: backends[e.stage][1], t: (t += 0.2) });
      for (let k = 0; k < steps; k++) {
        const tOut = ((k + 0.5) / steps) * runtime;
        const frames = Math.round(((k + 1) / steps) * runtime * (edl.out_fps || 30));
        out.push({ ...e, type: 'progress', piece: k, pieces: steps, frames, fps: Math.round(fps * 10) / 10, eta_s: Math.round(((steps - k - 1) * per) * 10) / 10, t: (t += per) });
        out.push({ ...e, type: 'frame', path: `work/live/${e.stage}.jpg`, kind: e.stage === 'matte' ? 'matte' : 'frame', t_out: Math.round(tOut * 1000) / 1000, piece: k, t: (t += 0.01) });
      }
      for (const k of ['secs', 'cache']) delete out[out.length - 1][k];
      out.push({ ...e, secs: Math.round(steps * per * 100) / 100, t: (t += 0.1) });
      continue;
    }
    const gap = Math.min(Math.max(e.t - (out.length ? evs[evs.indexOf(e) - 1]?.t ?? e.t : e.t), 0), 2.5);
    t += gap;
    out.push({ ...e, t });
  }
  // clean the copied fields that do not belong to each type, and renumber seq
  const keep = {
    device: ['backend', 'engine'], progress: ['piece', 'pieces', 'frames', 'fps', 'eta_s', 'message', 'fraction'],
    frame: ['path', 'kind', 't_out', 'piece'],
  };
  const common = ['schema', 'type', 'seq', 't', 'run', 'stage'];
  const final = out.map((e, i) => {
    const o = { ...e, seq: i, t: Math.round(e.t * 1000) / 1000 };
    if (keep[o.type]) for (const k of Object.keys(o)) if (!common.includes(k) && !keep[o.type].includes(k)) delete o[k];
    if (o.type === 'run_start') o.take = take, o.outdir = '.';
    return o;
  });
  fs.writeFileSync(path.join(drun, 'mock', 'sim-events.ndjson'), final.map((e) => JSON.stringify(e)).join('\n') + '\n');
  fs.writeFileSync(path.join(drun, 'work', 'events.ndjson'), final.map((e) => JSON.stringify(e)).join('\n') + '\n');
}

// ---- media
const mockJson = {};
if (MEDIA === 'copy') {
  fs.copyFileSync(master, path.join(drun, 'out', 'master.mp4'));
} else if (MEDIA.startsWith('ref:')) {
  mockJson.master = MEDIA.slice(4);
}
fs.writeFileSync(path.join(dest, 'mock.json'), JSON.stringify(mockJson, null, 1) + '\n');
console.log(`fixture written: ${dest}`);
