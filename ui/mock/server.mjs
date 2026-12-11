#!/usr/bin/env node
// A mock of `rushes serve` (docs/reference/serve-api.yaml) for UI development and tests. Same routes, envelopes,
// token rules and WebSocket behaviour, from a fixture root (see make-fixture.mjs) instead of running Rushes.
// A POST run replays the run's recorded events (mock/sim-events.ndjson) at --speed, with live frames.
//
//   node mock/server.mjs [--root DIR] [--port 8765] [--token T] [--speed 4] [--no-feedback] [--no-draft]
//                        [--no-open] [--ui DIR]
// Prints the ready line ({"url", "token", "port", ...}) on stdout, as `rushes serve` does.
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { WebSocketServer } from 'ws';
import { PROFILE_QUESTIONS, profileDraft, profileSlug, validateDraftBody, validateSaveBody } from './profile-builder.mjs';
import { statusProfile } from './status-profile.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..');
const argv = process.argv.slice(2);
const opt = (k, d) => {
  const i = argv.indexOf(k);
  return i >= 0 ? argv[i + 1] : d;
};
const ROOT = path.resolve(opt('--root', path.join(HERE, 'fixtures', 'root')));
// Paths shown to the page (take folders); --shown-root makes screenshots show a neutral path.
const SHOWN = opt('--shown-root', ROOT);
const PORT = Number(opt('--port', 8765));
const TOKEN = opt('--token', crypto.randomBytes(24).toString('base64url'));
const SPEED = Number(opt('--speed', 4));
const UI = path.resolve(opt('--ui', path.join(HERE, '..', 'dist')));
const CAPS = { feedback: !argv.includes('--no-feedback'), draft: !argv.includes('--no-draft'), open_folder: !argv.includes('--no-open') };
// --no-outputs: behave like an older serve, without the outputs listing and the out/ file endpoint (GUI3 added them).
const NO_OUTPUTS = argv.includes('--no-outputs');
// Like serve (GUI3): `frame_history` lists the kept live frames (#22 live scrub; serve keeps work/live/<stage>/<k>.jpg);
// `--no-frame-history` acts as an older serve. `--no-sched` drops the SCHED graph and lane fields the mock adds.
CAPS.frame_history = !argv.includes('--no-frame-history');
const SCHED = !argv.includes('--no-sched');
// Like serve (GUI3): outputs listing, frame history and feedback are live; `cam_corner` says camoverlay.corner is a
// reviewed key (rushes.setkeys.SAFE_SET_KEYS; it comes with the v03-cam branch). `--cam-corner` acts as a serve that
// has it, so the studio's corner pinning can be tested before it merges.
CAPS.outputs = !NO_OUTPUTS;
CAPS.cam_corner = argv.includes('--cam-corner');
// `signoff: true` on run / rerun (hands-on) arrives with a newer serve (capabilities.signoff); off unless --signoff.
if (argv.includes('--signoff')) CAPS.signoff = true;
// Home page (new project): a take folder, uploads, the bundled example, a take's own files. `--no-new-take` acts as
// an older serve without them (the home page then shows the copy-into-the-root hint only).
const NO_NEW = argv.includes('--no-new-take');
Object.assign(CAPS, { new_take: !NO_NEW, upload: !NO_NEW && !argv.includes('--no-upload'), example: !NO_NEW, source_media: !NO_NEW });
// --empty: a root with no takes at all (the first-run home page). The fixture root is still read for media.
const EMPTY = argv.includes('--empty');
// MOCK: profiles whose review.signoff is true (the real serve resolves the profile); `vlog` pauses for sign-off here.
const SIGNOFF_PROFILES = new Set(['vlog']);
const SAFE = /^[A-Za-z0-9][A-Za-z0-9._ -]*$/;

// ---------------------------------------------------------------- helpers
const env = (command, data, error = null) => ({ rushes_json: 1, command, ok: !error, data: error ? null : data, error, warnings: [] });
const err = (kind, message, fix, extra = {}) => ({ kind, message, fix, ...extra });
function send(res, status, body, headers = {}) {
  const b = JSON.stringify(body);
  res.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', ...headers });
  res.end(b);
}
const fail = (res, status, command, kind, message, fix, extra) => send(res, status, env(command, null, err(kind, message, fix, extra)));
const readJson = (p) => JSON.parse(fs.readFileSync(p, 'utf8'));
const exists = (p) => fs.existsSync(p);
function body(req) {
  return new Promise((resolve) => {
    let s = '';
    req.on('data', (c) => (s += c));
    req.on('end', () => {
      try {
        resolve(s ? JSON.parse(s) : {});
      } catch {
        resolve(null);
      }
    });
  });
}
function cookie(req, name) {
  for (const part of (req.headers.cookie ?? '').split(';')) {
    const [k, ...v] = part.trim().split('=');
    if (k === name) return decodeURIComponent(v.join('='));
  }
  return null;
}
// Like serve: the session cookie is per port, so two servers on one host do not share it.
const COOKIE = `rushes_t_${PORT}`;
// Like serve's Guard: the Host must be this server's address (421), a browser Origin must be its own (403, no CORS).
function guardHostOrigin(req) {
  const port = server.address()?.port ?? PORT;
  const hosts = new Set([`127.0.0.1:${port}`, `localhost:${port}`]);
  const host = String(req.headers.host ?? '').toLowerCase();
  if (!hosts.has(host)) return [421, "the Host header is not this server's address", "use the address the server printed (127.0.0.1 or its LAN address, with the port)"];
  const origin = req.headers.origin;
  if (origin !== undefined && !new Set([...hosts].map((h) => `http://${h}`)).has(String(origin).toLowerCase()))
    return [403, `Origin ${origin} is not allowed`, "load the UI from the server's own address"];
  return null;
}
function authed(req, url) {
  const h = req.headers.authorization ?? '';
  const given = h.startsWith('Bearer ') ? h.slice(7) : url.searchParams.get('t') ?? cookie(req, COOKIE);
  if (!given) return false;
  const a = Buffer.from(given);
  const b = Buffer.from(TOKEN);
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}
const runDir = (take, profile) => path.join(ROOT, take, '_rushes', profile);
function within(base, rel) {
  const p = path.resolve(base, rel);
  return p === base || p.startsWith(base + path.sep) ? p : null;
}
const MIME = { '.mp4': 'video/mp4', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.json': 'application/json', '.webmanifest': 'application/manifest+json', '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2', '.svg': 'image/svg+xml', '.ico': 'image/x-icon' };
function sendFile(req, res, file, extraHeaders = {}) {
  const st = fs.statSync(file);
  const type = MIME[path.extname(file).toLowerCase()] ?? 'application/octet-stream';
  const range = req.headers.range;
  const h = { 'Content-Type': type, 'Accept-Ranges': 'bytes', ...extraHeaders };
  if (range) {
    const m = /bytes=(\d*)-(\d*)/.exec(range);
    let start = m && m[1] ? Number(m[1]) : 0;
    let end = m && m[2] ? Number(m[2]) : st.size - 1;
    if (m && !m[1] && m[2]) (start = st.size - Number(m[2])), (end = st.size - 1);
    if (!m || start >= st.size || end < start) {
      res.writeHead(416, { 'Content-Range': `bytes */${st.size}` });
      return res.end();
    }
    end = Math.min(end, st.size - 1);
    res.writeHead(206, { ...h, 'Content-Range': `bytes ${start}-${end}/${st.size}`, 'Content-Length': end - start + 1 });
    return fs.createReadStream(file, { start, end }).pipe(res);
  }
  res.writeHead(200, { ...h, 'Content-Length': st.size });
  fs.createReadStream(file).pipe(res);
}

// ---------------------------------------------------------------- state
function listTakes() {
  const made = [...created.entries()]
    .filter(([, c]) => c.files.size)
    .map(([take, c]) => {
      const fs_ = [...c.files.values()];
      return { take, path: path.join(SHOWN, take), videos: fs_.filter((f) => f.kind === 'video').map((f) => f.name), sources: fs_.map((f) => ({ file: f.name, role: 'main', size: f.size, duration: 51, width: 1920, height: 1080, fps: 30, from: 'name' })), profiles: [], runs: [] };
    });
  if (EMPTY || !exists(ROOT)) return made;
  return [...made, ...diskTakes()];
}
function diskTakes() {
  return fs
    .readdirSync(ROOT, { withFileTypes: true })
    .filter((d) => d.isDirectory() && SAFE.test(d.name) && !d.name.startsWith('.'))
    .map((d) => {
      const dir = path.join(ROOT, d.name);
      const rr = path.join(dir, '_rushes');
      const profiles = exists(rr) ? fs.readdirSync(rr).filter((p) => fs.statSync(path.join(rr, p)).isDirectory()) : [];
      const videos = fs.readdirSync(dir).filter((f) => /\.(mp4|mov|mkv|m4v)$/i.test(f));
      const mock = exists(path.join(dir, 'mock.json')) ? readJson(path.join(dir, 'mock.json')) : {};
      if (!videos.length && mock.sources) videos.push(...mock.sources.map((x) => x.file));
      if (!videos.length && mock.master) videos.push(path.basename(mock.master));
      return {
        take: d.name,
        path: dir,
        videos,
        ...(mock.sources ? { sources: mock.sources } : {}),
        profiles,
        runs: profiles.map((p) => {
          const r = path.join(rr, p);
          const st = exists(path.join(r, 'state.json')) ? readJson(path.join(r, 'state.json')) : { stages: {} };
          const vals = Object.values(st.stages ?? {});
          const status = !vals.length ? 'none' : vals.some((s) => s.status === 'failed') ? 'failed' : vals.length >= 20 && vals.every((s) => ['done', 'skipped'].includes(s.status)) ? 'done' : 'partial';
          const live = [...runs.values()].find((x) => x.take === d.name && x.profile === p && ['running', 'paused'].includes(x.state));
          const replayed = !!mock.replay?.[p];
          const ats = vals.map((s) => Date.parse(s.at ?? '')).filter((x) => !Number.isNaN(x));
          return {
            profile: p, outdir: r, status, master: exists(path.join(r, 'out', 'master.mp4')) || (!!mock.master && !replayed), draft: (!!mock.draft && !replayed) || exists(path.join(r, 'work', 'draft', 'draft.mp4')), running: live?.run_id ?? null,
            // like serve: when the run folder last changed (epoch seconds)
            ...(NO_OUTPUTS ? {} : { updated: live ? live.started : ats.length ? Math.max(...ats) / 1000 : null }),
          };
        }),
      };
    });
}

const runs = new Map(); // run_id -> run
const streams = new Map(); // take/profile -> {events, sockets:Set, liveCount: {stage: k}}
const feedback = new Map(); // take/profile -> feedback
const signoffs = new Map(); // take/profile -> groups

function stream(take, profile) {
  const k = `${take}/${profile}`;
  if (!streams.has(k)) {
    const f = path.join(runDir(take, profile), 'work', 'events.ndjson');
    const recorded = exists(f) ? fs.readFileSync(f, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l)) : [];
    const events = withAgent(recorded).map(({ _hold, ...e }, i) => schedFields({ ...e, seq: i }));
    const s = { take, profile, events: [], sockets: new Set(), liveCount: {}, kept: {}, keptStill: {} };
    for (const e of events) keep(s, e, take, profile, false); // recorded: `kept` as the engine wrote it, never invented
    s.events = events;
    streams.set(k, s);
  }
  return streams.get(k);
}
// A frame event carries `kept` (events.py): its index among the stage's kept frames in this run (from 0, at most
// KEEP_MAX; a new run starts over), and the engine keeps a copy of the latest frame as work/live/<stage>/<k>.jpg.
// Recorded events carry `kept` as the engine wrote it (`engine` false: nothing is invented). A simulated run plays
// the engine (`engine` true): it numbers its frames the same way. The picture of kept frame k is the still the latest
// frame showed at that event (FIXTURE-ONLY: the mock has a few stills per stage), recorded once, never computed
// from k.
const KEEP_MAX = 600;
function liveStills(take, profile, stage) {
  const dir = path.join(runDir(take, profile), 'mock', 'live', stage);
  return exists(dir) ? fs.readdirSync(dir).filter((x) => x.endsWith('.jpg')).sort((a, b) => parseInt(a) - parseInt(b)).map((x) => path.join(dir, x)) : [];
}
function keep(s, e, take, profile, engine) {
  if (e.type === 'run_start') {
    s.kept = {};
    s.keptStill = {};
  }
  if (e.type !== 'frame') return;
  s.liveCount[e.stage] = (s.liveCount[e.stage] ?? -1) + 1;
  if (engine && e.kept === undefined && (s.kept[e.stage] ?? 0) < KEEP_MAX) e.kept = s.kept[e.stage] ?? 0;
  if (!Number.isInteger(e.kept)) return;
  s.kept[e.stage] = e.kept + 1;
  const stills = liveStills(take, profile, e.stage);
  if (stills.length) (s.keptStill[e.stage] ??= {})[e.kept] = stills[s.liveCount[e.stage] % stills.length];
}
function emit(s, e) {
  keep(s, e, s.take, s.profile, true);
  s.events.push(e);
  for (const ws of s.sockets) if (ws.readyState === 1) ws.send(JSON.stringify(e));
}

function simEvents(take, profile) {
  // A profile listed under mock.json "replay" replays another profile's recorded events (an interrupted older run).
  const from = readMock(take).replay?.[profile] ?? profile;
  const f = path.join(runDir(take, from), 'mock', 'sim-events.ndjson');
  const g = path.join(runDir(take, from), 'work', 'events.ndjson');
  const src = exists(f) ? f : g;
  return exists(src) ? fs.readFileSync(src, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l)) : [];
}

const AGENT = exists(path.join(HERE, 'fixtures', 'agent-events.json')) ? readJson(path.join(HERE, 'fixtures', 'agent-events.json')) : {};
// Fixture agent-mind events go in right after their stage starts, until the backend emits its own.
function withAgent(evs) {
  if (evs.some((e) => ['now', 'decided', 'considering'].includes(e.type))) return evs;
  return evs.flatMap((e) => (e.type === 'start' && Array.isArray(AGENT[e.stage]) ? [e, ...AGENT[e.stage].map((x) => ({ schema: e.schema, run: e.run, seq: e.seq, ...x, stage: e.stage, t: e.t }))] : [e]));
}

function startRun(take, profile, argvList, filter) {
  let evs = withAgent(simEvents(take, profile));
  if (!evs.length) return null;
  if (filter) {
    const start = evs.find((e) => e.type === 'run_start');
    const body = evs.filter((e) => e.stage && filter.includes(e.stage));
    const end = evs.find((e) => e.type === 'run_end');
    evs = [{ ...start, stages: filter }, ...body, end];
  }
  const id = `${new Date().toISOString().replace(/[-:]/g, '').slice(0, 15)}-${crypto.randomBytes(4).toString('hex')}`;
  const run = { run_id: id, state: 'running', take, profile, argv: argvList, pid: 40000 + runs.size, started: Date.now() / 1000, ended: null, exit_code: null, events_run: id, last_event: null, envelope: null, stderr_tail: '', _evs: evs, _i: 0, _timer: null, _t0: evs[0]?.t ?? 0 };
  runs.set(id, run);
  const s = stream(take, profile);
  s.events = [];
  s.liveCount = {};
  const step = () => {
    if (run.state !== 'running') return;
    const e = run._evs[run._i];
    if (!e) return finish(run, 'done', true);
    const { _hold, ...rest } = e;
    const out = schedFields({ ...rest, run: id, seq: run._i, t: Date.now() / 1000 });
    if (out.type === 'run_start') out.take = take;
    if (out.type === 'run_end' && filter) out.failed = null;
    emit(s, out);
    run.last_event = out;
    run._i++;
    const next = run._evs[run._i];
    if (!next) return finish(run, 'done', out.ok !== false);
    // _hold (fixture agent events): seconds of wall time to stay on this event, so a choice can be seen and answered.
    const dt = typeof e._hold === 'number' ? e._hold : Math.max(0, Math.min(next.t - e.t, 3)) / SPEED;
    run._timer = setTimeout(step, dt * 1000);
  };
  run._step = step;
  setTimeout(step, 50);
  return run;
}
function finish(run, state, ok) {
  run.state = state;
  run.ended = Date.now() / 1000;
  run.exit_code = ok ? 0 : 1;
  run.envelope = env('run', { take: run.take, profile: run.profile }, ok ? null : err(state === 'cancelled' ? 'interrupted' : 'stage_failed', `run ${state}`, 'run it again'));
}
const view = (r) => Object.fromEntries(Object.entries(r).filter(([k]) => !k.startsWith('_')));

function defaultSignoff(take, profile) {
  const k = `${take}/${profile}`;
  if (!signoffs.has(k)) {
    const f = path.join(runDir(take, profile), 'mock', 'signoff.json');
    const groups = exists(f)
      ? readJson(f).groups
      : [
          ['cut', ['ingest', 'analyze', 'transcribe', 'retakes', 'plan', 'cut', 'scan']],
          ['look', ['picture', 'audio', 'matte', 'skin', 'bokeh', 'camoverlay']],
          ['package', ['graphics', 'captions']],
        ].map(([group, stages], i) => ({ group, stages, missing: [], state: 'unsigned', changed: [], drafts_changed: [], at: null, note: '', sample: '', can_sign: i === 0 }));
    signoffs.set(k, groups);
  }
  return signoffs.get(k);
}
function signoffData(take, profile, signed = null) {
  const groups = defaultSignoff(take, profile);
  groups.forEach((g, i) => (g.can_sign = groups.slice(0, i).every((x) => x.state === 'signed')));
  return { path: path.join(runDir(take, profile), 'signoff.json'), enforced: SIGNOFF_PROFILES.has(profile), signed, groups };
}

// ---------------------------------------------------------------- SCHED lanes (MOCK-ONLY until SCHED merges)
// serve passes `lane` / `waits_on` through as the engine writes them (events and state.json, `rushes status`); it
// adds none of its own. The engine fields come with SCHED (v03-sched); the lane ids and waits below are the mock's
// guess, for the UI to show.
const MOCK_LANES = { matte: 'worker-5080', skin: 'worker-5080', bokeh: 'worker-5080', render: 'local-vaapi', thumbnails: 'local-vaapi', shorts: 'local-vaapi' };
const MOCK_WAITS = { matte: ['analyze'], skin: ['matte'], bokeh: ['matte', 'worker-5080 busy'], camoverlay: ['bokeh'], render: ['captions', 'camoverlay'], qa: ['render'], package: ['render'], thumbnails: ['render'], shorts: ['render'] };
const MOCK_DEPS = {
  ingest: [], analyze: ['ingest'], transcribe: ['ingest'], retakes: ['transcribe'], plan: ['analyze', 'retakes'],
  cut: ['plan'], scan: ['ingest'], picture: ['cut', 'scan'], audio: ['cut'], matte: ['picture'], skin: ['picture'],
  bokeh: ['matte'], moves: ['picture'], camoverlay: ['matte'], graphics: ['cut'], captions: ['cut'], sfx: ['audio'],
  render: ['audio', 'bokeh', 'camoverlay', 'graphics', 'captions'], qa: ['render'], package: ['render'],
  thumbnails: ['render'], shorts: ['render'],
};
const laneOf = (stage) => MOCK_LANES[stage] ?? 'local-cpu';
const depsFor = (stages) => {
  const selected = new Set(stages);
  const ancestors = (stage, found = new Set()) => {
    for (const dep of MOCK_DEPS[stage] ?? []) if (!found.has(dep)) ancestors(dep, found.add(dep));
    return found;
  };
  return Object.fromEntries(stages.map((stage) => [stage, [...ancestors(stage)].filter((dep) => selected.has(dep)).sort()]));
};
function schedFields(e) {
  if (!SCHED) return e;
  if (e.type === 'run_start') return { ...e, mode: 'dag', deps: depsFor(e.stages) };
  if (e.type !== 'progress' || !e.stage) return e;
  return { ...e, lane: laneOf(e.stage), waits_on: [] };
}
function schedStatus(st) {
  if (!SCHED) return st;
  const stages = {};
  for (const [n, v] of Object.entries(st.stages ?? {})) stages[n] = { ...v, lane: laneOf(n), waits_on: MOCK_WAITS[n] ?? [] };
  return { ...st, stages, schedule: { mode: 'dag', deps: depsFor(Object.keys(stages)) } };
}
// ---------------------------------------------------------------- routes
const routes = [];
const route = (method, pattern, fn) => routes.push({ method, re: new RegExp(`^${pattern.replace(/\{(\w+)\}/g, '(?<$1>[^/]+)')}$`), fn });

// serve's _kept_frames: the frame events of the stage with `kept`, in the latest run, oldest first.
function keptFrames(take, profile, stage) {
  const s = stream(take, profile);
  const evs = s.events;
  const start = evs.findLastIndex((e) => e.type === 'run_start');
  // each only while its file is there (serve: work/live/<stage>/<k>.jpg; here the still recorded for it)
  return evs.slice(Math.max(0, start)).filter((e) => e.type === 'frame' && e.stage === stage && Number.isInteger(e.kept) && s.keptStill[stage]?.[e.kept]).map((e) => ({ k: e.kept, seq: e.seq, t_out: e.t_out ?? null, piece: e.piece ?? null, kind: e.kind }));
}
// Like serve: #22 frame history, the kept live frames of a stage, listed (envelope) and served by index.
route('GET', '/api/takes/{take}/frames', (req, res, p, url) => {
  if (!takeOk(res, p.take, prof(url))) return;
  if (!CAPS.frame_history) return fail(res, 501, 'serve frames', 'usage', 'frame history is not available yet (GUI2 ask)', 'use the live frame');
  const stage = url.searchParams.get('stage') ?? '';
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(stage)) return fail(res, 400, 'serve frames', 'usage', `stage ${JSON.stringify(stage)}`, '?stage=<a stage name>, e.g. matte');
  send(res, 200, env('serve frames', { stage, frames: keptFrames(p.take, prof(url), stage) }));
});
route('GET', '/media/{take}/{profile}/live/{stage}/{file}', (req, res, p) => {
  if (!takeOk(res, p.take, p.profile)) return;
  if (!CAPS.frame_history) return fail(res, 404, 'serve media', 'usage', 'no frame history', 'use the live frame');
  const m = /^(\d{1,6})\.jpg$/.exec(p.file);
  // like serve: exactly the frame kept as k in this run (its recorded still), else 404
  const still = m && keptFrames(p.take, p.profile, p.stage).some((f) => f.k === Number(m[1])) ? stream(p.take, p.profile).keptStill[p.stage][Number(m[1])] : null;
  if (!still) return fail(res, 404, 'serve media', 'usage', `not found: kept frame ${p.file.replace(/\.jpg$/, '')} of ${p.stage}`, 'list them with GET /api/takes/{take}/frames?stage=');
  sendFile(req, res, still, { 'Cache-Control': 'no-store' });
});

// First-run profile builder. The mock keeps saves in memory, but uses the real API's question and response shapes.
const mockProfiles = new Map();
route('GET', '/api/profile/questions', (req, res) => send(res, 200, env('profile questions', PROFILE_QUESTIONS)));
route('POST', '/api/profile/draft', async (req, res) => {
  const b = await body(req);
  if (!b) return fail(res, 400, 'profile draft', 'usage', 'bad JSON', 'send a JSON body');
  const draft = validateDraftBody(b);
  if (draft.error) return fail(res, 400, 'profile draft', 'usage', draft.error, 'send an object of profile answers');
  send(res, 200, env('profile draft', profileDraft(draft.answers)));
});
route('POST', '/api/profile/save', async (req, res) => {
  const b = await body(req);
  if (!b) return fail(res, 400, 'profile save', 'usage', 'bad JSON', 'send a JSON body');
  const save = validateSaveBody(b);
  if (save.error) return fail(res, 400, 'profile save', 'usage', save.error, 'send answers and overwrite only');
  const { answers } = save;
  const draft = profileDraft(answers);
  if (draft.errors.length) return fail(res, 400, 'profile save', 'usage', draft.errors[0], 'fix the profile answers and preview them again');
  const slug = profileSlug(answers.name);
  if (mockProfiles.has(slug) && !save.overwrite) return fail(res, 409, 'profile save', 'locked', `Profile '${slug}' already exists`, 'send "overwrite": true to replace it');
  mockProfiles.set(slug, draft.toml);
  send(res, 200, env('profile save', { path: path.join(ROOT, '.config', 'rushes', 'profiles', `${slug}.toml`), name: slug }));
});

// ---------------------------------------------------------------- new project (POST /api/takes, files, upload, example)
// Takes made through the API live in memory (`created`): the fixture root on disk is never written.
const MEDIA_RE = /\.(mp4|mov|mkv|webm|m4v|avi|mts|wav|flac|m4a|mp3|aac|ogg|opus)$/i;
const kindOf = (n) => (/\.(wav|flac|m4a|mp3|aac|ogg|opus)$/i.test(n) ? 'audio' : 'video');
function nameProblem(n) {
  if (typeof n !== 'string' || !SAFE.test(n) || n.length > 128) return 'use letters, digits, spaces, dots, dashes and underscores (at most 128)';
  if (/[. ]$/.test(n)) return 'a name cannot end with a dot or a space';
  if (['profiles', 'example'].includes(n.toLowerCase())) return `${n} is reserved`;
  return '';
}
const takeExists = (t) => created.has(t) || (!EMPTY && exists(path.join(ROOT, t)));
function filesOf(take) {
  if (created.has(take)) return [...created.get(take).files.values()];
  const dir = path.join(ROOT, take);
  const mock = readMock(take);
  const disk = fs.readdirSync(dir).filter((f) => MEDIA_RE.test(f)).map((f) => ({ name: f, size: fs.statSync(path.join(dir, f)).size, mtime: fs.statSync(path.join(dir, f)).mtimeMs / 1000, kind: kindOf(f) }));
  const listed = (mock.sources ?? []).map((x) => ({ name: x.file, size: 734003200, mtime: 1765000000, kind: kindOf(x.file) }));
  const master = !disk.length && !listed.length && mock.master ? [{ name: path.basename(mock.master), size: fs.statSync(path.resolve(REPO, mock.master)).size, mtime: 1765000000, kind: 'video' }] : [];
  return [...disk, ...listed, ...master, ...(overlay.get(take) ?? [])];
}
const overlay = new Map(); // take on disk -> uploaded files (kept in memory)
const created = new Map(); // take -> {files: Map(name -> file)}
route('GET', '/api/profiles', (req, res) => {
  const base = PROFILE_QUESTIONS.find((q) => q.id === 'base_profile')?.choices ?? ['talking-head'];
  send(res, 200, env('profile list', [...base.map((n) => ({ name: n, description: '' })), ...[...mockProfiles.keys()].map((n) => ({ name: n, description: 'Saved from the profile builder' }))]));
});
route('POST', '/api/takes', async (req, res) => {
  if (NO_NEW) return fail(res, 405, 'serve', 'usage', 'not found', 'see docs/reference/serve-api.yaml');
  const b = await body(req);
  if (!b) return fail(res, 400, 'serve take new', 'usage', 'bad JSON', 'send a JSON body');
  const unknown = Object.keys(b).filter((k) => !['name', 'exist_ok'].includes(k));
  if (unknown.length) return fail(res, 400, 'serve take new', 'usage', `unknown field ${unknown[0]}`, 'send name and exist_ok only');
  const bad = nameProblem(b.name);
  if (bad) return fail(res, 400, 'serve take new', 'usage', `take name ${JSON.stringify(b.name)}: ${bad}`, 'pick a simple folder name');
  if (takeExists(b.name)) {
    if (b.exist_ok === true) return send(res, 200, env('serve take new', { take: b.name, path: path.join(SHOWN, b.name), created: false }));
    return fail(res, 409, 'serve take new', 'locked', `a folder called ${b.name} already exists`, 'pick another name, or send "exist_ok": true to use the existing folder');
  }
  created.set(b.name, { files: new Map() });
  send(res, 201, env('serve take new', { take: b.name, path: path.join(SHOWN, b.name), created: true }));
});
route('POST', '/api/takes/example', (req, res) => {
  if (!CAPS.example) return fail(res, 501, 'serve example', 'usage', 'the bundled sample take is not in this install', 'rushes examples list');
  if (EMPTY && !created.has('sample-take')) {
    created.set('sample-take', { files: new Map([['take.mp4', { name: 'take.mp4', size: 922378, mtime: Date.now() / 1000, kind: 'video' }], ['transcript.json', null]].filter(([, v]) => v)) });
    return send(res, 201, env('serve example', { take: 'sample-take', path: path.join(SHOWN, 'sample-take'), created: true }));
  }
  send(res, 200, env('serve example', { take: 'sample-take', path: path.join(SHOWN, 'sample-take'), created: false }));
});
route('GET', '/api/takes/{take}/files', (req, res, p) => {
  if (NO_NEW) return fail(res, 404, 'serve', 'usage', 'not found', 'see docs/reference/serve-api.yaml');
  if (!takeOk(res, p.take)) return;
  const files = filesOf(p.take).sort((a, b) => a.name.localeCompare(b.name));
  send(res, 200, env('serve take files', { take: p.take, path: path.join(SHOWN, p.take), files, other: 0 }));
});
route('PUT', '/api/takes/{take}/upload/{name}', async (req, res, p) => {
  if (!CAPS.upload) return fail(res, 404, 'serve', 'usage', 'not found', 'see docs/reference/serve-api.yaml');
  if (!takeOk(res, p.take)) return;
  if (nameProblem(p.name) || !MEDIA_RE.test(p.name)) return fail(res, 400, 'serve upload', 'usage', `file name ${JSON.stringify(p.name)}`, 'upload video or audio files with simple names');
  if (filesOf(p.take).some((f) => f.name === p.name)) return fail(res, 409, 'serve upload', 'locked', `${p.name} is already in ${p.take}`, 'rename the file, or remove the one in the folder');
  let size = 0;
  for await (const c of req) size += c.length;
  const f = { name: p.name, size, mtime: Date.now() / 1000, kind: kindOf(p.name) };
  if (created.has(p.take)) created.get(p.take).files.set(p.name, f);
  else overlay.set(p.take, [...(overlay.get(p.take) ?? []), f]);
  send(res, 201, env('serve upload', { take: p.take, file: p.name, size }));
});
// MOCK-ONLY test hook: a file copied into a take folder by hand (call again with a larger size: still copying).
route('POST', '/__mock/drop', async (req, res) => {
  const b = (await body(req)) ?? {};
  if (!created.has(b.take)) return fail(res, 404, 'mock', 'usage', 'no such created take', 'POST /api/takes first');
  created.get(b.take).files.set(b.name, { name: b.name, size: b.size ?? 1000, mtime: Date.now() / 1000, kind: kindOf(b.name) });
  send(res, 200, env('mock drop', { ok: true }));
});
// A take's own files (capability source_media): the fixture has one real file, the sample take's take.mp4; any other
// source is a 404 (the UI then shows the facts instead of a picture). The poster is a recorded still.
route('GET', '/media/{take}/source/{name}/poster.jpg', (req, res, p) => {
  if (!CAPS.source_media || !takeOk(res, p.take)) return;
  if (!filesOf(p.take).some((f) => f.name === p.name && f.kind === 'video')) return fail(res, 404, 'serve media', 'usage', 'no video stream', 'a video file of the take');
  const still = path.join(HERE, 'fixtures', 'root', 'sample-take', '_rushes', 'talking-head', 'mock', 'live', 'render', '0.jpg');
  if (p.take !== 'sample-take' || !exists(still)) return fail(res, 404, 'serve media', 'usage', 'no poster', 'needs ffmpeg');
  sendFile(req, res, still, { 'Cache-Control': 'no-store' });
});
route('GET', '/media/{take}/source/{name}', (req, res, p) => {
  if (!CAPS.source_media || !takeOk(res, p.take)) return;
  const f = path.join(REPO, 'examples', 'sample-take', 'take.mp4');
  if (p.take !== 'sample-take' || p.name !== 'take.mp4' || !exists(f)) return fail(res, 404, 'serve media', 'usage', `no source ${p.name}`, 'a video file of the take');
  sendFile(req, res, f, { 'Cache-Control': 'no-store' });
});

route('GET', '/api/contract', (req, res) => {
  const loop = ['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(req.socket.remoteAddress);
  send(res, 200, env('contract', { rushes_json: 1, serve: { capabilities: { ...CAPS, open_folder: CAPS.open_folder && loop } }, commands: {} }));
});
route('GET', '/api/takes', (req, res) => send(res, 200, env('serve takes', listTakes())));
route('GET', '/api/runs', (req, res) => send(res, 200, env('serve runs', [...runs.values()].reverse().map(view))));
route('GET', '/api/runs/{id}', (req, res, p) => {
  const r = runs.get(p.id);
  return r ? send(res, 200, env('serve runs', view(r))) : fail(res, 404, 'serve runs', 'usage', `no run ${p.id}`, 'GET /api/runs lists the runs');
});
route('POST', '/api/runs/{id}/{action}', (req, res, p) => {
  const r = runs.get(p.id);
  if (!r) return fail(res, 404, 'serve runs', 'usage', `no run ${p.id}`, 'GET /api/runs lists the runs');
  if (!['cancel', 'pause', 'resume'].includes(p.action)) return fail(res, 404, 'serve runs', 'usage', 'unknown action', 'cancel, pause or resume');
  if (!['running', 'paused'].includes(r.state)) return fail(res, 409, 'serve runs', 'usage', `the run already ended (${r.state})`, 'start a new run');
  if (p.action === 'pause') {
    r.state = 'paused';
    clearTimeout(r._timer);
  } else if (p.action === 'resume') {
    r.state = 'running';
    r._step();
  } else {
    clearTimeout(r._timer);
    const s = stream(r.take, r.profile);
    const cur = r.last_event?.stage;
    const base = { schema: 'rushes.event/1', run: r.run_id, t: Date.now() / 1000 };
    if (cur && r.last_event.type !== 'done') emit(s, { ...base, type: 'error', seq: r._i++, stage: cur, kind: 'interrupted', message: 'cancelled', fix: 'run it again', secs: 0 });
    emit(s, { ...base, type: 'run_end', seq: r._i++, stage: null, ok: false, failed: cur ?? null, secs: 0 });
    finish(r, 'cancelled', false);
  }
  send(res, 200, env('serve runs', view(r)));
});

function takeOk(res, take, profile = 'talking-head') {
  if (!SAFE.test(take) || !(created.has(take) || (!EMPTY && exists(path.join(ROOT, take))))) {
    fail(res, 404, 'serve', 'usage', `no take ${take}`, 'GET /api/takes lists the takes');
    return false;
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(profile)) {
    fail(res, 404, 'serve', 'usage', 'bad profile', 'a profile name');
    return false;
  }
  return true;
}
const prof = (url) => url.searchParams.get('profile') ?? 'talking-head';

route('GET', '/api/takes/{take}/status', (req, res, p, url) => {
  const profile = statusProfile(ROOT, runs, p.take, url);
  if (!takeOk(res, p.take, profile)) return;
  const f = path.join(runDir(p.take, profile), 'state.json');
  return exists(f) ? send(res, 200, env('status', schedStatus(readJson(f)))) : fail(res, 404, 'status', 'usage', 'no run yet', `rushes run ${p.take}`);
});
// The same reviewed keys as serve (rushes.setkeys.SAFE_SET_KEYS; tests/test_ui_mock_keys.py keeps them equal).
const MOCK_SAFE_SET = new Set([...readJson(path.join(HERE, 'safe-set-keys.json')), ...(CAPS.cam_corner ? ['camoverlay.corner'] : [])]);
// Run / rerun bodies take these keys and nothing else: an unknown key is a 400, never silently dropped (the
// behaviour asked of serve, so an older serve cannot quietly ignore `signoff`).
const RUN_KEYS = ['profile', 'from', 'to', 'only', 'set', 'force', 'no_signoff', 'tier', 'height'];
async function startFrom(req, res, p, filterFn) {
  const b = await body(req);
  if (!b) return fail(res, 400, 'serve run', 'usage', 'bad JSON', 'send a JSON body');
  const allowed = new Set([...RUN_KEYS, ...(CAPS.signoff ? ['signoff'] : []), ...(filterFn.rerun ? ['stage'] : [])]);
  const unknown = Object.keys(b).filter((k) => !allowed.has(k));
  if (unknown.length) return fail(res, 400, 'serve run', 'usage', `unknown key ${unknown.join(', ')}`, `the run body takes ${[...allowed].join(', ')}`);
  if ('signoff' in b && b.signoff !== true) return fail(res, 400, 'serve run', 'usage', `signoff ${JSON.stringify(b.signoff)}`, '"signoff": true, or "no_signoff": true to render without');
  if (b.signoff && b.no_signoff) return fail(res, 400, 'serve run', 'usage', 'signoff and no_signoff together', 'send one of them');
  const profile = b.profile ?? 'talking-head';
  if (!takeOk(res, p.take, profile)) return;
  if (b.tier === 'draft' && !CAPS.draft) return fail(res, 501, 'serve run', 'usage', 'draft renders are not available yet (R1)', 'run the full tier');
  const busy = [...runs.values()].find((x) => x.take === p.take && x.profile === profile && ['running', 'paused'].includes(x.state));
  if (busy) return fail(res, 409, 'run', 'locked', 'another run holds the run folder', `wait for run ${busy.run_id} or cancel it`);
  // Like serve: `set` takes only reviewed keys (rushes.setkeys.SAFE_SET_KEYS); this is the subset the UI sends.
  const bad = (b.set ?? []).map((x) => String(x).split('=')[0]).find((k) => !MOCK_SAFE_SET.has(k));
  if (bad) return fail(res, 400, 'serve run', 'usage', `--set ${bad} is not allowed here`, 'use a reviewed key (rushes.setkeys)');
  if (b.tier === 'draft') {
    // R1: a draft run streams no events; it is polled through GET /api/runs/{id}.
    if (['from', 'to', 'only', 'no_signoff'].some((k) => b[k] != null)) return fail(res, 400, 'serve run', 'usage', 'a draft run takes no from/to/only/no_signoff', 'send tier, height and set only');
    const id = `${new Date().toISOString().replace(/[-:]/g, '').slice(0, 15)}-${crypto.randomBytes(4).toString('hex')}`;
    const d = { run_id: id, state: 'running', take: p.take, profile, argv: ['run', p.take, '--profile', profile, '--tier', 'draft'], pid: 40000 + runs.size, started: Date.now() / 1000, ended: null, exit_code: null, events_run: null, last_event: null, envelope: null, stderr_tail: '' };
    runs.set(id, d);
    setTimeout(() => finish(d, 'done', true), 2000 / Math.max(1, SPEED / 4));
    return send(res, 202, env('serve run', view(d)));
  }
  const r = startRun(p.take, profile, ['run', p.take, '--profile', profile], filterFn(b));
  if (!r) return fail(res, 400, 'serve run', 'usage', 'this fixture has no events to replay', 'build it with make-fixture.mjs');
  send(res, 202, env('serve run', view(r)));
}
route('POST', '/api/takes/{take}/run', (req, res, p) => startFrom(req, res, p, (b) => b.only ?? null));
route('POST', '/api/takes/{take}/rerun', (req, res, p) => startFrom(req, res, p, Object.assign((b) => [b.stage], { rerun: true })));

// FIXTURE-ONLY: the CC0 sample take has no face, so its run placed no graphic and no camera overlay. For #20
// (Arrange) the mock adds one lower third and one camera overlay in the review pack's own shape (ids follow
// rushes.decision-id/1); `--no-arrange` serves the pack as recorded.
const ARRANGE = !argv.includes('--no-arrange');
function arrangeFixture(pack) {
  if (!ARRANGE || pack.graphics?.length || pack.overlays?.length) return pack;
  // and one punch-in (the moves stage's shape, with its framing) so the crop can be dragged
  const m = { id: 'move:5d1e7c3a90', rev: '2b7f4c1d', n: 1, anchor: 'take', key: ['punch-in', 'main', 9200], kind: 'punch-in', out0: 8.6, out1: 12.4, src: 9.2, scale0: 1.18, scale1: 1.18, ease: 'hold', reason: '1.18x punch-in at the jump cut: covers the jump cut', ref: 'move:5d1e7c3a90', stale: false, centre: [[0.5, 0.42], [0.5, 0.42]] };
  const g = { id: 'graphic:lower-third:4a7c19e2b0', rev: '1f0c2a9e', n: 1, anchor: 'take', key: ['lower-third', { sid: 0 }], kind: 'lower-third', template: 'lower-third', params: { name: 'Sample Speaker', title: 'Example take' }, out0: 0.5, out1: 6.5, f0: 15, f1: 195, src: 0.8, box: { x: 0.04, y: 0.74, w: 0.36, h: 0.14 }, stale: false };
  const o = { id: 'overlay:camoverlay:9b3e2d7a41', rev: '6c2d8e10', n: 1, anchor: 'take', key: ['camoverlay', 'camoverlay', 0], kind: 'camoverlay', owner: 'camoverlay', out0: 0, out1: pack.runtime, src0: 0.3, src1: 51, box: { x: 0.755, y: 0.6, w: 0.22, h: 0.375 }, stale: false };
  return { ...pack, graphics: [g], overlays: [o], moves: [m], counts: { ...pack.counts, graphics: 1, overlays: 1, moves: 1 } };
}
route('GET', '/api/takes/{take}/review-pack', (req, res, p, url) => {
  if (!takeOk(res, p.take, prof(url))) return;
  const f = path.join(runDir(p.take, prof(url)), 'work', 'draft', 'review.json');
  return exists(f) ? send(res, 200, env('review-pack', arrangeFixture(readJson(f)))) : fail(res, 400, 'review-pack', 'usage', 'no work/edl.json yet', `rushes run ${p.take} --to cut`);
});
const fbKey = (p) => p.take; // like serve: one feedback file per take (<take>/feedback.json), whatever the profile
const notYet = (res, cmd) => fail(res, 501, cmd, 'usage', 'feedback is not available yet (R3)', 'it comes with the R3 feedback step');
// The rushes.feedback/1 shape (schema/artifacts/feedback.json), checked as strictly as the real file: no unknown keys.
const FB_ID = /^(cut|removed|chapter|caption|move|music|ambience|sfx|graphic:[a-z0-9-]+|overlay:[a-z0-9-]+):[0-9a-f]{7,}(-[0-9]+)?$/;
const FB_DEC_KEYS = new Set(['id', 'action', 'rev', 'key', 'text', 'title', 'params', 'hold', 'place', 'note']);
const FB_PLACES = new Set(['top-left', 'top-right', 'bottom-left', 'bottom-right', 'top-center', 'bottom-center', 'center']);
const FB_CHANGE = { caption: ['text'], chapter: ['title'], graphic: ['params', 'hold', 'place'], overlay: ['params'], move: ['params'] };
// rushes.feedback.move_params_errors: a move's framing is {centre: [x, y] (0-1), scale (1-3)}
const MOVE_SCALE_MAX = 3;
function moveParamsErrors(p) {
  if (!p || typeof p !== 'object' || Array.isArray(p) || !Object.keys(p).length) return ['params must name centre and/or scale'];
  const errs = Object.keys(p).filter((k) => !['centre', 'scale'].includes(k)).map((k) => `params.${k} is not a move's framing`);
  const num = (v) => typeof v === 'number' && Number.isFinite(v);
  if ('centre' in p && !(Array.isArray(p.centre) && p.centre.length === 2 && p.centre.every((v) => num(v) && v >= 0 && v <= 1))) errs.push('params.centre must be [x, y], each 0-1');
  if ('scale' in p && !(num(p.scale) && p.scale >= 1 && p.scale <= MOVE_SCALE_MAX)) errs.push(`params.scale must be a number 1-${MOVE_SCALE_MAX}`);
  return errs;
}
function feedbackErrors(b, pack = null) {
  const errs = [];
  if (!b || typeof b !== 'object') return ['not an object'];
  for (const k of Object.keys(b)) if (!['schema', 'decisions', 'notes', 'text', 'profile'].includes(k)) errs.push(`unknown key ${k}`);
  // rushes.feedback.profile_errors: per-take profile values, reviewed keys only (the captions band: captions.position)
  if (b.profile !== undefined) {
    if (!b.profile || typeof b.profile !== 'object' || Array.isArray(b.profile)) errs.push('profile must be an object');
    else for (const k of Object.keys(b.profile)) if (!MOCK_SAFE_SET.has(k)) errs.push(`profile: ${k}: not a profile key a take may set`);
    if (typeof b.profile?.['captions.position'] === 'number' && !(b.profile['captions.position'] >= 0.1 && b.profile['captions.position'] <= 0.98)) errs.push('profile: captions.position must be 0.1-0.98');
  }
  const seen = new Set();
  if (b.schema !== undefined && b.schema !== 'rushes.feedback/1') errs.push('schema must be rushes.feedback/1');
  const ids = pack ? new Map(Object.values(pack).filter(Array.isArray).flat().filter((x) => x && typeof x.id === 'string').map((x) => [x.id, x])) : null;
  for (const [i, d] of (b.decisions ?? []).entries()) {
    const entry = ids?.get(d.id);
    // like serve (feedback.save): with a pack, each id must be one of it (without one, apply checks later)
    if (ids && !entry) errs.push(`decision ${i}: unknown decision id ${JSON.stringify(d.id)}`);
    for (const k of Object.keys(d)) if (!FB_DEC_KEYS.has(k)) errs.push(`decision ${i}: unknown key ${k}`);
    if (seen.has(d.id)) errs.push(`decision ${d.id} appears twice`);
    seen.add(d.id);
    if (!FB_ID.test(d.id ?? '')) errs.push(`decision ${i}: id ${d.id} is not a review-pack id`);
    if (!['approve', 'reject', 'change'].includes(d.action)) errs.push(`decision ${i}: action ${d.action}`);
    if (d.place !== undefined && !FB_PLACES.has(d.place)) errs.push(`decision ${i}: place ${d.place}`);
    const given = ['text', 'title', 'params', 'hold', 'place'].filter((f) => f in d);
    if (d.action === 'change') {
      const allowed = FB_CHANGE[String(d.id).split(':', 1)[0]] ?? [];
      if (!given.length || given.some((f) => !allowed.includes(f))) errs.push(`decision ${i}: change ${given.join(',') || '(nothing)'} not taken by ${d.id}`);
      if (d.params && String(d.id).startsWith('overlay:')) {
        const owner = entry?.owner ?? String(d.id).split(':')[1]; // the pack entry's owner, as serve reads it
        for (const k of Object.keys(d.params)) if (!MOCK_SAFE_SET.has(`${owner}.${k}`)) errs.push(`decision ${i}: ${owner}.${k}: not a profile key a take may set (rushes.setkeys.SAFE_SET_KEYS)`);
      }
      if (String(d.id).startsWith('move:') && 'params' in d) errs.push(...moveParamsErrors(d.params).map((m) => `decision ${i}: ${m}`));
    } else if (given.length) errs.push(`decision ${i}: ${given.join(',')} only go with change`);
  }
  for (const [i, n] of (b.notes ?? []).entries()) {
    for (const k of Object.keys(n)) if (!['t', 'text'].includes(k)) errs.push(`note ${i}: unknown key ${k}`);
    if (typeof n.t !== 'number' || n.t < 0 || typeof n.text !== 'string') errs.push(`note ${i}: needs t and text`);
  }
  if (b.text !== undefined && typeof b.text !== 'string') errs.push('text must be a string');
  return errs;
}

route('GET', '/api/takes/{take}/feedback', (req, res, p, url) => {
  if (!CAPS.feedback) return notYet(res, 'feedback show');
  if (!takeOk(res, p.take, prof(url))) return;
  send(res, 200, env('feedback show', feedback.get(fbKey(p)) ?? { schema: 'rushes.feedback/1', decisions: [], notes: [] }));
});
route('POST', '/api/takes/{take}/feedback', async (req, res, p, url) => {
  if (!CAPS.feedback) return notYet(res, 'feedback save');
  if (!takeOk(res, p.take, prof(url))) return;
  const b = await body(req);
  const pf = path.join(runDir(p.take, prof(url)), 'work', 'draft', 'review.json');
  const bad = feedbackErrors(b, exists(pf) ? arrangeFixture(readJson(pf)) : null);
  if (bad.length) return fail(res, 400, 'feedback save', 'usage', `bad feedback: ${bad.join('; ')}`, 'use the ids and fields of the current review pack');
  const fb = { schema: 'rushes.feedback/1', ...(b.decisions ? { decisions: b.decisions } : { decisions: [] }), notes: b.notes ?? [], ...(b.text ? { text: b.text } : {}), ...(b.profile ? { profile: b.profile } : {}) };
  feedback.set(fbKey(p), fb);
  // like serve: the file is the take's own <take>/feedback.json
  send(res, 200, env('feedback save', { path: path.join(ROOT, p.take, 'feedback.json'), ...fb }));
});
// Like serve (`rushes feedback apply`): maps the saved feedback onto edits.json and answers what changed; it starts
// no run (the studio re-runs from the earliest stage a change touches).
route('POST', '/api/takes/{take}/feedback/apply', (req, res, p, url) => {
  if (!CAPS.feedback) return notYet(res, 'feedback apply');
  if (!takeOk(res, p.take, prof(url))) return;
  const fb = feedback.get(fbKey(p));
  if (!fb) return fail(res, 400, 'feedback apply', 'usage', `no feedback to apply: ${path.join(ROOT, p.take, 'feedback.json')} not found`, 'save feedback first');
  // like serve: edits.json is the take's, so a live run of ANY profile of the take refuses apply
  const busy = [...runs.values()].find((x) => x.take === p.take && ['running', 'paused'].includes(x.state));
  if (busy) return fail(res, 409, 'feedback apply', 'locked', `run ${busy.run_id} (${busy.take}, ${busy.profile}) is using the take's edits.json`, `wait for run ${busy.run_id} or cancel it`);
  const changes = [];
  const applied = [];
  // like serve: an overlay's profile section is its pack entry's owner, not a part of its id
  const pf = path.join(runDir(p.take, prof(url)), 'work', 'draft', 'review.json');
  const pack = exists(pf) ? arrangeFixture(readJson(pf)) : null;
  const ownerOf = (id) => pack?.overlays?.find((o) => o.id === id)?.owner;
  for (const d of fb.decisions ?? []) {
    if (d.action === 'approve') continue;
    if (d.id.startsWith('overlay:') && !ownerOf(d.id)) return fail(res, 400, 'feedback apply', 'usage', `unknown decision id ${JSON.stringify(d.id)}`, 'use the ids of the current pack: rushes review-pack <take>');
    const ch = d.action === 'reject' ? [{ path: d.id.startsWith('overlay:') ? `profile.${ownerOf(d.id)}.enabled` : d.id.split(':')[0], op: 'set', value: d.id.startsWith('overlay:') ? false : { hide: true } }] : Object.entries(d).filter(([k]) => ['text', 'title', 'params', 'hold', 'place'].includes(k)).flatMap(([k, v]) => (d.id.startsWith('overlay:') && k === 'params' ? Object.entries(v).map(([pk, pv]) => ({ path: `profile.${ownerOf(d.id)}.${pk}`, op: 'set', value: pv, scope: 'this take' })) : [{ path: d.id.split(':')[0], op: 'set', value: { [k]: v } }]));
    for (const c of ch) c.source = d.id;
    applied.push({ id: d.id, action: d.action, changes: ch });
    changes.push(...ch);
  }
  for (const [k, v] of Object.entries(fb.profile ?? {})) changes.push({ path: `profile.${k}`, op: 'set', value: v, scope: 'this take', source: 'profile' });
  const changed = changes.length > 0;
  send(res, 200, env('feedback apply', { applied, approved: (fb.decisions ?? []).filter((d) => d.action === 'approve').map((d) => ({ id: d.id })), already: [], conflicts: [], changes, profile_changes: Object.fromEntries(changes.filter((c) => c.path.startsWith('profile.')).map((c) => [c.path.slice(8), c.value])), for_agent: { notes: fb.notes ?? [], text: fb.text ?? null, unmapped: [] }, proposals: [], edits_changed: changed, edits: path.join(ROOT, p.take, 'edits.json'), dry_run: false, next: changed ? `rushes run ${p.take}` : null, warnings: [] }));
});
route('GET', '/api/takes/{take}/signoff', (req, res, p, url) => takeOk(res, p.take, prof(url)) && send(res, 200, env('signoff status', signoffData(p.take, prof(url)))));
route('POST', '/api/takes/{take}/signoff/{group}', async (req, res, p) => {
  const b = (await body(req)) ?? {};
  const profile = b.profile ?? 'talking-head';
  if (!takeOk(res, p.take, profile)) return;
  const groups = defaultSignoff(p.take, profile);
  const i = groups.findIndex((g) => g.group === p.group);
  if (i < 0) return fail(res, 404, 'signoff', 'usage', 'unknown group', 'cut, look or package');
  if (!groups.slice(0, i).every((g) => g.state === 'signed')) return fail(res, 400, 'signoff', 'usage', `sign ${groups[i - 1].group} first`, `rushes signoff ${groups[i - 1].group} ${p.take}`);
  Object.assign(groups[i], { state: 'signed', at: new Date().toISOString().replace(/\.\d+Z$/, 'Z'), note: b.note ?? '', changed: [] });
  send(res, 200, env(`signoff ${p.group}`, signoffData(p.take, profile, p.group)));
});
route('GET', '/api/takes/{take}/qa', (req, res, p, url) => {
  if (!takeOk(res, p.take, prof(url))) return;
  const f = path.join(runDir(p.take, prof(url)), 'out', 'qa.json');
  return exists(f) ? send(res, 200, env('serve qa', readJson(f))) : fail(res, 404, 'serve qa', 'usage', 'no out/qa.json yet', `rushes run ${p.take}`);
});
route('GET', '/api/takes/{take}/data/{name}', (req, res, p, url) => {
  if (!takeOk(res, p.take, prof(url))) return;
  const file = { words: 'work/words_out.json', edl: 'work/edl.json', peaks: 'work/peaks.json' }[p.name];
  if (!file) return fail(res, 404, 'serve data', 'usage', 'unknown data', 'words, edl or peaks');
  const f = path.join(runDir(p.take, prof(url)), file);
  if (p.name === 'peaks') {
    // Like serve: the master's waveform, else the take's own audio ("from": "source"), else "no audio track".
    if (exists(f)) return send(res, 200, env('serve data', { ...readJson(f), from: 'master' }));
    const src = filesOf(p.take).filter((x) => x.kind === 'video' || x.kind === 'audio');
    if (!src.length) return fail(res, 404, 'serve data', 'usage', 'no audio track', 'add a file with sound to the take');
    if (src.every((x) => /^screen/i.test(x.name))) return fail(res, 404, 'serve data', 'usage', 'no audio track', 'add a file with sound to the take');
    const n = Math.min(2000, Number(url.searchParams.get('n') ?? 1200));
    const base = exists(f) ? readJson(f) : null;
    const peaks = base ? base.peaks.slice(0, n) : Array.from({ length: n }, (_, i) => { const a = 0.15 + 0.55 * Math.abs(Math.sin(i / 23) * Math.sin(i / 7.3)); return [-a, a]; });
    return send(res, 200, env('serve data', { schema: 'rushes.peaks/1', source: src[0].name, from: 'source', duration: 51.2, rate: n / 51.2, peaks }));
  }
  return exists(f) ? send(res, 200, env('serve data', readJson(f))) : fail(res, 404, 'serve data', 'usage', `no ${file} yet`, `rushes run ${p.take}`);
});
route('POST', '/api/takes/{take}/open', async (req, res, p) => {
  const b = (await body(req)) ?? {};
  const profile = b.profile ?? 'talking-head';
  if (!takeOk(res, p.take, profile)) return;
  const dir = b.what === 'take' ? path.join(ROOT, p.take) : b.what === 'run' ? runDir(p.take, profile) : path.join(runDir(p.take, profile), 'out');
  if (!CAPS.open_folder) return fail(res, 403, 'serve open', 'usage', `open it on the machine that runs Rushes: ${dir}`, 'copy the path', { file: dir });
  send(res, 200, env('serve open', { path: dir }));
});

// media
route('GET', '/media/{take}/{profile}/{what}', (req, res, p) => {
  if (!takeOk(res, p.take, p.profile)) return;
  const dir = path.join(ROOT, p.take);
  const mock = exists(path.join(dir, 'mock.json')) ? readJson(path.join(dir, 'mock.json')) : {};
  const rd = runDir(p.take, p.profile);
  let f = null;
  if (p.what === 'master') f = exists(path.join(rd, 'out', 'master.mp4')) ? path.join(rd, 'out', 'master.mp4') : mock.master && !mock.replay?.[p.profile] && path.resolve(REPO, mock.master);
  if (p.what === 'draft') {
    if (!CAPS.draft) return fail(res, 404, 'serve media', 'usage', 'no draft (R1 is not merged yet)', 'play the master');
    f = exists(path.join(rd, 'work', 'draft', 'draft.mp4')) ? path.join(rd, 'work', 'draft', 'draft.mp4') : mock.draft && path.resolve(REPO, mock.draft);
  }
  if (!f || !exists(f)) return fail(res, 404, 'serve media', 'usage', `no ${p.what} yet`, `rushes run ${p.take}`);
  sendFile(req, res, f);
});
route('GET', '/media/{take}/{profile}/live/{file}', (req, res, p) => {
  if (!takeOk(res, p.take, p.profile)) return;
  const stage = p.file.replace(/\.jpg$/, '');
  const dir = path.join(runDir(p.take, p.profile), 'mock', 'live', stage);
  const files = exists(dir) ? fs.readdirSync(dir).filter((x) => x.endsWith('.jpg')).sort((a, b) => parseInt(a) - parseInt(b)) : [];
  if (!files.length) return fail(res, 404, 'serve media', 'usage', `no live frame for ${stage}`, 'wait for the stage to start');
  const k = stream(p.take, p.profile).liveCount[stage] ?? files.length - 1;
  sendFile(req, res, path.join(dir, files[Math.max(0, k) % files.length]), { 'Cache-Control': 'no-store' });
});
route('GET', '/media/{take}/{profile}/beforeafter/{stage}', (req, res, p, url) => {
  if (!takeOk(res, p.take, p.profile)) return;
  if (url.searchParams.get('at') === null) return fail(res, 400, 'serve media', 'usage', 'at is required', 'add ?at=<seconds>');
  const viewName = url.searchParams.get('view') ?? 'side';
  const dir = path.join(runDir(p.take, p.profile), 'mock', 'beforeafter');
  const f = path.join(dir, `${p.stage}-${viewName}.png`);
  if (p.stage === 'skin')
    // The mock's skin pictures stand for a real run whose passed master removed work/mezz: answer as the server does.
    return fail(res, 404, 'serve media', 'usage', 'no skin picture for piece 3: the stage pictures (work/mezz) are removed once the master passes QA', 'rushes run <take> --profile talking-head --force --only skin --set render.keep_mezzanine=true');
  if (!exists(f)) return fail(res, 404, 'serve media', 'usage', `no picture for ${p.stage}`, 'stages with a picture: skin, bokeh, render');
  sendFile(req, res, f);
});

function preview(req, res, take, profile, rel) {
  if (!takeOk(res, take, profile)) return;
  const rd = runDir(take, profile);
  if (!/^(out|work)\//.test(rel)) return fail(res, 404, 'serve media', 'usage', 'not found', 'a path under out/ or work/');
  // Like serve: previews are images and videos only (MEDIA_EXT); text outputs need the file endpoint (GUI2 ask A4).
  if (!/\.(mp4|mov|mkv|m4v|webm|jpe?g|png|webp|gif|wav|m4a|mp3)$/i.test(rel)) return fail(res, 404, 'serve media', 'usage', `preview ${JSON.stringify(rel)}`, 'previews are images and videos under out/ or work/');
  let f = within(rd, rel);
  if (f && !exists(f)) f = mockOutput(take, profile, rel);
  if (!f || !exists(f)) return fail(res, 404, 'serve media', 'usage', 'not there yet', 'wait for the stage');
  sendFile(req, res, f);
}

// ---------------------------------------------------------------- server
// The same policy serve sends (rushes.serve.app.CSP; tests/test_serve_csp.py checks the text), so the suite runs the
// built UI under it.
const CSP = "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; script-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
const server = http.createServer(async (req, res) => {
  res.setHeader('Content-Security-Policy', CSP);
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  const refused = guardHostOrigin(req);
  if (refused) return fail(res, refused[0], 'serve', 'usage', refused[1], refused[2]);
  const url = new URL(req.url, `http://${req.headers.host}`);
  if (!authed(req, url)) {
    if (url.pathname === '/' || url.pathname === '/index.html') return fail(res, 401, 'serve', 'usage', 'open the URL serve printed (with ?t=)', 'rushes serve --open');
    return fail(res, 401, 'serve', 'usage', 'missing or wrong token', 'send the session token');
  }
  // Like serve: a page load with ?t= sets the cookie and redirects (303) to the same URL without the token.
  if (url.searchParams.get('t') && req.method === 'GET' && !url.pathname.startsWith('/api/') && !url.pathname.startsWith('/media/')) {
    url.searchParams.delete('t');
    res.writeHead(303, { 'Set-Cookie': `${COOKIE}=${encodeURIComponent(TOKEN)}; HttpOnly; SameSite=Lax; Path=/`, Location: url.pathname + url.search, 'Cache-Control': 'no-store' });
    return res.end();
  }
  if (req.method === 'POST' && !/^application\/json\b/i.test(req.headers['content-type'] ?? '')) {
    return fail(res, 415, 'serve', 'usage', 'POST bodies must be application/json', 'send Content-Type: application/json');
  }
  const pv = /^\/media\/([^/]+)\/([^/]+)\/preview\/(.+)$/.exec(url.pathname);
  if (pv && req.method === 'GET') return preview(req, res, decodeURIComponent(pv[1]), decodeURIComponent(pv[2]), pv[3].split('/').map(decodeURIComponent).join('/'));
  for (const r of routes) {
    if (r.method !== req.method) continue;
    const m = r.re.exec(url.pathname);
    if (m) {
      const params = Object.fromEntries(Object.entries(m.groups ?? {}).map(([k, v]) => [k, decodeURIComponent(v)]));
      try {
        return await r.fn(req, res, params, url);
      } catch (e) {
        return fail(res, 500, 'serve', 'internal', String(e), 'see the mock log');
      }
    }
  }
  if (req.method === 'GET' && !url.pathname.startsWith('/api/') && !url.pathname.startsWith('/media/')) {
    const rel = url.pathname === '/' ? 'index.html' : url.pathname.slice(1);
    const f = within(UI, rel);
    if (f && exists(f) && fs.statSync(f).isFile()) return sendFile(req, res, f, { 'Cache-Control': 'no-cache' });
    if (url.pathname === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html' });
      return res.end('<!doctype html><title>Rushes</title><p>The UI is not built: run <code>npm run build</code> in ui/.</p>');
    }
  }
  fail(res, 404, 'serve', 'usage', 'not found', 'see docs/reference/serve-api.yaml');
});

const wss = new WebSocketServer({ noServer: true });
server.on('upgrade', (req, socket, head) => {
  if (guardHostOrigin(req)) return socket.destroy();
  const url = new URL(req.url, `http://${req.headers.host}`);
  const m = /^\/api\/events\/([^/]+)$/.exec(url.pathname);
  if (!m || !authed(req, url)) return socket.destroy();
  const take = decodeURIComponent(m[1]);
  const profile = url.searchParams.get('profile') ?? 'talking-head';
  wss.handleUpgrade(req, socket, head, (ws) => {
    // Like serve: 1008 for a take or profile it does not know, 4404 when this take never ran with this profile
    // (no run folder, no live run), 1013 past 8 sockets per take and profile or 32 in all.
    if (!SAFE.test(take) || !exists(path.join(ROOT, take)) || !/^[a-z0-9][a-z0-9-]*$/.test(profile)) return ws.close(1008, 'unknown take');
    const live = [...runs.values()].some((x) => x.take === take && x.profile === profile && ['running', 'paused'].includes(x.state));
    if (!live && !exists(runDir(take, profile))) return ws.close(4404, 'no run yet');
    const s = stream(take, profile);
    const total = [...streams.values()].reduce((n, x) => n + x.sockets.size, 0);
    if (s.sockets.size >= 8 || total >= 32) return ws.close(1013, 'too many event sockets');
    for (const e of s.events) ws.send(JSON.stringify(e));
    s.sockets.add(ws);
    ws.on('close', () => s.sockets.delete(ws));
  });
});

server.listen(PORT, '127.0.0.1', () => {
  const port = server.address().port;
  process.stdout.write(JSON.stringify({ url: `http://127.0.0.1:${port}/?t=${TOKEN}`, token: TOKEN, port, host: '127.0.0.1', root: ROOT, pid: process.pid, lan: false, mock: true }) + '\n');
});
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => process.exit(0));

// ---------------------------------------------------------------- outputs (like serve's GET /outputs and /file/{name})
// mock.json "outputs" maps an out/ path to a file already in the repo, so the fixture commits no new media.
function readMock(take) {
  const f = path.join(ROOT, take, 'mock.json');
  return exists(f) ? readJson(f) : {};
}
function mockOutput(take, profile, rel) {
  const m = readMock(take);
  if (m.replay?.[profile]) return null;
  const to = m.outputs?.[rel] ?? (rel === 'out/master.mp4' ? m.master : null);
  return to ? path.resolve(REPO, to) : null;
}
// serve's _kind: by extension; `other` (HTML and SVG included) is sent as application/octet-stream
const KINDS = [['video', /\.(mp4|mov|mkv|webm|m4v|avi|mts)$/i], ['image', /\.(jpe?g|png|webp|gif)$/i], ['audio', /\.(wav|flac|m4a|mp3|aac|ogg|opus)$/i], ['json', /\.json$/i], ['text', /\.(txt|srt|vtt|ass|ssa|md|csv|tsv|edl|log|xml|fcpxml|otio|ya?ml|toml)$/i]];
const KIND = (n) => KINDS.find(([, re]) => re.test(n))?.[0] ?? 'other';
function outputs(take, profile) {
  const rd = runDir(take, profile);
  const names = new Set(exists(path.join(rd, 'out')) ? fs.readdirSync(path.join(rd, 'out')) : []);
  for (const rel of Object.keys(readMock(take).outputs ?? {})) if (!readMock(take).replay?.[profile]) names.add(rel.replace(/^out\//, ''));
  return [...names].sort().map((n) => {
    const f = exists(path.join(rd, 'out', n)) ? path.join(rd, 'out', n) : mockOutput(take, profile, `out/${n}`);
    const st = f && exists(f) ? fs.statSync(f) : null;
    return { path: `out/${n}`, size: st?.size ?? null, mtime: st ? st.mtimeMs / 1000 : null, kind: KIND(n) };
  });
}
// GET /api/takes/{take}/outputs?profile= lists the run's out/ files (serve: files directly under out/).
route('GET', '/api/takes/{take}/outputs', (req, res, p, url) => {
  if (NO_OUTPUTS) return fail(res, 404, 'serve', 'usage', 'not found', 'see docs/reference/serve-api.yaml');
  if (!takeOk(res, p.take, prof(url))) return;
  const live = [...runs.values()].some((x) => x.take === p.take && x.profile === prof(url) && ['running', 'paused'].includes(x.state));
  send(res, 200, env('serve outputs', { take: p.take, profile: prof(url), running: live, files: outputs(p.take, prof(url)) }));
});
// Any file directly under out/, text included (as text/plain or JSON, never a page); ?download=1 asks the browser
// to save it.
route('GET', '/media/{take}/{profile}/file/{name}', (req, res, p, url) => {
  if (NO_OUTPUTS) return fail(res, 404, 'serve', 'usage', 'not found', 'see docs/reference/serve-api.yaml');
  if (!takeOk(res, p.take, p.profile)) return;
  if (!SAFE.test(p.name) || p.name.startsWith('.')) return fail(res, 404, 'serve media', 'usage', `file ${JSON.stringify(p.name)}`, 'a file name under out/');
  const rd = runDir(p.take, p.profile);
  const f = exists(path.join(rd, 'out', p.name)) ? path.join(rd, 'out', p.name) : mockOutput(p.take, p.profile, `out/${p.name}`);
  if (!f || !exists(f)) return fail(res, 404, 'serve media', 'usage', `out/${p.name} is not there yet`, 'wait for the stage that writes it');
  const extra = url.searchParams.get('download') ? { 'Content-Disposition': `attachment; filename="${p.name}"` } : {};
  if (KIND(p.name) === 'text' || KIND(p.name) === 'json') {
    res.writeHead(200, { 'Content-Type': `${KIND(p.name) === 'json' ? 'application/json' : 'text/plain'}; charset=utf-8`, 'Cache-Control': 'no-store', ...extra });
    return res.end(fs.readFileSync(f));
  }
  if (KIND(p.name) === 'other') {
    res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Cache-Control': 'no-store', ...extra });
    return res.end(fs.readFileSync(f));
  }
  sendFile(req, res, f, { 'Cache-Control': 'no-store', ...extra });
});
