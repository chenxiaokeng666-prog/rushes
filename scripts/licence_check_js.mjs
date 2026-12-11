#!/usr/bin/env node
// Fails when a JavaScript dependency that ships with the UI has a licence outside the permissive list (ADR 0003).
// Reads ui/package-lock.json (lockfile v3): every package not marked "dev" is in the production tree.
//   node scripts/licence_check_js.mjs [--lock ui/package-lock.json] [--dev] [--json]
// --dev also checks the development tools (they never ship, but should still be permissive or weak copyleft-free).
// A licence missing from the lockfile is read from node_modules/<name>/package.json; none at all fails.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ALLOWED = new Set([
  'MIT', 'MIT-0', 'ISC', 'BSD-2-Clause', 'BSD-3-Clause', '0BSD', 'Apache-2.0', 'Unlicense', 'CC0-1.0', 'OFL-1.1',
  'BlueOak-1.0.0', 'Zlib', 'Python-2.0', 'CC-BY-4.0',
]);

// Packages whose package.json has no "license" field but whose LICENSE file was read and is permissive. Pinned to a
// version: a new version is read again before it is added here. The check also confirms the file still starts with the
// licence's own title when node_modules is present.
export const REVIEWED = new Map([
  ['svelte-toolbelt@0.10.7', { licence: 'MIT', title: 'MIT License' }], // bits-ui helper; LICENSE is MIT
]);

/** True when an SPDX expression is satisfiable with allowed licences only (OR: any side, AND: both sides). */
export function permissive(expr) {
  if (!expr || typeof expr !== 'string') return false;
  const tokens = expr.replace(/[()]/g, (m) => ` ${m} `).split(/\s+/).filter(Boolean);
  let i = 0;
  const atom = () => {
    const t = tokens[i++];
    if (t === '(') {
      const v = orExpr();
      i++; // ')'
      return v;
    }
    const id = (t ?? '').replace(/\+$/, '');
    if (tokens[i] === 'WITH') i += 2; // an exception only widens a licence
    return ALLOWED.has(id);
  };
  const andExpr = () => {
    let v = atom();
    while (tokens[i] === 'AND') {
      i++;
      v = atom() && v;
    }
    return v;
  };
  const orExpr = () => {
    let v = andExpr();
    while (tokens[i] === 'OR') {
      i++;
      v = andExpr() || v;
    }
    return v;
  };
  try {
    const v = orExpr();
    return i === tokens.length && v;
  } catch {
    return false;
  }
}

function licenceOf(entry, dir, key) {
  let l = entry.license;
  if (!l) {
    const pj = path.join(dir, key, 'package.json');
    if (fs.existsSync(pj)) {
      const p = JSON.parse(fs.readFileSync(pj, 'utf8'));
      l = p.license ?? (Array.isArray(p.licenses) ? p.licenses.map((x) => x.type ?? x).join(' OR ') : undefined);
    }
  }
  if (l && typeof l === 'object') l = l.type;
  return l ?? null;
}

export function check(lockPath, { dev = false } = {}) {
  const lock = JSON.parse(fs.readFileSync(lockPath, 'utf8'));
  if (!lock.packages) throw new Error(`${lockPath}: lockfile v2/v3 with "packages" expected`);
  const dir = path.dirname(lockPath);
  const rows = [];
  for (const [key, entry] of Object.entries(lock.packages)) {
    if (key === '') continue;
    if (entry.dev && !dev) continue;
    if (entry.link) continue;
    const name = key.replace(/^.*node_modules\//, '');
    let licence = licenceOf(entry, dir, key);
    const rev = !licence && REVIEWED.get(`${name}@${entry.version}`);
    if (rev) {
      const lf = path.join(dir, key, 'LICENSE');
      licence = !fs.existsSync(lf) || fs.readFileSync(lf, 'utf8').trimStart().startsWith(rev.title) ? rev.licence : null;
    }
    rows.push({ name, version: entry.version ?? '', licence, ok: permissive(licence), dev: !!entry.dev });
  }
  return rows;
}

function main() {
  const args = process.argv.slice(2);
  const here = path.dirname(fileURLToPath(import.meta.url));
  const li = args.indexOf('--lock');
  const lock = li >= 0 ? args[li + 1] : path.join(here, '..', 'ui', 'package-lock.json');
  const rows = check(lock, { dev: args.includes('--dev') });
  const bad = rows.filter((r) => !r.ok);
  if (args.includes('--json')) process.stdout.write(JSON.stringify({ checked: rows.length, bad }, null, 1) + '\n');
  else {
    for (const r of bad) console.log(`NOT PERMISSIVE  ${r.name}@${r.version}  ${r.licence ?? '(no licence)'}${r.dev ? '  [dev]' : ''}`);
    console.log(bad.length ? `licence check FAILED: ${bad.length} of ${rows.length} packages` : `licence check passed (${rows.length} packages)`);
  }
  process.exit(bad.length ? 1 : 0);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
