import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { check, permissive } from '../../../scripts/licence_check_js.mjs';

const script = path.resolve(__dirname, '../../../scripts/licence_check_js.mjs');

function lock(pkgs: Record<string, { license?: string; dev?: boolean; version?: string }>): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lic-'));
  const packages: Record<string, unknown> = { '': { name: 'x' } };
  for (const [n, e] of Object.entries(pkgs)) packages[`node_modules/${n}`] = { version: '1.0.0', ...e };
  const f = path.join(dir, 'package-lock.json');
  fs.writeFileSync(f, JSON.stringify({ lockfileVersion: 3, packages }));
  return f;
}

describe('licence check', () => {
  it('parses SPDX expressions', () => {
    expect(permissive('MIT')).toBe(true);
    expect(permissive('(MIT OR GPL-3.0)')).toBe(true);
    expect(permissive('MIT AND GPL-3.0')).toBe(false);
    expect(permissive('Apache-2.0 WITH LLVM-exception')).toBe(true);
    expect(permissive('GPL-2.0+')).toBe(false);
    expect(permissive('LGPL-3.0')).toBe(false);
    expect(permissive('SEE LICENSE IN LICENSE')).toBe(false);
    expect(permissive(undefined)).toBe(false);
    expect(permissive('OFL-1.1')).toBe(true);
  });

  it('fails on a planted GPL package in the production tree, ignores dev tools', () => {
    const f = lock({ ok: { license: 'MIT' }, bad: { license: 'GPL-3.0-only' }, tool: { license: 'AGPL-3.0', dev: true } });
    const rows = check(f);
    expect(rows.filter((r: { ok: boolean }) => !r.ok).map((r: { name: string }) => r.name)).toEqual(['bad']);
    expect(() => execFileSync('node', [script, '--lock', f], { stdio: 'pipe' })).toThrow();
    expect(check(f, { dev: true }).filter((r: { ok: boolean }) => !r.ok)).toHaveLength(2);
  });

  it('passes on a permissive tree and on this repository', () => {
    const f = lock({ a: { license: 'MIT' }, b: { license: 'Apache-2.0' }, c: { license: 'ISC', dev: true } });
    expect(execFileSync('node', [script, '--lock', f]).toString()).toContain('licence check passed');
    expect(execFileSync('node', [script]).toString()).toContain('licence check passed');
  });

  it('a reviewed package without a licence field passes only at the reviewed version', () => {
    const f = lock({ 'svelte-toolbelt': { version: '0.10.7' }, other: {} });
    const rows = check(f) as { name: string; ok: boolean; licence: string | null }[];
    expect(rows.find((r) => r.name === 'svelte-toolbelt')).toMatchObject({ ok: true, licence: 'MIT' });
    expect(rows.find((r) => r.name === 'other')?.ok).toBe(false);
    const g = lock({ 'svelte-toolbelt': { version: '0.11.0' } });
    expect((check(g) as { ok: boolean }[])[0].ok).toBe(false);
  });
});
