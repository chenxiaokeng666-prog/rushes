import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { mkdtemp, mkdir, rm, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';

const children: ChildProcessWithoutNullStreams[] = [];
const roots: string[] = [];

afterEach(async () => {
  for (const child of children.splice(0)) child.kill('SIGTERM');
  await Promise.all(roots.splice(0).map((root) => rm(root, { recursive: true, force: true })));
});

describe('mock serve status', () => {
  it('selects the newest run folder when profile is omitted', async () => {
    const root = await mkdtemp(path.join(tmpdir(), 'rushes-mock-'));
    roots.push(root);
    const oldRun = path.join(root, 'take', '_rushes', 'talking-head');
    const newestRun = path.join(root, 'take', '_rushes', 'screen-tutorial');
    await mkdir(oldRun, { recursive: true });
    await mkdir(newestRun, { recursive: true });
    await writeFile(path.join(oldRun, 'state.json'), JSON.stringify({ profile: 'talking-head', stages: {} }));
    await writeFile(path.join(newestRun, 'state.json'), JSON.stringify({ profile: 'screen-tutorial', stages: {} }));
    await utimes(oldRun, 100, 100);
    await utimes(newestRun, 200, 200);

    const child = spawn(process.execPath, ['mock/server.mjs', '--root', root, '--port', '0', '--token', 'test-token'], {
      cwd: path.resolve(import.meta.dirname, '../..'),
    });
    children.push(child);
    const ready = await new Promise<{ port: number }>((resolve, reject) => {
      let stdout = '';
      child.once('error', reject);
      child.once('exit', (code) => reject(new Error(`mock server exited before ready (${code})`)));
      child.stdout.on('data', (data) => {
        stdout += String(data);
        const newline = stdout.indexOf('\n');
        if (newline >= 0) resolve(JSON.parse(stdout.slice(0, newline)));
      });
    });
    const response = await fetch(`http://127.0.0.1:${ready.port}/api/takes/take/status`, {
      headers: { Authorization: 'Bearer test-token' },
    });

    expect(response.status).toBe(200);
    expect((await response.json()).data.profile).toBe('screen-tutorial');
  });
});
