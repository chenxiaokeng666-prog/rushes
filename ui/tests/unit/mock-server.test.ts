import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { mkdtemp, mkdir, rm, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { statusProfile } from '../../mock/status-profile.mjs';

const children: ChildProcessWithoutNullStreams[] = [];
const roots: string[] = [];

function firstLine(child: ChildProcessWithoutNullStreams) {
  return new Promise<string>((resolve, reject) => {
    let stdout = '';
    child.once('error', reject);
    child.once('exit', (code) => reject(new Error(`child exited before ready (${code})`)));
    child.stdout.on('data', (data) => {
      stdout += String(data);
      const newline = stdout.indexOf('\n');
      if (newline >= 0) resolve(stdout.slice(0, newline));
    });
  });
}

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

    expect(statusProfile(root, new Map(), 'take', new URL('http://localhost/status'))).toBe('screen-tutorial');
  });

  it.runIf(process.platform === 'linux')('selects an older run folder whose advisory lock is held', async () => {
    const root = await mkdtemp(path.join(tmpdir(), 'rushes-mock-'));
    roots.push(root);
    const lockedRun = path.join(root, 'take', '_rushes', 'talking-head');
    const newestRun = path.join(root, 'take', '_rushes', 'screen-tutorial');
    await mkdir(lockedRun, { recursive: true });
    await mkdir(newestRun, { recursive: true });
    await writeFile(path.join(lockedRun, 'state.json'), JSON.stringify({ profile: 'talking-head', stages: {} }));
    await writeFile(path.join(newestRun, 'state.json'), JSON.stringify({ profile: 'screen-tutorial', stages: {} }));
    const locker = spawn('python3', [
      '-c',
      "import fcntl, os, sys; f = open(sys.argv[1], 'w+'); fcntl.flock(f, fcntl.LOCK_EX); f.write('\\0' + str(os.getpid())); f.flush(); print('ready', flush=True); sys.stdin.read()",
      path.join(lockedRun, '.lock'),
    ]);
    children.push(locker);
    await firstLine(locker);
    await utimes(lockedRun, 100, 100);
    await utimes(newestRun, 200, 200);

    expect(statusProfile(root, new Map(), 'take', new URL('http://localhost/status'))).toBe('talking-head');
    const exited = new Promise<void>((resolve) => locker.once('exit', () => resolve()));
    locker.stdin.end();
    await exited;
    expect(statusProfile(root, new Map(), 'take', new URL('http://localhost/status'))).toBe('screen-tutorial');
  });
});
