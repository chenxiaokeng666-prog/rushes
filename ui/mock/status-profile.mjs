import fs from 'node:fs';
import path from 'node:path';

const SAFE = /^[A-Za-z0-9][A-Za-z0-9._ -]*$/;

function lockHeld(run) {
  const file = path.join(run, '.lock');
  let stat;
  try {
    stat = fs.statSync(file, { bigint: true });
  } catch {
    return false;
  }
  if (process.platform === 'linux') {
    try {
      const major = ((stat.dev >> 8n) & 0xfffn) | ((stat.dev >> 32n) & 0xfffff000n);
      const minor = (stat.dev & 0xffn) | ((stat.dev >> 12n) & 0xffffff00n);
      return fs
        .readFileSync('/proc/locks', 'utf8')
        .split('\n')
        .some((line) => {
          const device = line.toLowerCase().split(/\s+/).find((field) => /^[0-9a-f]+:[0-9a-f]+:\d+$/.test(field));
          if (!device) return false;
          const [lockedMajor, lockedMinor, lockedInode] = device.split(':');
          return BigInt(`0x${lockedMajor}`) === major && BigInt(`0x${lockedMinor}`) === minor && BigInt(lockedInode) === stat.ino;
        });
    } catch {
      // Fall through to the portable holder-record check when procfs is unavailable.
    }
  }
  try {
    const pid = Number(fs.readFileSync(file).subarray(1).toString().trim());
    if (!Number.isSafeInteger(pid) || pid <= 0) return false;
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error?.code === 'EPERM';
  }
}

export function statusProfile(root, runs, take, url) {
  const requested = url.searchParams.get('profile');
  if (requested) return requested;
  const live = [...runs.values()]
    .filter((run) => run.take === take && ['running', 'paused'].includes(run.state))
    .sort((a, b) => b.started - a.started)[0];
  if (live) return live.profile;
  const rr = path.join(root, take, '_rushes');
  if (!fs.existsSync(rr)) return 'talking-head';
  const candidates = fs
    .readdirSync(rr, { withFileTypes: true })
    .filter((entry) => entry.isDirectory() && SAFE.test(entry.name) && !entry.name.includes('.'))
    .map((entry) => [fs.statSync(path.join(rr, entry.name)).mtimeMs, entry.name]);
  candidates.sort((a, b) => b[0] - a[0] || String(b[1]).localeCompare(String(a[1])));
  const held = candidates.filter((candidate) => lockHeld(path.join(rr, candidate[1])));
  return (held[0] ?? candidates[0])?.[1] ?? 'talking-head';
}
