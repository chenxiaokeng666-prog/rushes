// Every run folder of one take, kept fresh for the run switcher and the "another run is live" notice (#16).
import { app } from './app.svelte';
import { orderRuns, runTime, type RunRow } from './runs';
import type { Status } from './types';

export class TakeRuns {
  rows = $state<RunRow[]>([]);
  times = $state<Record<string, number | null>>({});
  statuses = $state<Record<string, Status | null>>({});
  loaded = $state(false);
  private timer: ReturnType<typeof setInterval> | null = null;

  constructor(readonly take: string) {}

  get ordered(): RunRow[] {
    return orderRuns(this.rows, this.times);
  }
  row(profile: string): RunRow | undefined {
    return this.rows.find((r) => r.profile === profile);
  }

  async refresh(): Promise<void> {
    try {
      const t = (await app.client.takes()).find((x) => x.take === this.take);
      this.rows = (t?.runs ?? []) as RunRow[];
      this.loaded = true;
    } catch {
      return;
    }
    // serve does not send `updated` yet (GUI2 ask A1): read each run's stage times once from its status.
    // Status is always asked for a named profile (#17: serve answers a bare status for "talking-head").
    await Promise.all(
      this.rows.map(async (r) => {
        if (typeof r.updated === 'number') return void (this.times[r.profile] = r.updated);
        if (r.profile in this.statuses) return;
        this.statuses[r.profile] = null;
        try {
          this.statuses[r.profile] = await app.client.status(this.take, r.profile);
        } catch {
          /* a run folder without state: no time */
        }
        this.times[r.profile] = runTime(r, this.statuses[r.profile]);
      }),
    );
  }
  open(every = 5000): void {
    void this.refresh();
    this.timer = setInterval(() => void this.refresh(), every);
  }
  close(): void {
    if (this.timer) clearInterval(this.timer);
  }
}
