// Store of the live scrub (#22): the frames each stage of the current run rendered so far, by output time.
//
// Two sources, by capability:
// - `frame_history` (GUI2 ask, not in serve yet): the server keeps every live frame and lists them, so a page opened
//   mid-run can scrub from the start. On each new frame the list is re-read (debounced).
// - Without it: each frame is copied into a blob as its `frame` event arrives (serve overwrites work/live/<stage>.jpg),
//   so the page can scrub back through what it saw. Frames replayed on connect are older than the file on disk and
//   are skipped.
import { app } from './app.svelte';
import { insertFrame, type KeptFrame } from './frameStrip';

/** A frame event this old (seconds) is a replay: the live file already shows a later frame. */
const FRESH_S = 8;

export class FrameHistory {
  byStage = $state<Record<string, KeptFrame[]>>({});
  private run: string | null = null;
  private timers = new Map<string, ReturnType<typeof setTimeout>>();

  constructor(
    readonly take: string,
    readonly profile: string,
  ) {}

  reset(run: string | null): void {
    for (const list of Object.values(this.byStage)) for (const f of list) if (f.blob) URL.revokeObjectURL(f.src);
    for (const t of this.timers.values()) clearTimeout(t);
    this.timers.clear();
    this.byStage = {};
    this.run = run;
  }

  dispose(): void {
    this.reset(null);
  }

  /** A `frame` event of the current run. */
  onFrame(ev: { run: string; stage: string; seq: number; t: number; t_out?: number | null }): void {
    if (this.run !== ev.run) this.reset(ev.run);
    if (typeof ev.t_out !== 'number') return;
    if (app.caps.frame_history) return this.reload(ev.stage);
    if (Math.abs(Date.now() / 1000 - ev.t) > FRESH_S) return;
    void this.capture(ev.stage, ev.seq, ev.t_out);
  }

  private async capture(stage: string, seq: number, t_out: number): Promise<void> {
    try {
      const r = await fetch(app.client.live(this.take, this.profile, stage, seq));
      if (!r.ok) return;
      const src = URL.createObjectURL(await r.blob());
      this.add(stage, { seq, t_out, src, blob: true });
    } catch {
      /* a frame that cannot be copied is skipped */
    }
  }

  add(stage: string, f: KeptFrame): void {
    const { list, dropped } = insertFrame(this.byStage[stage] ?? [], f);
    for (const d of dropped) if (d.blob && d.src !== f.src) URL.revokeObjectURL(d.src);
    this.byStage = { ...this.byStage, [stage]: list };
  }

  /** Read the server's kept frames for a stage (capability `frame_history`), at most once a second. */
  reload(stage: string, now = false): void {
    if (this.timers.has(stage)) return;
    this.timers.set(
      stage,
      setTimeout(
        async () => {
          try {
            const idx = await app.client.frameIndex(this.take, this.profile, stage);
            const list: KeptFrame[] = idx.frames
              .filter((x) => typeof x.t_out === 'number')
              .map((x) => ({ seq: x.seq, t_out: x.t_out as number, src: app.client.keptFrame(this.take, this.profile, stage, x.k), blob: false }))
              .sort((a, b) => a.t_out - b.t_out || a.seq - b.seq);
            this.byStage = { ...this.byStage, [stage]: list };
          } catch {
            /* no history: the scrub keeps what it has */
          } finally {
            this.timers.delete(stage);
          }
        },
        now ? 0 : 1000,
      ),
    );
  }
}
