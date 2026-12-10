<script lang="ts">
  // #22 live scrub: scrub through every frame rendered so far while the run is going, and "Live" to jump back to the
  // newest frame and follow it. Touch first: pointer events with capture, a 44 px track, no hover-only parts.
  import { fmtTime } from '../lib/runModel';
  import { nearestFrame, newestFrame, renderedSpans, stepFrame, type KeptFrame } from '../lib/frameStrip';

  let {
    frames,
    stage,
    duration,
    following = $bindable(true),
    pinned = $bindable(null),
  }: {
    frames: KeptFrame[];
    stage: string;
    /** Output duration (EDL runtime) when known, else 0: the track then spans the frames seen. */
    duration: number;
    following?: boolean;
    pinned?: KeptFrame | null;
  } = $props();

  const newest = $derived(newestFrame(frames));
  const last = $derived(frames.length ? frames[frames.length - 1].t_out : 0);
  const span = $derived(Math.max(duration, last * 1.02, 1));
  // A window is a few seconds; frames further apart than this leave a visible gap.
  const spans = $derived(renderedSpans(frames, Math.max(4, span / 12)));
  let dragT = $state<number | null>(null);
  const headT = $derived(dragT ?? (following ? (newest?.t_out ?? 0) : (pinned?.t_out ?? 0)));
  const pct = (t: number) => `${Math.min(100, Math.max(0, (t / span) * 100))}%`;

  let track: HTMLDivElement;
  function tAt(e: PointerEvent): number {
    const r = track.getBoundingClientRect();
    return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * span;
  }
  function pin(t: number) {
    const f = nearestFrame(frames, t);
    if (!f) return;
    following = false;
    pinned = f;
  }
  function down(e: PointerEvent) {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    track.setPointerCapture(e.pointerId);
    dragT = tAt(e);
    pin(dragT);
    e.preventDefault();
  }
  function move(e: PointerEvent) {
    if (dragT === null || !track.hasPointerCapture(e.pointerId)) return;
    dragT = tAt(e);
    pin(dragT);
  }
  function up(e: PointerEvent) {
    if (track.hasPointerCapture(e.pointerId)) track.releasePointerCapture(e.pointerId);
    dragT = null;
  }
  function goLive() {
    following = true;
    pinned = null;
  }
  function key(e: KeyboardEvent) {
    let f: KeptFrame | null = null;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') f = stepFrame(frames, headT, e.key === 'ArrowLeft' ? -1 : 1);
    else if (e.key === 'Home') f = frames[0] ?? null;
    else if (e.key === 'End') {
      goLive();
      e.preventDefault();
      e.stopPropagation();
      return;
    } else return;
    e.preventDefault();
    e.stopPropagation();
    if (f) {
      following = false;
      pinned = f;
    }
  }
</script>

<div class="scrub" role="group" aria-label="Live scrub">
  <button class="live" class:on={following} aria-pressed={following} onclick={goLive} title="Jump to the newest rendered frame and follow it">
    <i aria-hidden="true"></i>{following ? 'Live edge' : 'Go live'}
  </button>
  <div
    class="track"
    bind:this={track}
    role="slider"
    tabindex="0"
    aria-label="Scrub rendered {stage} frames"
    aria-valuemin={0}
    aria-valuemax={Math.round(span * 100) / 100}
    aria-valuenow={Math.round(headT * 100) / 100}
    aria-valuetext="{fmtTime(headT, true)}, rendered to {fmtTime(last, true)}"
    onpointerdown={down}
    onpointermove={move}
    onpointerup={up}
    onpointercancel={up}
    onkeydown={key}
  >
    <span class="rail" aria-hidden="true"></span>
    {#each spans as [a, b], i (i)}
      <span class="done" style="left:{pct(a)};width:max(4px, calc({pct(b)} - {pct(a)}))" aria-hidden="true"></span>
    {/each}
    {#each frames as f (f.seq)}<i class="tick" style="left:{pct(f.t_out)}" aria-hidden="true"></i>{/each}
    <span class="head" class:following={following && dragT === null} style="left:{pct(headT)}" aria-hidden="true"></span>
  </div>
  <span class="tc mono num" aria-hidden="true">{fmtTime(headT, true)}<small>&nbsp;/ {fmtTime(last, true)} rendered</small></span>
</div>

<style>
  .scrub { display: flex; align-items: center; gap: 12px; flex: none; padding: 0 4px; }
  .live { display: inline-flex; align-items: center; gap: 8px; min-height: 44px; min-width: 108px; padding: 0 14px; border-radius: var(--r-pill); border: 1px solid var(--c-line); background: var(--c-raised); color: var(--c-muted); font-weight: 600; cursor: pointer; }
  .live i { width: 8px; height: 8px; border-radius: 50%; background: var(--c-faint); }
  .live.on { color: var(--c-text); border-color: color-mix(in srgb, var(--c-accent) 60%, transparent); }
  .live.on i { background: var(--c-accent); box-shadow: 0 0 8px var(--c-accent); animation: pulse 1.6s ease-in-out infinite; }
  .track { position: relative; flex: 1; height: 44px; cursor: pointer; touch-action: none; user-select: none; }
  .rail, .done { position: absolute; top: 50%; height: 8px; margin-top: -4px; border-radius: 4px; }
  .rail { left: 0; right: 0; background: var(--c-raised); }
  .done { background: color-mix(in srgb, var(--c-picture) 55%, transparent); }
  .tick { position: absolute; top: 50%; width: 2px; height: 14px; margin: -7px 0 0 -1px; border-radius: 1px; background: var(--c-picture); opacity: 0.8; }
  .head { position: absolute; top: 50%; width: 22px; height: 22px; margin: -11px 0 0 -11px; border-radius: 50%; background: #fff; box-shadow: 0 1px 6px rgba(0, 0, 0, 0.5); transition: left var(--m-fast) var(--m-ease); }
  .head.following { box-shadow: 0 0 0 4px color-mix(in srgb, var(--c-accent) 45%, transparent), 0 1px 6px rgba(0, 0, 0, 0.5); }
  .track:active .head { transition: none; }
  .tc { flex: none; min-width: 150px; text-align: right; font-size: var(--fs-sm); color: var(--c-text); }
  .tc small { color: var(--c-muted); font-size: var(--fs-xs); }
  @media (prefers-reduced-motion: reduce) {
    .head { transition: none; }
    .live.on i { animation: none; }
  }
  @media (max-width: 600px) {
    .scrub { gap: 8px; }
    .live { min-width: 96px; padding: 0 10px; }
    .tc { display: none; }
  }
</style>
