<script lang="ts">
  import type { Snippet } from 'svelte';
  import type { Peaks, WordsOut, EdlPiece } from '../lib/types';
  import { fmtTime } from '../lib/runModel';

  export interface Marker {
    id: string;
    t0: number;
    t1: number;
    color: string;
    current?: boolean;
    label?: string;
  }

  let {
    duration,
    time = $bindable(0),
    peaks = null,
    waveState = 'ready',
    words = null,
    pieces = [],
    markers = [],
    notes = [],
    wordsLit = null,
    stagesLane,
    editCuts = false,
    oncutdrag,
    onmarker,
  }: {
    duration: number;
    time?: number;
    peaks?: Peaks | null;
    /** While there is no waveform: computing it, the take has no audio, or (an older serve) only after the mix. */
    waveState?: 'loading' | 'ready' | 'none' | 'later';
    words?: WordsOut | null;
    pieces?: EdlPiece[];
    markers?: Marker[];
    notes?: { t: number; text: string }[];
    /** Words up to this output time are lit (the run view: how far captions/words are aligned). */
    wordsLit?: number | null;
    stagesLane?: Snippet;
    editCuts?: boolean;
    oncutdrag?: (pieceIndex: number, edge: 'in' | 'out', t: number) => void;
    onmarker?: (id: string) => void;
  } = $props();

  // Touch screens: the thin decision marks are not tap targets (see the style); the list is.
  const coarse = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
  let track = $state<HTMLDivElement | null>(null);
  let dragging = $state<null | { kind: 'head' } | { kind: 'cut'; i: number; edge: 'in' | 'out'; t: number }>(null);

  const dur = $derived(Math.max(duration, 0.001));
  const pct = (t: number) => `${Math.min(100, Math.max(0, (t / dur) * 100))}%`;
  const ticks = $derived.by(() => {
    const step = dur > 600 ? 60 : dur > 180 ? 30 : dur > 60 ? 10 : 5;
    return Array.from({ length: Math.floor(dur / step) + 1 }, (_, i) => i * step);
  });

  // The waveform as one SVG path of min/max bars (scaled to a 1000-unit wide box).
  const wavePath = $derived.by(() => {
    if (!peaks?.peaks?.length) return '';
    const n = peaks.peaks.length;
    const span = peaks.duration > 0 ? Math.min(1, peaks.duration / dur) : 1;
    let d = '';
    let mx = 0;
    for (const [lo, hi] of peaks.peaks) mx = Math.max(mx, Math.abs(lo), Math.abs(hi));
    mx = mx || 1;
    for (let i = 0; i < n; i++) {
      const [lo, hi] = peaks.peaks[i];
      const x = ((i + 0.5) / n) * 1000 * span;
      const y0 = 50 - (hi / mx) * 46;
      const y1 = 50 - (lo / mx) * 46;
      d += `M${x.toFixed(1)} ${y0.toFixed(1)}V${Math.max(y1, y0 + 0.6).toFixed(1)}`;
    }
    return d;
  });

  const cutPoints = $derived(pieces.slice(1).map((p) => p.out0));

  function tAt(clientX: number): number {
    if (!track) return 0;
    const r = track.getBoundingClientRect();
    return Math.min(dur, Math.max(0, ((clientX - r.left) / r.width) * dur));
  }
  function down(e: PointerEvent) {
    if ((e.target as HTMLElement).closest('[data-cut]')) return;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    dragging = { kind: 'head' };
    time = tAt(e.clientX);
  }
  function move(e: PointerEvent) {
    if (!dragging) return;
    if (dragging.kind === 'head') time = tAt(e.clientX);
    else dragging = { ...dragging, t: tAt(e.clientX) };
  }
  function up() {
    if (dragging?.kind === 'cut') oncutdrag?.(dragging.i, dragging.edge, dragging.t);
    dragging = null;
  }
  function cutDown(e: PointerEvent, i: number, edge: 'in' | 'out', t: number) {
    e.stopPropagation();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    dragging = { kind: 'cut', i, edge, t };
  }
  function key(e: KeyboardEvent) {
    const step = e.shiftKey ? 5 : 1;
    if (e.key === 'ArrowLeft') time = Math.max(0, time - step);
    else if (e.key === 'ArrowRight') time = Math.min(dur, time + step);
    else return;
    e.preventDefault();
    e.stopPropagation();
  }
</script>

<div class="tl panel">
  <div class="rows">
    <span class="lab"></span>
    <div class="ruler num">
      {#each ticks as t (t)}<span style="left:{pct(t)}">{fmtTime(t)}</span>{/each}
    </div>

    {#if stagesLane}
      <span class="lab">Stages</span>
      <div class="lane stages">{@render stagesLane()}</div>
    {/if}

    <span class="lab">Voice</span>
    <!-- svelte-ignore a11y_no_static_element_interactions -->
    <div
      class="lane wave"
      bind:this={track}
      onpointerdown={down}
      onpointermove={move}
      onpointerup={up}
      onpointercancel={up}
      role="slider"
      tabindex="0"
      aria-label="Playhead"
      aria-valuemin={0}
      aria-valuemax={Math.round(dur)}
      aria-valuenow={Math.round(time)}
      aria-valuetext={fmtTime(time, true)}
      onkeydown={key}
    >
      {#if wavePath}
        <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true"><path d={wavePath} /></svg>
        {#if peaks?.from === 'source'}<span class="wavefrom" data-testid="wave-from">source audio</span>{/if}
      {:else if waveState === 'none'}
        <div class="nowave">no audio track</div>
      {:else if waveState === 'later'}
        <div class="nowave">waveform appears once the audio is mixed</div>
      {:else}
        <div class="wavewait skeleton" aria-label="Drawing the waveform" role="img"></div>
      {/if}
      {#each cutPoints as t, i (i)}
        <i class="cut" style="left:{pct(t)}" title="cut at {fmtTime(t, true)}"></i>
      {/each}
      {#if editCuts}
        {#each pieces as p, i (i)}
          {#each [['in', p.out0], ['out', p.out1]] as [edge, t] (edge)}
            {@const live = dragging?.kind === 'cut' && dragging.i === i && dragging.edge === edge}
            <button
              class="handle {edge}"
              data-cut
              style="left:{pct(live && dragging?.kind === 'cut' ? dragging.t : (t as number))}"
              aria-label="Drag the {edge === 'in' ? 'start' : 'end'} of piece {i + 1}"
              onpointerdown={(e) => cutDown(e, i, edge as 'in' | 'out', t as number)}
              onpointermove={move}
              onpointerup={up}
            ></button>
          {/each}
        {/each}
      {/if}
      {#each notes as n, i (i)}
        <i class="pin" style="left:{pct(n.t)}" title={n.text}></i>
      {/each}
    </div>

    {#if words?.words?.length}
      <span class="lab">Words</span>
      <div class="lane words" aria-hidden="true">
        {#each words.words as w, i (i)}
          <i class:lit={wordsLit === null || w[0] <= wordsLit} style="left:{pct(w[0])};width:calc({pct(Math.max(w[1] - w[0], 0.04))} - 1px)"></i>
        {/each}
      </div>
    {/if}

    {#if markers.length}
      <span class="lab">Decisions</span>
      <div class="lane marks">
        {#each markers as m (m.id)}
          <button
            class="mark"
            class:current={m.current}
            class:span={m.t1 > m.t0}
            style="left:{pct(m.t0)};{m.t1 > m.t0 ? `width:${pct(m.t1 - m.t0)}` : ''};--mc:{m.color}"
            title={m.label}
            aria-label={m.label}
            tabindex={coarse ? -1 : 0}
            onclick={() => onmarker?.(m.id)}
          ></button>
        {/each}
      </div>
    {/if}
  </div>
  <div class="headwrap" aria-hidden="true"><div class="playhead" style="left:{pct(time)}"><span class="mono num">{fmtTime(time, true)}</span></div></div>
</div>

<style>
  .tl { position: relative; padding: 12px 18px 14px; --lab: 76px; }
  .rows { display: grid; grid-template-columns: var(--lab) 1fr; row-gap: 8px; align-items: center; }
  .lab { font-size: var(--fs-xs); font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: var(--c-faint); }
  .ruler { position: relative; height: 14px; font: 500 11px 'JetBrains Mono Variable', monospace; color: var(--c-faint); }
  .ruler span { position: absolute; transform: translateX(-50%); }
  .ruler span:first-child { transform: none; }
  .lane { position: relative; border-radius: 8px; background: var(--c-raised); overflow: hidden; }
  .stages { height: 18px; display: flex; gap: 2px; background: transparent; }
  .wave { height: 64px; cursor: ew-resize; touch-action: none; }
  .wave svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  .wave path { stroke: var(--c-source); stroke-width: 1.4; vector-effect: non-scaling-stroke; opacity: 0.85; }
  .nowave { position: absolute; inset: 0; display: grid; place-items: center; color: var(--c-faint); font-size: var(--fs-sm); }
  .wavefrom { position: absolute; right: 6px; top: 4px; font-size: var(--fs-xs); color: var(--c-faint); pointer-events: none; letter-spacing: 0.02em; }
  .wavewait { position: absolute; inset: 22% 0; border-radius: 4px; opacity: 0.6; }
  .cut { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: var(--c-safety); opacity: 0.9; }
  .handle { position: absolute; top: 4px; bottom: 4px; width: 12px; margin-left: -6px; border-radius: 4px; border: none; padding: 0; cursor: ew-resize; background: color-mix(in srgb, var(--c-safety) 75%, white); box-shadow: var(--e-2); touch-action: none; }
  .handle::after { content: ''; position: absolute; inset: -8px -10px; }
  .pin { position: absolute; top: 2px; width: 10px; height: 10px; margin-left: -5px; border-radius: 50% 50% 50% 0; transform: rotate(-45deg); background: var(--c-warn); box-shadow: var(--e-1); }
  .words { height: 18px; }
  .words i { position: absolute; top: 4px; bottom: 4px; border-radius: 3px; background: var(--c-hover); transition: background-color var(--m-base) var(--m-ease); }
  .words i.lit { background: color-mix(in srgb, var(--c-words) 80%, transparent); }
  .marks { height: 24px; overflow: visible; background: var(--c-raised); }
  .mark { position: absolute; top: 5px; height: 14px; min-width: 6px; border-radius: 4px; border: none; padding: 0; cursor: pointer; background: color-mix(in srgb, var(--mc) 55%, transparent); transition-property: transform, background-color; transition-duration: var(--m-fast); }
  .mark:not(.span) { width: 6px; margin-left: -3px; background: var(--mc); }
  .mark.current { background: var(--mc); box-shadow: 0 0 0 2px var(--c-text); }
  .mark:hover { transform: scaleY(1.25); }
  .headwrap { position: absolute; top: 8px; bottom: 8px; left: calc(18px + var(--lab)); right: 18px; pointer-events: none; }
  .playhead { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: var(--c-text); border-radius: 1px; box-shadow: 0 0 10px rgba(255, 255, 255, 0.35); }
  .playhead span { position: absolute; top: -2px; left: 6px; font-size: 11px; padding: 1px 5px; border-radius: 4px; background: var(--c-text); color: var(--c-bg); white-space: nowrap; }
  /* Touch: the decision marks are too thin to tap; a tap on the timeline seeks there, and the decision list
     (44 px rows and buttons) is the way to pick one. Cut handles grow to a 44 px grip. */
  @media (pointer: coarse) {
    .mark { pointer-events: none; min-height: 0; min-width: 0; }
    .handle { min-width: 44px; min-height: 44px; margin-left: -22px; background: transparent; box-shadow: none; }
    .handle::before { content: ""; position: absolute; left: 16px; right: 16px; top: 0; bottom: 0; border-radius: 4px; background: color-mix(in srgb, var(--c-safety) 75%, white); box-shadow: var(--e-2); }
  }
  @media (max-width: 600px) {
    .tl { padding: 10px; --lab: 48px; }
    .rows { row-gap: 6px; }
    .ruler span { display: none; }
    .ruler span:first-child, .ruler span:last-child { display: block; }
    .ruler span:last-child { transform: translateX(-100%); }
    .headwrap { left: calc(10px + var(--lab)); right: 10px; }
    .nowave { padding: 0 10px; text-align: center; font-size: var(--fs-xs); }
  }
</style>
