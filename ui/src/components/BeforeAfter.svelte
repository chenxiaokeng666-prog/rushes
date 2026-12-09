<script lang="ts">
  import { app } from '../lib/app.svelte';
  import { fmtTime } from '../lib/runModel';

  let { take, profile, stage, at, compact = false }: { take: string; profile: string; stage: string; at: number; compact?: boolean } = $props();

  // Ask for a new pair only when the playhead rests (a request extracts frames with ffmpeg).
  let t = $state(0);
  $effect(() => {
    const v = at;
    const h = setTimeout(() => (t = Math.round(v * 10) / 10), 250);
    return () => clearTimeout(h);
  });
  let wipe = $state(50);
  let loaded = $state(0);
  let failed = $state<string | null>(null);
  const h = $derived(compact ? 360 : 720);
  const before = $derived(app.client.beforeAfter(take, profile, stage, t, 'before', h));
  const after = $derived(app.client.beforeAfter(take, profile, stage, t, 'after', h));
  $effect(() => {
    void before;
    loaded = 0;
    failed = null;
  });
  function onerr() {
    failed = `No before / after for ${stage} at ${fmtTime(t, true)}.`;
  }
  function key(e: KeyboardEvent) {
    if (e.key === 'ArrowLeft') wipe = Math.max(0, wipe - 5);
    else if (e.key === 'ArrowRight') wipe = Math.min(100, wipe + 5);
    else return;
    e.preventDefault();
    e.stopPropagation();
  }
  function drag(e: PointerEvent) {
    if (e.buttons !== 1 && e.type !== 'pointerdown') return;
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    wipe = Math.min(100, Math.max(0, ((e.clientX - r.left) / r.width) * 100));
  }
</script>

<div class="ba" class:compact data-stage={stage}>
  {#if failed}
    <p class="msg">{failed}</p>
  {:else}
    <!-- svelte-ignore a11y_no_static_element_interactions -->
    <div class="stack" class:ready={loaded >= 2} onpointerdown={drag} onpointermove={drag}>
      <img src={after} alt="{stage}: after" onload={() => loaded++} onerror={onerr} />
      <img class="top" src={before} alt="{stage}: before" style="clip-path: inset(0 {100 - wipe}% 0 0)" onload={() => loaded++} onerror={onerr} />
      <div class="bar" style="left:{wipe}%" role="slider" tabindex="0" aria-label="Before / after wipe" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(wipe)} onkeydown={key}><span></span></div>
      <span class="tag l">Before</span><span class="tag r">After · {stage}</span>
      {#if loaded < 2}<div class="skeleton cover"></div>{/if}
    </div>
  {/if}
</div>

<style>
  .ba { margin-bottom: 12px; }
  .stack { position: relative; aspect-ratio: 16 / 9; border-radius: var(--r-md); overflow: hidden; background: #05060c; cursor: ew-resize; touch-action: none; user-select: none; }
  img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; outline: none; opacity: 0; transition: opacity var(--m-base) var(--m-ease); }
  .ready img { opacity: 1; }
  .bar { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: #fff; box-shadow: 0 0 8px rgba(0, 0, 0, 0.6); }
  .bar span { position: absolute; top: 50%; left: 50%; width: 26px; height: 26px; margin: -13px 0 0 -13px; border-radius: 50%; background: #fff; box-shadow: var(--e-2); }
  .bar::after { content: ''; position: absolute; inset: 0 -14px; }
  .tag { position: absolute; top: 8px; font-size: var(--fs-xs); font-weight: 600; padding: 2px 8px; border-radius: var(--r-pill); background: rgba(8, 9, 18, 0.72); color: #fff; }
  .tag.l { left: 8px; }
  .tag.r { right: 8px; }
  .cover { position: absolute; inset: 0; border-radius: 0; }
  .msg { color: var(--c-muted); font-size: var(--fs-sm); padding: 10px; background: var(--c-raised); border-radius: var(--r-md); }
</style>
