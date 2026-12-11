<script lang="ts">
  import { Button } from '$lib/components/ui/button';
  import { app } from '../lib/app.svelte';
  import { fmtTime } from '../lib/runModel';

  let {
    take, profile, stage, at, compact = false, onstage,
  }: { take: string; profile: string; stage: string; at: number; compact?: boolean; onstage?: (stage: string) => void } = $props();

  // Ask for a new pair only when the playhead rests (a request extracts frames with ffmpeg).
  let t = $state(0);
  $effect(() => {
    const v = at;
    const h = setTimeout(() => (t = Math.round(v * 10) / 10), 250);
    return () => clearTimeout(h);
  });
  let wipe = $state(50);
  let loaded = $state(0);
  let failed = $state<{ message: string; fix: string } | null>(null);
  const h = $derived(compact ? 360 : 720);
  const before = $derived(app.client.beforeAfter(take, profile, stage, t, 'before', h));
  const after = $derived(app.client.beforeAfter(take, profile, stage, t, 'after', h));
  // Both pictures are fetched (not <img src>), so a failure on either side carries the server's reason and fix
  // in its error envelope, without asking ffmpeg for the same frame again (on a real run the stage pictures are
  // removed once the master passes, and the server says how to keep them).
  type Why = { message: string; fix: string };
  let pics = $state<{ before: string; after: string } | null>(null);
  async function pic(url: string): Promise<string> {
    const r = await fetch(url, { credentials: 'same-origin' });
    if (r.ok) return URL.createObjectURL(await r.blob());
    let env: { error?: { message?: string; fix?: string } } | null = null;
    try {
      env = await r.json();
    } catch {
      /* not an envelope */
    }
    throw { message: env?.error?.message ?? `No before / after for ${stage} at ${fmtTime(t, true)}.`, fix: env?.error?.fix ?? '' } satisfies Why;
  }
  $effect(() => {
    const b = before;
    const a = after;
    let dead = false;
    const made: string[] = [];
    loaded = 0;
    failed = null;
    pics = null;
    void Promise.allSettled([pic(b), pic(a)]).then(([x, y]) => {
      for (const r of [x, y]) if (r.status === 'fulfilled') made.push(r.value);
      if (dead) return made.forEach((u) => URL.revokeObjectURL(u));
      if (x.status === 'fulfilled' && y.status === 'fulfilled') pics = { before: x.value, after: y.value };
      else failed = ((x.status === 'rejected' ? x.reason : (y as PromiseRejectedResult).reason) as Why) ?? { message: 'No before / after here.', fix: '' };
    });
    return () => {
      dead = true;
      made.forEach((u) => URL.revokeObjectURL(u));
    };
  });
  function onerr() {
    failed = { message: `The ${stage} picture at ${fmtTime(t, true)} could not be shown.`, fix: '' };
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
    <div class="stack empty" role="status">
      <div class="why">
        <p class="m">{failed.message}</p>
        {#if failed.fix}<p class="fix">Fix: <code class="mono">{failed.fix}</code></p>{/if}
        {#if onstage && stage !== 'render'}
          <Button variant="outline" size="sm" onclick={() => onstage('render')}>Compare with the master instead</Button>
        {/if}
      </div>
    </div>
  {:else}
    <!-- svelte-ignore a11y_no_static_element_interactions -->
    <div class="stack" class:ready={loaded >= 2} onpointerdown={drag} onpointermove={drag}>
      {#if pics}<img src={pics.after} alt="{stage}: after" onload={() => loaded++} onerror={onerr} />
      <img class="top" src={pics.before} alt="{stage}: before" style="clip-path: inset(0 {100 - wipe}% 0 0)" onload={() => loaded++} onerror={onerr} />{/if}
      <div class="bar" style="left:{wipe}%" role="slider" tabindex="0" aria-label="Before / after wipe" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(wipe)} onkeydown={key}><span></span></div>
      <span class="tag l">Before</span><span class="tag r">After · {stage}</span>
      {#if loaded < 2}<div class="skeleton cover"></div>{/if}
    </div>
  {/if}
</div>

<style>
  .ba { margin-bottom: 12px; }
  .stack { position: relative; aspect-ratio: 16 / 9; border-radius: var(--r-md); overflow: hidden; background: #000000; cursor: ew-resize; touch-action: none; user-select: none; }
  img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; outline: none; opacity: 0; transition: opacity var(--m-base) var(--m-ease); }
  .ready img { opacity: 1; }
  .bar { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px; background: #fff; box-shadow: 0 0 8px rgba(0, 0, 0, 0.6); }
  .bar span { position: absolute; top: 50%; left: 50%; width: 26px; height: 26px; margin: -13px 0 0 -13px; border-radius: 50%; background: #fff; box-shadow: var(--e-2); }
  .bar::after { content: ''; position: absolute; inset: 0 -14px; }
  /* Touch: a 44 px grip around the line and a 44 px knob. */
  @media (pointer: coarse) {
    .bar { width: 44px; margin-left: -22px; background: transparent; box-shadow: none; }
    .bar::before { content: ''; position: absolute; top: 0; bottom: 0; left: 21px; width: 2px; background: #fff; box-shadow: 0 0 8px rgba(0, 0, 0, 0.6); }
    .bar span { width: 44px; height: 44px; margin: -22px 0 0 -22px; }
  }
  .tag { position: absolute; top: 8px; font-size: var(--fs-xs); font-weight: 600; padding: 2px 8px; border-radius: var(--r-pill); background: rgba(0, 0, 0, 0.72); color: #fff; }
  .tag.l { left: 8px; }
  .tag.r { right: 8px; }
  .cover { position: absolute; inset: 0; border-radius: 0; }
  .empty { display: grid; place-items: center; cursor: default; background: var(--c-raised); }
  .why { max-width: 70%; text-align: center; display: grid; gap: 10px; justify-items: center; }
  .why .m { color: var(--c-text); font-size: var(--fs-sm); margin: 0; }
  .why .fix { color: var(--c-muted); font-size: var(--fs-xs); margin: 0; }
  .why code { overflow-wrap: anywhere; }
</style>
