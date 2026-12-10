<script lang="ts">
  // The run folders of this take (one per profile): which one is shown, which is running, when each last ran (#16).
  import { app } from '../lib/app.svelte';
  import { ago, runStatusText } from '../lib/runs';
  import type { TakeRuns } from '../lib/takeRuns.svelte';
  import Icon from './Icon.svelte';

  let { profile, runs }: { profile: string; runs: TakeRuns } = $props();
  let open = $state(false);
  let root = $state<HTMLElement | null>(null);
  const cur = $derived(runs.row(profile));

  function pick(p: string) {
    open = false;
    if (p !== profile) app.go({ profile: p, view: app.route.view === 'outputs' ? 'outputs' : 'run' });
  }
  function outside(e: PointerEvent) {
    if (open && root && !root.contains(e.target as Node)) open = false;
  }
  function key(e: KeyboardEvent) {
    if (open && e.key === 'Escape') {
      open = false;
      e.stopPropagation();
    }
  }
</script>

<svelte:window onpointerdown={outside} onkeydown={key} />

<div class="sw" bind:this={root}>
  <button class="cur" aria-haspopup="listbox" aria-expanded={open} aria-label="Run: {profile}{cur ? `, ${runStatusText(cur)}` : ''}. Choose another run of this take" onclick={() => (open = !open)}>
    <i class="dot {cur?.running ? 'live' : (cur?.status ?? 'none')}"></i>
    <span class="p">{profile}</span>
    {#if runs.rows.length > 1}<span class="n num">{runs.rows.length} runs</span>{/if}
    <Icon name="down" size={14} />
  </button>
  {#if open}
    <div class="pop panel" role="listbox" aria-label="Runs of this take">
      {#if !runs.rows.length}
        <p class="empty">No run folders yet. Press Run to make the first one.</p>
      {/if}
      {#each runs.ordered as r (r.profile)}
        <button role="option" aria-selected={r.profile === profile} class:on={r.profile === profile} onclick={() => pick(r.profile)}>
          <i class="dot {r.running ? 'live' : r.status}"></i>
          <span class="txt">
            <b>{r.profile}</b>
            <small>{runStatusText(r)}{#if runs.times[r.profile]}{` · ${ago(runs.times[r.profile])}`}{/if}{#if r.master}{' · master'}{/if}</small>
          </span>
          {#if r.running}<span class="live-tag">Live</span>{/if}
        </button>
      {/each}
    </div>
  {/if}
</div>

<style>
  .sw { position: relative; }
  .cur { display: inline-flex; align-items: center; gap: 8px; min-height: 36px; padding: 0 12px; border-radius: var(--r-pill); border: 1px solid var(--c-line); background: var(--c-surface); color: var(--c-text); cursor: pointer; font-size: var(--fs-sm); }
  .cur .n { color: var(--c-muted); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--c-faint); flex: none; }
  .dot.live { background: var(--c-ok); box-shadow: 0 0 0 3px color-mix(in srgb, var(--c-ok) 22%, transparent); }
  .dot.done { background: var(--c-ok); }
  .dot.failed { background: var(--c-warn); }
  .dot.partial { background: var(--c-accent); }
  .pop { position: absolute; top: calc(100% + 6px); left: 0; z-index: 30; min-width: 320px; padding: 6px; display: grid; gap: 2px; box-shadow: var(--e-2, var(--e-1)); }
  .pop button { display: flex; align-items: center; gap: 12px; min-height: 52px; padding: 6px 12px; border: none; border-radius: var(--r-md); background: transparent; color: var(--c-text); text-align: left; cursor: pointer; }
  .pop button:hover, .pop button.on { background: var(--c-raised); }
  .txt { display: grid; gap: 2px; flex: 1; min-width: 0; }
  .txt small { color: var(--c-muted); font-size: var(--fs-xs); }
  .live-tag { font-size: var(--fs-xs); font-weight: 600; color: var(--c-ok); }
  @media (pointer: coarse) {
    .cur { min-height: 44px; }
    .pop { gap: 8px; }
  }
  .empty { margin: 0; padding: 10px 12px; color: var(--c-muted); font-size: var(--fs-sm); }
  @media (max-width: 600px) {
    .cur { max-width: 170px; padding: 0 9px; }
    .cur .p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .pop { min-width: min(320px, calc(100vw - 20px)); left: auto; right: 0; }
  }
</style>
