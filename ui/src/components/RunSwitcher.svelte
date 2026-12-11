<script lang="ts">
  import * as DropdownMenu from '$lib/components/ui/dropdown-menu';
  import { app } from '../lib/app.svelte';
  import { ago, runStatusText } from '../lib/runs';
  import type { TakeRuns } from '../lib/takeRuns.svelte';
  import Icon from './Icon.svelte';

  let { profile, runs }: { profile: string; runs: TakeRuns } = $props();
  const cur = $derived(runs.row(profile));

  function pick(p: string) {
    if (p !== profile) app.go({ profile: p, view: app.route.view === 'outputs' ? 'outputs' : 'run' });
  }
</script>

<DropdownMenu.Root>
  <DropdownMenu.Trigger>
    {#snippet child({ props })}
      <button {...props} class="cur" aria-label="Run: {profile}{cur ? `, ${runStatusText(cur)}` : ''}. Choose another run of this take">
        <i class="dot {cur?.running ? 'live' : (cur?.status ?? 'none')}"></i>
        <span class="p">{profile}</span>
        {#if runs.rows.length > 1}<span class="n num">{runs.rows.length} runs</span>{/if}
        <Icon name="down" size={14} />
      </button>
    {/snippet}
  </DropdownMenu.Trigger>
  <DropdownMenu.Content align="start" class="run-menu min-w-72" aria-label="Runs of this take">
    {#if !runs.rows.length}
      <DropdownMenu.Label class="run-empty">No run folders yet. Press Run to make the first one.</DropdownMenu.Label>
    {/if}
    {#each runs.ordered as r (r.profile)}
      <DropdownMenu.Item class="run-option" aria-current={r.profile === profile ? 'true' : undefined} onSelect={() => pick(r.profile)}>
        <i class="dot {r.running ? 'live' : r.status}"></i>
        <span class="txt">
          <b>{r.profile}</b>
          <small>{runStatusText(r)}{#if runs.times[r.profile]}{` · ${ago(runs.times[r.profile])}`}{/if}{#if r.master}{' · master'}{/if}</small>
        </span>
        {#if r.running}<span class="live-tag">Live</span>{/if}
        {#if r.profile === profile}<Icon name="check" size={14} />{/if}
      </DropdownMenu.Item>
    {/each}
  </DropdownMenu.Content>
</DropdownMenu.Root>

<style>
  .cur { display: inline-flex; align-items: center; gap: 8px; min-height: 36px; padding: 0 12px; border-radius: var(--r-pill); border: 1px solid var(--c-line); background: var(--c-surface); color: var(--c-text); cursor: pointer; font-size: var(--fs-sm); }
  .cur .n { color: var(--c-muted); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--c-faint); flex: none; }
  .dot.live { background: var(--c-ok); box-shadow: 0 0 0 3px color-mix(in srgb, var(--c-ok) 22%, transparent); }
  .dot.done { background: var(--c-ok); }
  .dot.failed { background: var(--c-warn); }
  .dot.partial { background: var(--c-accent); }
  :global(.run-option) { min-height: 52px; gap: 12px !important; padding: 6px 10px !important; }
  :global(.run-option .txt) { display: grid; gap: 2px; flex: 1; min-width: 0; }
  :global(.run-option .txt small) { color: var(--c-muted); font-size: var(--fs-xs); }
  :global(.run-option .live-tag) { font-size: var(--fs-xs); font-weight: 600; color: var(--c-ok); }
  :global(.run-empty) { max-width: 280px; padding: 10px 12px; color: var(--c-muted); font-size: var(--fs-sm); white-space: normal; }
  @media (pointer: coarse) {
    .cur { min-height: 44px; }
    :global(.run-option) { min-height: 52px; }
  }
  @media (max-width: 600px) {
    .cur { max-width: 148px; padding: 0 9px; }
    .cur .p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .cur .n { display: none; }
    :global(.run-menu) { max-width: calc(100vw - 20px); }
  }
</style>
