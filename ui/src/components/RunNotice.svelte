<script lang="ts">
  import { Button } from '$lib/components/ui/button';
  // One line under the header when the shown run is not the whole story (#16, #18):
  // another profile's run is live on this take, or this run stopped part-way and can resume from its cache.
  import { app } from '../lib/app.svelte';
  import { ago, interrupted } from '../lib/runs';
  import type { Session } from '../lib/session.svelte';
  import type { TakeRuns } from '../lib/takeRuns.svelte';
  import Icon from './Icon.svelte';

  let { s, runs, profile, onresume, busy = false }: { s: Session; runs: TakeRuns; profile: string; onresume: () => void; busy?: boolean } = $props();

  const other = $derived(runs.rows.find((r) => r.running && r.profile !== profile));
  // The stopped stage, unless a run of this profile is going or has since finished in this window.
  const stopped = $derived(!s.active && !(s.run.ended && s.run.ok) ? interrupted(s.status) : null);
</script>

{#if other && !s.active}
  <div class="notice live" role="status">
    <i class="dot"></i>
    <p>A run is going on this take with <b>{other.profile}</b>. This page shows <b>{profile}</b>.</p>
    <Button variant="outline" onclick={() => app.go({ profile: other.profile, view: 'run' })}>Show the live run</Button>
  </div>
{:else if stopped}
  <div class="notice stop" role="status">
    <Icon name="pause" size={16} />
    <p>
      <b>Stopped at {stopped.stage}{#if stopped.at}{`, ${ago(stopped.at)}`}{/if}</b>, before it finished. It was not a failure: a run stops
      like this when it is cancelled or when Rushes is restarted. The {stopped.done} finished stage{stopped.done === 1 ? ' is' : 's are'} kept.
    </p>
    <Button variant="default" disabled={busy} onclick={onresume}><Icon name="play" size={14} />Resume from {stopped.stage}</Button>
  </div>
{/if}

<style>
  .notice { display: flex; align-items: center; gap: 12px; margin: 0 24px 12px; padding: 8px 8px 8px 16px; border-radius: var(--r-lg, var(--r-md)); border: 1px solid var(--c-line); background: var(--c-surface); font-size: var(--fs-sm); }
  .notice p { margin: 0; flex: 1; color: var(--c-muted); }
  .notice b { color: var(--c-text); font-weight: 600; }
  .notice :global([data-slot='button']) { min-height: 44px; }
  .live { border-color: color-mix(in srgb, var(--c-ok) 45%, var(--c-line)); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--c-ok); box-shadow: 0 0 0 3px color-mix(in srgb, var(--c-ok) 22%, transparent); flex: none; }
  .stop { border-color: color-mix(in srgb, var(--c-warn) 45%, var(--c-line)); color: var(--c-warn); }
</style>
