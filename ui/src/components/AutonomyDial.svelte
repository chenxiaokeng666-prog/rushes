<script lang="ts">
  import { app } from '../lib/app.svelte';
  import { autonomy, type Autonomy } from '../lib/autonomy.svelte';
  const opts: { v: Autonomy; label: string; hint: string }[] = [
    { v: 'hands-off', label: 'Hands-off', hint: 'The agent runs everything to the end; you can still watch and review every choice.' },
    { v: 'guided', label: 'Guided', hint: 'The profile decides where the run stops for you.' },
    { v: 'hands-on', label: 'Hands-on', hint: 'The render waits until you sign off the cut, the look and the package.' },
  ];
  // Hands-on needs a serve that takes `signoff: true` (capabilities.signoff); without it the run is guided.
  const NEEDS = 'Hands-on needs a newer serve (sign-off on run); this one runs it as Guided.';
  const off = (v: Autonomy) => v === 'hands-on' && app.capsLoaded && !app.caps.signoff;
  const shown = $derived(off(autonomy.level) ? 'guided' : autonomy.level);
  const idx = $derived(opts.findIndex((o) => o.v === shown));
</script>

<div class="dial" role="radiogroup" aria-label="Autonomy for the next run" style="--i:{idx}">
  <span class="thumb" aria-hidden="true"></span>
  {#each opts as o (o.v)}
    <button role="radio" aria-checked={shown === o.v} aria-disabled={off(o.v)} title={off(o.v) ? NEEDS : o.hint} class:on={shown === o.v} class:off={off(o.v)} onclick={() => (off(o.v) ? app.toast('info', NEEDS) : autonomy.set(o.v))}>{o.label}</button>
  {/each}
</div>

<style>
  .dial { position: relative; display: grid; grid-template-columns: repeat(3, 1fr); padding: 3px; border-radius: var(--r-pill); background: var(--c-surface); border: 1px solid var(--c-line); }
  .thumb { position: absolute; top: 3px; bottom: 3px; left: 3px; width: calc((100% - 6px) / 3); border-radius: var(--r-pill); background: var(--c-accent-soft); border: 1px solid color-mix(in srgb, var(--c-accent) 45%, transparent); transform: translateX(calc(var(--i) * 100%)); transition: transform var(--m-base) var(--m-ease); }
  button { position: relative; border: none; background: none; color: var(--c-muted); font-size: var(--fs-sm); font-weight: 500; padding: 5px 12px; min-height: 30px; cursor: pointer; border-radius: var(--r-pill); transition: color var(--m-fast); }
  button.on { color: var(--c-text); }
  button.off { color: var(--c-faint); cursor: not-allowed; }
</style>
