<script lang="ts">
  // How much the next run stops for you. The mapping to CLI flags is in lib/autonomy.svelte.ts and unchanged; this
  // component only explains it: which sign-off stops (cut, look, package) this run will make, in words that resolve
  // Guided against the current profile's review.signoff.
  import { app } from '../lib/app.svelte';
  import { autonomy, type Autonomy } from '../lib/autonomy.svelte';
  import { SIGNOFF_DOCS_URL } from '../lib/home';
  import { describeAutonomy, STOPS } from '../lib/autonomy-text';
  import { RadioGroup } from 'bits-ui';

  let { take = null, profile = null }: { take?: string | null; profile?: string | null } = $props();

  const opts: { v: Autonomy; label: string; hint: string }[] = [
    { v: 'hands-off', label: 'Hands-off', hint: 'Never stops: renders straight through. You can still review every choice.' },
    { v: 'guided', label: 'Guided', hint: 'Stops where the profile says (review.signoff).' },
    { v: 'hands-on', label: 'Hands-on', hint: 'Stops before the render until you sign off the cut, the look and the package.' },
  ];
  // Hands-on needs a serve that takes `signoff: true` (capabilities.signoff); without it the run is guided.
  const NEEDS = 'Hands-on needs a newer serve (sign-off on run); this one runs it as Guided.';
  const off = (v: Autonomy) => v === 'hands-on' && app.capsLoaded && !app.caps.signoff;
  const shown = $derived(off(autonomy.level) ? 'guided' : autonomy.level);
  const idx = $derived(opts.findIndex((o) => o.v === shown));
  let dialValue = $state<Autonomy>('hands-off');
  $effect(() => { dialValue = shown; });

  // Whether the current profile pauses for sign-off (review.signoff), from the sign-off status of this take.
  let profilePauses = $state<boolean | null>(null);
  $effect(() => {
    const t = take, p = profile;
    profilePauses = null;
    if (!t || !p) return;
    let gone = false;
    app.client.signoff(t, p).then((r) => { if (!gone) profilePauses = r.enforced; }, () => { if (!gone) profilePauses = null; });
    return () => { gone = true; };
  });
  const said = $derived(describeAutonomy(shown, profilePauses));
  function choose(v: string) {
    const level = v as Autonomy;
    if (off(level)) {
      dialValue = shown;
      app.toast('info', NEEDS);
    }
    else autonomy.set(level);
  }
</script>

<div class="autonomy">
  <RadioGroup.Root class="dial" bind:value={dialValue} onValueChange={choose} aria-label="Autonomy for the next run" aria-describedby="autonomy-says" style="--i:{idx}">
    <span class="thumb" aria-hidden="true"></span>
    {#each opts as o (o.v)}
      <RadioGroup.Item value={o.v} aria-disabled={off(o.v) ? 'true' : undefined} title={off(o.v) ? NEEDS : o.hint} class="{shown === o.v ? 'on' : ''} {off(o.v) ? 'off' : ''}">
        {#snippet children()}{o.label}{/snippet}
      </RadioGroup.Item>
    {/each}
  </RadioGroup.Root>
  <!-- Under the header row (TakeShell leaves room at its bottom edge): the stops this run makes, and why. -->
  <div class="says" data-testid="autonomy-says">
    <ol class="stops" aria-label="Sign-off stops for the next run">
      {#each STOPS as g (g)}
        <li class:lit={said.stops.includes(g)} aria-label="{g}: {said.stops.includes(g) ? 'stops for you' : 'no stop'}">{g}</li>
      {/each}
    </ol>
    <span class="txt" id="autonomy-says">{said.text}</span>
    <a href={SIGNOFF_DOCS_URL} target="_blank" rel="noreferrer noopener">What's this?</a>
  </div>
</div>

<style>
  .autonomy { min-width: 0; display: flex; flex-direction: column; gap: 4px; }
  :global(.dial) { position: relative; flex-shrink: 0; display: grid; grid-template-columns: repeat(3, 1fr); padding: 3px; border-radius: var(--r-pill); background: var(--c-surface); border: 1px solid var(--c-line); }
  .thumb { position: absolute; top: 3px; bottom: 3px; left: 3px; width: calc((100% - 6px) / 3); border-radius: var(--r-pill); background: var(--c-accent-soft); border: 1px solid color-mix(in srgb, var(--c-accent) 45%, transparent); transform: translateX(calc(var(--i) * 100%)); transition: transform var(--m-base) var(--m-ease); }
  :global(.dial [role='radio']) { white-space: nowrap; position: relative; border: none; background: none; color: var(--c-muted); font-size: var(--fs-sm); font-weight: 500; padding: 5px 12px; min-height: 30px; cursor: pointer; border-radius: var(--r-pill); transition: color var(--m-fast); }
  :global(.dial [role='radio'].on) { color: var(--c-text); }
  :global(.dial [role='radio'].off) { color: var(--c-faint); cursor: not-allowed; }
  .says { display: flex; align-items: baseline; justify-content: flex-end; gap: 10px; font-size: var(--fs-xs); color: var(--c-muted); white-space: nowrap; min-width: 0; }
  .stops { display: inline-flex; gap: 8px; margin: 0; padding: 0; list-style: none; flex-shrink: 0; }
  .stops li { display: inline-flex; align-items: center; gap: 4px; color: var(--c-faint); }
  .stops li::before { content: ''; width: 6px; height: 6px; border-radius: 50%; border: 1px solid currentColor; box-sizing: border-box; }
  .stops li.lit { color: var(--c-text); font-weight: 600; }
  .stops li.lit::before { background: currentColor; }
  .txt { overflow: hidden; text-overflow: ellipsis; min-width: 0; }
  .says a { color: var(--c-text); text-decoration: underline; text-underline-offset: 2px; flex-shrink: 0; }
  @media (max-width: 1399px) {
    .stops { display: none; }
  }
  @media (max-width: 600px) {
    :global(.dial) { width: 100%; }
    :global(.dial [role='radio']) { padding-inline: 6px; }
    .says { justify-content: flex-start; gap: 6px; }
    .txt { flex: 1; }
  }
  @media (pointer: coarse) {
    :global(.dial [role='radio']) { min-height: 44px; }
  }
</style>
