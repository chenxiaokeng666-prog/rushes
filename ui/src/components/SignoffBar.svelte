<script lang="ts">
  import { Button } from '$lib/components/ui/button';
  import { app } from '../lib/app.svelte';
  import type { SignoffGroup, SignoffStatus } from '../lib/types';
  import { signoffView } from '../lib/reviewModel';
  import Icon from './Icon.svelte';

  let { take, profile, status, onchange }: { take: string; profile: string; status: SignoffStatus | null; onchange: (s: SignoffStatus) => void } = $props();
  let open = $state<SignoffGroup | null>(null);
  let note = $state('');
  let busy = $state(false);

  const names: Record<string, string> = { cut: 'Cut', look: 'Look', package: 'Package' };
  function detail(g: SignoffGroup): string {
    const v = signoffView(g);
    if (v === 'signed') return 'signed';
    if (v === 'stale') return `stale${g.changed.length ? ` · ${g.changed.join(', ')}` : ''}`;
    return g.missing.length ? `missing · run ${g.missing[g.missing.length - 1]}` : 'not signed';
  }
  async function sign() {
    const g = open;
    if (!g) return;
    busy = true;
    try {
      const s = await app.client.sign(take, profile, g.group, note);
      onchange(s);
      app.toast('ok', `${names[g.group]} signed off`);
      open = null;
      note = '';
    } catch (e) {
      app.error(e, `Could not sign ${g.group}`);
    } finally {
      busy = false;
    }
  }
</script>

<div class="bar" role="group" aria-label="Sign-off">
  {#if !status}
    {#each ['cut', 'look', 'package'] as g (g)}<span class="pill skeleton" style="width:120px"></span>{/each}
  {:else}
    {#each status.groups as g, i (g.group)}
      {@const v = signoffView(g)}
      {#if i}<span class="arrow" aria-hidden="true"><Icon name="next" size={12} /></span>{/if}
      <button class="pill {v}" data-group={g.group} data-state={v} title={g.can_sign || v === 'signed' ? '' : 'Sign the groups before it first'} onclick={() => ((open = open?.group === g.group ? null : g), (note = g.note ?? ''))}>
        <i>{#if v === 'signed'}<Icon name="check" size={12} />{:else if v === 'stale'}!{/if}</i>
        <b>{names[g.group]}</b><small>{detail(g)}</small>
      </button>
    {/each}
  {/if}
  {#if open}
    <div class="pop panel enter" role="dialog" aria-label="Sign off {names[open.group]}">
      <h3>Sign off {names[open.group].toLowerCase()}</h3>
      <p>Covers {open.stages.join(', ')}.{#if signoffView(open) === 'stale'} Changed since: {open.changed.join(', ') || 'its inputs'}.{/if}</p>
      {#if open.can_sign}
        <textarea bind:value={note} rows="2" placeholder="Note (optional)" aria-label="Note"></textarea>
        <div class="row"><Button variant="ghost" size="sm" onclick={() => (open = null)}>Cancel</Button><Button variant="default" size="sm" disabled={busy} onclick={sign}>{signoffView(open) === 'signed' ? 'Sign again' : 'Sign off'}</Button></div>
      {:else}
        <p class="muted">{open.missing.length ? `Run up to ${open.missing[open.missing.length - 1]} first.` : 'Sign the earlier groups first.'}</p>
      {/if}
    </div>
  {/if}
</div>

<style>
  .bar { position: relative; display: flex; align-items: center; gap: 6px; }
  .pill { display: inline-flex; align-items: center; gap: 8px; min-height: 36px; padding: 0 14px 0 7px; border-radius: var(--r-pill); background: var(--c-surface); border: 1px solid var(--c-line); cursor: pointer; transition-property: border-color, background-color; transition-duration: var(--m-fast); }
  .pill:hover { background: var(--c-raised); }
  .pill.skeleton { height: 36px; border: none; }
  .pill i { width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center; font-style: normal; font-weight: 700; font-size: 12px; color: var(--c-bg); }
  .signed i { background: var(--c-ok); }
  .stale i { background: var(--c-warn); }
  .missing i { box-shadow: inset 0 0 0 1.5px var(--c-faint); }
  .pill b { font-weight: 600; }
  .pill small { color: var(--c-muted); font-size: var(--fs-sm); max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .stale small { color: var(--c-warn); }
  .arrow { color: var(--c-faint); display: grid; }
  .pop { position: absolute; top: 46px; left: 0; z-index: 20; width: 340px; padding: 14px; box-shadow: var(--e-3); display: flex; flex-direction: column; gap: 8px; }
  .pop h3 { font-size: var(--fs-lg); }
  .pop p { color: var(--c-muted); font-size: var(--fs-sm); }
  textarea { background: var(--c-raised); color: var(--c-text); border: 1px solid var(--c-line); border-radius: var(--r-md); padding: 8px; font: inherit; resize: vertical; }
  .row { display: flex; justify-content: flex-end; gap: 8px; }
  .muted { color: var(--c-muted); }
  @media (pointer: coarse) {
    .pill { min-height: 44px; }
  }
  @media (max-width: 600px) {
    .bar { flex-wrap: wrap; width: 100%; }
    .arrow { display: none; }
    .pill { flex: 1 1 100px; min-width: 0; padding-right: 9px; }
    .pill small { max-width: 100px; }
    .pop { width: min(340px, calc(100vw - 36px)); }
  }
</style>
