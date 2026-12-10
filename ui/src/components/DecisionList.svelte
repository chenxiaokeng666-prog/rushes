<script lang="ts">
  import type { Decision, DecisionKind, FeedbackState } from '../lib/reviewModel';
  import { KIND_COLOR, outdated, tally } from '../lib/reviewModel';
  import { fmtTime } from '../lib/runModel';
  import Icon from './Icon.svelte';

  let {
    list,
    current,
    fb,
    kinds = $bindable(null),
    onseek,
    onvote,
  }: {
    list: Decision[];
    current: number;
    fb: FeedbackState;
    kinds?: Set<DecisionKind> | null;
    onseek: (d: Decision) => void;
    onvote: (d: Decision, a: 'approve' | 'reject') => void;
  } = $props();

  const FILTERS: { label: string; kinds: DecisionKind[] | null }[] = [
    { label: 'All', kinds: null },
    { label: 'Cuts', kinds: ['cut', 'removed', 'trim'] },
    { label: 'Captions', kinds: ['caption'] },
    { label: 'Graphics', kinds: ['graphic', 'overlay', 'chapter', 'move'] },
  ];
  let fi = $state(0);
  $effect(() => {
    const k = FILTERS[fi].kinds;
    kinds = k ? new Set(k) : null;
  });
  const visible = $derived(list.map((d, i) => ({ d, i })).filter(({ d }) => !kinds || kinds.has(d.kind)));
  const counts = $derived(tally(fb, list));

  let box = $state<HTMLOListElement | null>(null);
  $effect(() => {
    const i = current;
    if (i < 0 || !box) return;
    const el = box.querySelector<HTMLElement>(`[data-i="${i}"]`);
    if (!el) return;
    const r = el.getBoundingClientRect();
    const b = box.getBoundingClientRect();
    if (r.top < b.top || r.bottom > b.bottom) el.scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  });
</script>

<section class="dl panel" aria-label="Decisions">
  <header>
    <h2>Decisions</h2>
    <span class="muted num">{counts.approved} approved · {counts.rejected} rejected · {counts.open} open</span>
  </header>
  <div class="filters" role="tablist">
    {#each FILTERS as f, i (f.label)}
      <button role="tab" aria-selected={fi === i} class:on={fi === i} onclick={() => (fi = i)}>{f.label}</button>
    {/each}
  </div>
  {#if !list.length}
    <p class="empty">No decisions yet: run at least up to the cut.</p>
  {:else}
    <ol bind:this={box}>
      {#each visible as { d, i } (d.id)}
        {@const v = fb.votes[d.id]}
        <li class="dec" class:current={i === current} data-i={i} data-id={d.id} aria-current={i === current ? 'true' : undefined}>
          <span class="bar" style="background:{KIND_COLOR[d.kind]}"></span>
          <button class="body" onclick={() => onseek(d)}>
            <span class="top">
              <b>{d.label}</b>
              <span class="tc mono num">{fmtTime(d.t0)}</span>
              {#if d.stale}<span class="badge stale" title="Its stage ran on an older cut; re-run it">stale</span>{/if}
              {#if outdated(fb, d)}<span class="badge old" title="You voted on an earlier version of this decision">changed since your vote</span>{/if}
            </span>
            <span class="text">{d.text}</span>
          </button>
          <span class="acts">
            {#if !d.votable}<span class="ro" title="Shown for context: feedback cannot approve or reject a word trim">info</span>{:else}
            <button class="yn" class:yes={v?.action === 'approve'} aria-pressed={v?.action === 'approve'} aria-label="Approve {d.label}" onclick={() => onvote(d, 'approve')}><Icon name="check" size={14} /></button>
            <button class="yn" class:no={v?.action === 'reject'} aria-pressed={v?.action === 'reject'} aria-label="Reject {d.label}" onclick={() => onvote(d, 'reject')}><Icon name="x" size={14} /></button>
            {/if}
          </span>
        </li>
      {/each}
    </ol>
  {/if}
</section>

<style>
  .dl { display: flex; flex-direction: column; min-height: 0; overflow: hidden; }
  header { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; padding: 14px 16px 8px; }
  h2 { font-size: var(--fs-lg); }
  .muted { color: var(--c-muted); font-size: var(--fs-sm); }
  .filters { display: flex; gap: 4px; padding: 0 12px 8px; border-bottom: 1px solid var(--c-line); }
  .filters button { border: none; background: none; color: var(--c-muted); padding: 5px 10px; border-radius: var(--r-pill); cursor: pointer; font-size: var(--fs-sm); transition-property: background-color, color; transition-duration: var(--m-fast); }
  .filters button.on { background: var(--c-raised); color: var(--c-text); }
  ol { list-style: none; margin: 0; padding: 6px 8px 10px; overflow: auto; flex: 1; }
  .dec { display: grid; grid-template-columns: 3px 1fr auto; gap: 10px; align-items: center; padding: 8px 8px; border-radius: var(--r-md); transition: background-color var(--m-fast) var(--m-ease); }
  .dec:hover { background: var(--c-raised); }
  .dec.current { background: var(--c-accent-soft); box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--c-accent) 45%, transparent); }
  .bar { align-self: stretch; border-radius: 2px; }
  .body { display: flex; flex-direction: column; gap: 2px; min-width: 0; text-align: left; background: none; border: none; padding: 0; cursor: pointer; }
  .top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .top b { font-weight: 600; }
  .tc { color: var(--c-faint); font-size: var(--fs-xs); }
  .text { color: var(--c-muted); font-size: var(--fs-sm); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .current .text { color: var(--c-text); white-space: normal; text-wrap: pretty; }
  .badge { font-size: var(--fs-xs); font-weight: 600; padding: 1px 7px; border-radius: var(--r-pill); }
  .stale { color: var(--c-warn); background: color-mix(in srgb, var(--c-warn) 14%, transparent); }
  .old { color: var(--c-accent); background: var(--c-accent-soft); }
  .acts { display: flex; gap: 6px; }
  @media (pointer: coarse) {
    .acts { gap: 8px; }
    .yn { width: 44px; height: 44px; }
  }
  .yn { width: 32px; height: 32px; border-radius: 9px; display: grid; place-items: center; border: 1px solid var(--c-line); background: var(--c-surface); color: var(--c-muted); cursor: pointer; transition-property: background-color, color, transform; transition-duration: var(--m-fast); }
  .ro { font-size: var(--fs-xs, 11px); color: var(--c-faint, var(--c-muted)); padding: 0 6px; }
  .yn:active { transform: scale(0.94); }
  .yn.yes { background: color-mix(in srgb, var(--c-ok) 18%, transparent); border-color: transparent; color: var(--c-ok); }
  .yn.no { background: color-mix(in srgb, var(--c-bad) 18%, transparent); border-color: transparent; color: var(--c-bad); }
  .empty { padding: 16px; color: var(--c-muted); }
</style>
