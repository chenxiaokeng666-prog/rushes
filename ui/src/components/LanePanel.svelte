<script lang="ts">
  // SCHED: one row per machine lane (local CPU, local VAAPI, the 5080 worker): what runs there now, what is queued on it
  // and what each queued stage waits on. Shown only when the API reports lanes (`lane` / `waits_on`).
  import Icon from './Icon.svelte';
  import { fmtSecs, headline, waitText, type LaneRow, type RunView } from '../lib/runModel';

  let { rows, run }: { rows: LaneRow[]; run: RunView } = $props();
  // Stages that wait but have no lane yet (the scheduler has not placed them).
  const unplaced = $derived(run.order.map((n) => run.stages[n]).filter((st) => st.status === 'waiting' && !st.lane && st.waits_on.length));
</script>

<section class="panel card lanes" aria-label="Machine lanes">
  <header><span class="label">Lanes</span><div class="sp"></div><span class="muted num small">{rows.length} machine{rows.length === 1 ? '' : 's'}</span></header>
  <ul>
    {#each rows as row (row.id)}
      <li class="lane {row.kind}" aria-label="Lane {row.label}">
        <div class="lh">
          <span class="ic" aria-hidden="true"><Icon name={row.kind === 'remote' ? 'cloud' : 'chip'} size={15} /></span>
          <b>{row.label}</b>
          <span class="muted small num">{[row.running.length ? '' : 'idle', row.done ? `${row.done} done` : ''].filter(Boolean).join(' · ')}</span>
        </div>
        {#each row.running as st (st.name)}
          <div class="run" style="--f:{st.fraction ?? 0}">
            <span class="nm">{st.name}</span>
            <span class="bar" aria-hidden="true"><i></i></span>
            <span class="num small">{Math.round((st.fraction ?? 0) * 100)}%</span>
            <span class="sr">{headline(st.name)}{st.eta_s != null ? `, ${fmtSecs(st.eta_s)} left` : ''}</span>
          </div>
        {/each}
        {#each row.queued.slice(0, 3) as st (st.name)}
          <p class="q small"><span class="nm">{st.name}</span>{#if st.waits_on.length}<span class="w">waits {st.waits_on.map((w) => waitText(w, run)).join(', ')}</span>{:else}<span class="w">queued</span>{/if}</p>
        {/each}
        {#if row.queued.length > 3}<p class="q small muted">+{row.queued.length - 3} more queued</p>{/if}
      </li>
    {/each}
  </ul>
  {#if unplaced.length}
    <p class="q small unplaced"><span class="nm">{unplaced[0].name}</span><span class="w">waits {unplaced[0].waits_on.map((w) => waitText(w, run)).join(', ')}{unplaced.length > 1 ? ` (+${unplaced.length - 1})` : ''}</span></p>
  {/if}
</section>

<style>
  .card { padding: 16px; }
  header { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
  .sp { flex: 1; }
  .muted { color: var(--c-muted); }
  .small { font-size: var(--fs-sm); }
  ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }
  .lane { background: var(--c-raised); border: 1px solid var(--c-line); border-radius: var(--r-md); padding: 8px 10px; }
  .lh { display: flex; align-items: center; gap: 8px; }
  .lh b { font-weight: 600; flex: 1; }
  .ic { width: 24px; height: 24px; border-radius: 7px; display: grid; place-items: center; color: var(--c-muted); background: var(--c-surface); }
  .lane.gpu .ic, .lane.remote .ic { color: var(--c-picture); }
  .run { display: grid; grid-template-columns: auto 1fr auto; gap: 8px; align-items: center; margin-top: 6px; }
  .nm { font-weight: 500; }
  .bar { height: 6px; border-radius: 3px; background: var(--c-surface); overflow: hidden; }
  .bar i { display: block; height: 100%; width: calc(var(--f) * 100%); background: var(--c-picture); transition: width var(--m-slow) var(--m-ease); }
  .q { display: flex; gap: 8px; margin: 4px 0 0; color: var(--c-muted); }
  .q .nm { color: var(--c-text); }
  .q .w { color: var(--c-warn); }
  .unplaced { margin-top: 8px; }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
</style>
