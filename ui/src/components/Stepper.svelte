<script lang="ts">
  import type { RunView, StageView } from '../lib/runModel';
  import { deviceLabel, fmtSecs, stageEta, stageSpeed } from '../lib/runModel';
  import { pipelineLayout } from '../lib/pipelineGraph';
  import Icon from './Icon.svelte';

  let {
    run,
    selected = null,
    lastSecs = {},
    now = 0,
    onselect,
  }: {
    run: RunView;
    selected?: string | null;
    lastSecs?: Record<string, number>;
    now?: number;
    onselect: (stage: string) => void;
  } = $props();

  const graph = $derived(pipelineLayout(run));
  const state = (st: StageView) =>
    st.status === 'done' && st.cache === 'hit' ? 'cached'
      : st.status === 'done' && st.cache === 'skip' ? 'skipped'
        : st.status === 'waiting' ? 'queued'
          : st.status;
  const stateText = (st: StageView) => {
    const s = state(st);
    if (s === 'running') return `${Math.round((st.fraction ?? 0) * 100)}%`;
    return s;
  };
  const detail = (st: StageView) => {
    const bits = [state(st)];
    const dev = st.backend ?? st.lane;
    if (dev) bits.push(deviceLabel(dev).name);
    if (st.status === 'running') {
      const speed = stageSpeed(st, lastSecs, now);
      const left = stageEta(st, lastSecs, now);
      if (speed) bits.push(speed);
      if (left != null) bits.push(`${fmtSecs(left)} left`);
    } else if (st.secs != null) bits.push(fmtSecs(st.secs));
    const parents = graph.parents[st.name] ?? [];
    if (parents.length) bits.push(`after ${parents.join(', ')}`);
    return bits.join(' · ');
  };
</script>

<nav class="pipeline panel" aria-label="Pipeline stages" data-orientation="responsive">
  <div class="legend" aria-hidden="true">
    <span>Pipeline</span>
    <span class="key"><i class="queued"></i>queued <i class="running"></i>running <i class="done"></i>done</span>
  </div>
  <ol class="levels">
    {#each graph.levels as level (level.depth)}
      <li class="level" class:branch={level.stages.length > 1} style="--branches:{level.stages.length}">
        <ol class="branches" aria-label={level.stages.length > 1 ? 'Parallel stages' : undefined}>
          {#each level.stages as name (name)}
            {@const st = run.stages[name]}
            {@const status = state(st)}
            {@const dev = st.backend ?? st.lane}
            <li class="node {status}" class:sel={selected === name}>
              <button
                onclick={() => onselect(name)}
                aria-current={st.status === 'running' ? 'step' : undefined}
                aria-label={st.status === 'running' ? `${name}: running` : `${name}: ${detail(st)}`}
                title="{name} · {detail(st)}"
              >
                <span class="commit" aria-hidden="true">
                  {#if status === 'done' || status === 'cached'}<Icon name="check" size={12} />{:else if status === 'skipped'}<Icon name="minus" size={12} />{:else if status === 'failed'}<Icon name="x" size={12} />{:else if status === 'running'}<i style="--progress:{Math.round((st.fraction ?? 0) * 100)}%"></i>{/if}
                </span>
                <span class="copy">
                  <b>{name}</b>
                  <small class="num">{stateText(st)}{#if dev}<span aria-hidden="true"> · </span>{deviceLabel(dev).name}{/if}</small>
                  {#if st.status === 'running'}
                    <small class="live num">{stageSpeed(st, lastSecs, now) ?? 'working'}{#if stageEta(st, lastSecs, now) != null}<span aria-hidden="true"> · </span>{fmtSecs(stageEta(st, lastSecs, now))} left{/if}</small>
                  {:else if st.secs != null}
                    <small class="time num">{fmtSecs(st.secs)}</small>
                  {/if}
                </span>
              </button>
            </li>
          {/each}
        </ol>
      </li>
    {/each}
  </ol>
</nav>

<style>
  .pipeline { padding: 10px 12px 12px; overflow: hidden; }
  .legend { display: flex; justify-content: space-between; gap: 12px; padding: 0 4px 8px; color: var(--c-faint); font-size: var(--fs-xs); font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; }
  .key { display: inline-flex; align-items: center; gap: 5px; letter-spacing: 0; text-transform: none; font-weight: 500; }
  .key i { width: 7px; height: 7px; border-radius: 50%; border: 1px solid var(--c-faint); margin-left: 5px; }
  .key i.running { border-color: var(--c-text); box-shadow: 0 0 0 2px var(--c-hover); }
  .key i.done { border-color: var(--c-text); background: var(--c-text); }
  .levels, .branches { list-style: none; margin: 0; padding: 0; }
  .levels { display: flex; align-items: stretch; gap: 24px; min-width: max-content; overflow-x: auto; padding: 3px 4px 5px; scrollbar-width: thin; }
  .level { position: relative; display: flex; align-items: center; min-width: 94px; }
  .level:not(:first-child)::before { content: ''; position: absolute; right: 100%; width: 24px; top: 50%; height: 2px; background: var(--c-line); }
  .branches { position: relative; display: grid; gap: 8px; width: 100%; }
  .level.branch .branches::before { content: ''; position: absolute; left: -8px; top: 22px; bottom: 22px; width: 2px; background: var(--c-line); }
  .node { position: relative; min-width: 94px; }
  .node::before { content: ''; position: absolute; left: -8px; top: 50%; width: 8px; height: 2px; background: var(--c-line); }
  .level:first-child .node::before { display: none; }
  .node button { width: 100%; min-height: 48px; display: grid; grid-template-columns: 18px minmax(0, 1fr); align-items: center; gap: 7px; padding: 5px 7px; border: 1px solid var(--c-line); border-radius: var(--r-md); background: var(--c-surface); color: var(--c-text); text-align: left; cursor: pointer; }
  .node button:hover, .node.sel button { border-color: var(--c-text); background: var(--c-raised); }
  .commit { width: 18px; height: 18px; border-radius: 50%; display: grid; place-items: center; border: 2px solid var(--c-faint); color: var(--c-bg); overflow: hidden; }
  .done .commit, .cached .commit { border-color: var(--c-text); background: var(--c-text); }
  .cached .commit { background: var(--c-muted); border-color: var(--c-muted); }
  .skipped .commit { color: var(--c-muted); border-color: var(--c-muted); background: var(--c-raised); }
  .failed .commit { color: #ffffff; border-color: var(--c-bad); background: var(--c-bad); }
  .running .commit { position: relative; border-color: var(--c-text); box-shadow: 0 0 0 4px var(--c-hover); }
  .running .commit i { position: absolute; inset: 3px; border-radius: 50%; background: conic-gradient(var(--c-text) var(--progress), var(--c-line) 0); animation: pulse 1.6s ease-in-out infinite; }
  .copy { display: grid; min-width: 0; line-height: 1.15; }
  .copy b { overflow: hidden; text-overflow: ellipsis; font-size: var(--fs-sm); font-weight: 600; }
  .copy small { color: var(--c-faint); font-size: 10px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-transform: capitalize; }
  .copy .live { color: var(--c-text); text-transform: none; }
  .copy .time { display: none; text-transform: none; }
  .failed .copy small { color: var(--c-bad); }
  @media (hover: hover) {
    .node button:hover .time { display: block; }
  }
  @media (max-width: 1099px) {
    .pipeline { padding: 10px; overflow: visible; }
    .legend { position: sticky; top: 0; z-index: 2; padding: 0 2px 8px; background: var(--c-surface); }
    .key { display: none; }
    .levels { min-width: 0; overflow: visible; display: flex; flex-direction: column; align-items: stretch; gap: 14px; padding: 2px; }
    .level { min-width: 0; width: 100%; display: block; }
    .level:not(:first-child)::before { right: auto; left: 17px; top: -14px; width: 2px; height: 14px; }
    .branches { grid-template-columns: repeat(var(--branches), minmax(0, 1fr)); gap: 8px; }
    .level.branch .branches::before { left: 17px; right: 17px; top: -7px; bottom: auto; width: auto; height: 2px; }
    .node { min-width: 0; }
    .node::before { left: 17px; top: -7px; width: 2px; height: 7px; }
    .level:first-child .node::before { display: block; top: 0; height: 0; }
    .node button { min-height: 52px; grid-template-columns: 20px minmax(0, 1fr); padding: 7px 9px; }
    .commit { width: 20px; height: 20px; }
    .copy b { font-size: var(--fs-sm); }
    .copy small { font-size: 10px; }
  }
  @media (pointer: coarse) {
    .node button { min-height: 52px; }
  }
</style>
