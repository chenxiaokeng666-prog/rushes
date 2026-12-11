<script lang="ts">
  import { Button } from '$lib/components/ui/button';
  import { app } from '../lib/app.svelte';
  import type { Session } from '../lib/session.svelte';
  import { headline, fmtTime } from '../lib/runModel';
  import type { Candidate } from '../lib/agentModel';
  import Icon from './Icon.svelte';

  // Always visible: what the agent is doing, what is next, what it is preparing, what it is deciding between and
  // why it decided. Fed only by structured events; before the agent emits its own (A6/A7), the pipeline's own
  // events fill Now / Up next, labelled as such. The same view renders a finished run's recorded events (audit).
  let { s }: { s: Session } = $props();
  let filter = $state<string>('all');

  const a = $derived(s.agent);
  const r = $derived(s.run);
  const pipelineNow = $derived(r.current ? { text: headline(r.current), stage: r.current } : null);
  const pipelineNext = $derived(
    r.order.filter((n) => r.stages[n].status === 'waiting').slice(0, 3).map((n) => ({ text: headline(n), reason: `${n} after ${r.current ?? 'the current stage'}` })),
  );
  // Not live: a finished, cancelled or recorded run. Then the agent waits on the user, whatever the last `now` said.
  const idle = $derived(r.ended || (!s.active && !r.current));
  const waitingNow = $derived(a.waiting ?? (idle && r.run ? { on: 'user', text: r.ok === false ? 'Waiting for you: the run stopped' : 'Waiting for your review' } : null));
  const now = $derived(waitingNow ? null : (a.now ?? pipelineNow));
  const next = $derived(a.next.length ? a.next : pipelineNext);
  const stages = $derived([...new Set(a.decisions.map((d) => d.stage).filter(Boolean))] as string[]);
  const shown = $derived(filter === 'all' ? a.decisions : a.decisions.filter((d) => d.stage === filter));
  const canWrite = $derived(app.caps.feedback);

  function pick(id: string, c: Candidate) {
    if (!canWrite) return app.toast('info', 'Picking for the agent comes with the feedback step (R3).');
    s.edit((fb, changes) => ({ fb, changes: [...changes.filter((x) => x.id !== id), { id, value: { pick: c.id }, label: `use ${c.label}` }] }));
    app.toast('ok', `Asked the agent to use ${c.label}; save feedback to send it.`);
  }
  function answer(id: string, value: string | null) {
    if (!canWrite) return app.toast('info', 'Answering the agent comes with the feedback step (R3).');
    s.edit((fb, changes) => ({ fb, changes: [...changes.filter((x) => x.id !== id), { id, value: { answer: value ?? 'default' }, label: value ? `answer: ${value}` : 'let the agent decide' }] }));
  }
  const preview = (p?: string) => (p ? app.client.preview(s.take, s.profile, p) : null);
  const ago = (t: number) => (r.started ? fmtTime(Math.max(0, t - r.started)) : '');
</script>

<aside class="agent panel" aria-label="Agent">
  <header>
    <span class="av" aria-hidden="true"><Icon name="bot" size={18} /></span>
    <div><h2>Agent</h2><p>{a.seen ? (r.ended ? 'recorded run' : 'live') : r.run ? 'pipeline view' : 'idle'}</p></div>
  </header>

  <div class="scroll">
    <section>
      <h3 class="label">Now</h3>
      {#if waitingNow}
        <div class="now wait enter" data-testid="agent-now"><Icon name="pause" size={14} /><div><b>{waitingNow.text}</b><span class="st">waiting on {waitingNow.on}</span></div></div>
      {:else if now}
        <div class="now enter" data-testid="agent-now"><i class="pulse" aria-hidden="true"></i><div><b>{now.text}</b>{#if now.stage}<span class="st">{now.stage}</span>{/if}</div></div>
      {:else}
        <p class="quiet">{r.ended ? (r.ok ? 'Finished. Nothing running.' : 'Stopped.') : 'Waiting for a run.'}</p>
      {/if}
    </section>

    {#if !waitingNow && (next.length || a.preparing.length)}
      <section>
        <h3 class="label">Up next</h3>
        <ol class="queue">
          {#each a.preparing as p (p)}<li class="prep"><span class="tag">preparing</span>{p}</li>{/each}
          {#each next as n, i (i)}<li><span>{n.text}</span>{#if n.reason}<small>{n.reason}</small>{/if}</li>{/each}
        </ol>
      </section>
    {/if}

    {#if a.considering}
      {@const c = a.considering}
      <section class="deciding enter" aria-label="Deciding between">
        <h3 class="label">Deciding between</h3>
        <p class="q">{c.question}</p>
        {#if c.criteria.length}<p class="crit">by {c.criteria.join(', ')}</p>{/if}
        <div class="cands">
          {#each c.candidates as cand (cand.id)}
            <div class="cand">
              {#if preview(cand.preview)}<img src={preview(cand.preview)} alt="" />{/if}
              <b>{cand.label}</b>
              {#if cand.score != null}<span class="score num"><i style="width:{Math.round(cand.score * 100)}%"></i>{Math.round(cand.score * 100)}</span>{/if}
              {#if cand.evidence}<small>{cand.evidence}</small>{/if}
              <Button variant="outline" size="sm" onclick={() => pick(c.id, cand)}>Pick this instead</Button>
            </div>
          {/each}
        </div>
      </section>
    {/if}

    {#if a.uncertain.length}
      <section>
        <h3 class="label">Questions for you</h3>
        {#each a.uncertain as u (u.id)}
          <div class="ask enter">
            <p><Icon name="question" size={14} /> {u.question}</p>
            {#if u.default}<small>{u.assumption ? 'Assuming' : 'If you do not answer'}: {u.default}</small>{/if}
            <div class="opts">
              {#each u.options as o (o)}<Button variant="outline" size="sm" onclick={() => answer(u.id, o)}>{o}</Button>{/each}
              <Button variant="ghost" size="sm" onclick={() => answer(u.id, null)}>Let the agent decide</Button>
            </div>
          </div>
        {/each}
      </section>
    {/if}

    <section>
      <div class="dh">
        <h3 class="label">Decisions</h3>
        {#if stages.length > 1}
          <select bind:value={filter} aria-label="Filter decisions by stage">
            <option value="all">all stages</option>
            {#each stages as st (st)}<option value={st}>{st}</option>{/each}
          </select>
        {/if}
      </div>
      {#if shown.length}
        <ol class="decs">
          {#each shown as d (d.id)}
            <li class="enter">
              <div class="top"><b>{d.choice}</b>{#if d.confidence != null}<span class="conf num" title="confidence">{Math.round(d.confidence * 100)}%</span>{/if}</div>
              <p>{d.why}</p>
              {#if d.rejected.length}<p class="rej">not: {d.rejected.map((x) => x.label + (x.why ? ` (${x.why})` : '')).join('; ')}</p>{/if}
              <small>{d.stage ?? ''}{d.decision ? ` · ${d.decision}` : ''} · {ago(d.t)}</small>
            </li>
          {/each}
        </ol>
      {:else}
        <p class="quiet">{a.seen ? 'No decisions yet.' : 'The agent reports each choice here, with its reasons and the options it turned down.'}</p>
      {/if}
    </section>
  </div>
</aside>

<style>
  .agent { display: flex; flex-direction: column; min-height: 0; overflow: hidden; }
  header { display: flex; align-items: center; gap: 10px; padding: 14px 16px; border-bottom: 1px solid var(--c-line); }
  header h2 { font-size: var(--fs-lg); }
  header p { color: var(--c-muted); font-size: var(--fs-xs); }
  .av { width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; color: var(--c-accent); background: var(--c-accent-soft); }
  .scroll { overflow: auto; padding: 8px 16px 16px; display: flex; flex-direction: column; gap: 16px; }
  section h3 { margin: 8px 0 8px; }
  .now { display: flex; gap: 10px; align-items: flex-start; padding: 10px 12px; border-radius: var(--r-md); background: var(--c-raised); border: 1px solid var(--c-line); }
  .now b { display: block; font-weight: 600; }
  .now.wait { color: var(--c-warn); border-color: color-mix(in srgb, var(--c-warn) 35%, var(--c-line)); }
  .now.wait b { color: var(--c-text); }
  .st { font-size: var(--fs-xs); color: var(--c-muted); }
  .pulse { width: 8px; height: 8px; margin-top: 6px; border-radius: 50%; background: var(--c-accent); box-shadow: 0 0 0 4px var(--c-accent-soft); animation: pulse 1.6s ease-in-out infinite; flex: none; }
  .quiet { color: var(--c-muted); font-size: var(--fs-sm); }
  .queue { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 6px; }
  .queue li { display: flex; flex-direction: column; padding: 8px 10px; border-left: 2px solid var(--c-line); }
  .queue li small { color: var(--c-faint); font-size: var(--fs-xs); }
  .queue .prep { flex-direction: row; gap: 8px; align-items: center; border-left-color: var(--c-accent); }
  .tag { font-size: var(--fs-xs); color: var(--c-accent); }
  .deciding { padding: 12px; border-radius: var(--r-lg); border: 1px solid color-mix(in srgb, var(--c-accent) 40%, var(--c-line)); background: var(--c-accent-soft); }
  .deciding h3 { margin-top: 0; }
  .q { font-weight: 600; }
  .crit { color: var(--c-muted); font-size: var(--fs-sm); margin-bottom: 8px; }
  .cands { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .cand { display: flex; flex-direction: column; gap: 6px; padding: 8px; border-radius: var(--r-md); background: var(--c-surface); border: 1px solid var(--c-line); }
  .cand img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 6px; }
  .cand small { color: var(--c-muted); font-size: var(--fs-xs); }
  .score { position: relative; display: flex; align-items: center; gap: 6px; font-size: var(--fs-xs); color: var(--c-muted); }
  .score i { height: 4px; border-radius: 2px; background: var(--c-accent); }
  .ask { padding: 10px; border-radius: var(--r-md); background: var(--c-raised); border: 1px solid var(--c-line); margin-bottom: 8px; }
  .ask p { display: flex; gap: 6px; align-items: flex-start; font-weight: 500; }
  .ask small { color: var(--c-muted); display: block; margin: 4px 0 8px; }
  .opts { display: flex; flex-wrap: wrap; gap: 6px; }
  @media (pointer: coarse) {
    .opts { gap: 8px; }
  }
  .dh { display: flex; align-items: center; justify-content: space-between; }
  select { background: var(--c-raised); color: var(--c-text); border: 1px solid var(--c-line); border-radius: var(--r-sm); padding: 3px 6px; font: inherit; font-size: var(--fs-sm); }
  .decs { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 8px; }
  .decs li { padding: 10px; border-radius: var(--r-md); background: var(--c-raised); border: 1px solid var(--c-line); }
  .decs .top { display: flex; justify-content: space-between; gap: 8px; }
  .decs p { color: var(--c-muted); font-size: var(--fs-sm); margin-top: 2px; }
  .decs .rej { color: var(--c-faint); }
  .decs small { color: var(--c-faint); font-size: var(--fs-xs); }
  .conf { font-size: var(--fs-xs); color: var(--c-accent); }
</style>
