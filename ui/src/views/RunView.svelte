<script lang="ts">
  import { Button } from '$lib/components/ui/button';
  import { onMount, untrack } from 'svelte';
  import { app } from '../lib/app.svelte';
  import type { Session } from '../lib/session.svelte';
  import { bindKeys } from '../lib/keys';
  import { deviceLabel, fmtSecs, headline, lanes, leadStage, overallProgress, runEta, stageEta, stageSpeed, withSchedStatus, withStatus } from '../lib/runModel';
  import { nearestFrame, newestFrame, type KeptFrame } from '../lib/frameStrip';
  import LiveScrub from '../components/LiveScrub.svelte';
  import LanePanel from '../components/LanePanel.svelte';
  import Stepper from '../components/Stepper.svelte';
  import LiveFrame from '../components/LiveFrame.svelte';
  import Ring from '../components/Ring.svelte';
  import Timeline from '../components/Timeline.svelte';
  import Icon from '../components/Icon.svelte';
  import EmptyState from '../components/EmptyState.svelte';
  import BeforeAfter from '../components/BeforeAfter.svelte';

  let { s, onstart }: { s: Session; onstart?: () => void | Promise<void> } = $props();
  let selected = $state<string | null>(null);
  let scrub = $state(0);
  let strip = $state(true);
  let clock = $state(Date.now() / 1000);

  // Lanes and waits (SCHED) from the stream, filled in from run state for stages the stream has not placed.
  const r = $derived(withSchedStatus(withStatus(s.run, s.status?.stages), s.status?.stages, s.status?.schedule?.deps, s.status?.schedule?.mode));
  // The lane view is for a run in progress; after it, the Device card sums up where stages ran.
  const laneRows = $derived(r.run && !r.ended ? lanes(r) : []);
  const cur = $derived(leadStage(r, s.lastSecs));
  const focus = $derived(selected ? r.stages[selected] : cur);
  const liveNow = $derived(r.ended ? (r.lastT ?? clock) : Math.max(r.lastT ?? 0, clock));
  const eta = $derived(runEta(r, s.lastSecs, liveNow));
  const stageLeft = $derived(cur ? stageEta(cur, s.lastSecs, liveNow) : null);
  const speed = $derived(cur ? stageSpeed(cur, s.lastSecs, liveNow) : null);
  const activeNames = $derived(new Set(s.run.order));
  const completion = $derived.by(() => {
    const total = r.order.length;
    const rerun = r.order.filter((n) => activeNames.has(n)).length;
    const cached = r.order.filter((n) => !activeNames.has(n) && r.stages[n].status === 'done').length;
    if (r.ended && total && rerun < total && cached) return `${total} stages: ${cached} cached, ${rerun} re-run in ${fmtSecs(r.secs)}`;
    if (r.ended) return `${r.doneCount} of ${total} stages in ${fmtSecs(r.secs)}`;
    return `${r.doneCount} of ${total} stages done`;
  });
  // Null (indeterminate) only while a run is starting; idle with no run is an empty ring.
  const overall = $derived(overallProgress(r, s.lastSecs));
  const gatesBad = $derived(r.gates.filter((g) => !g.ok && !g.warn_only).length);
  const gatesWarn = $derived(r.gates.filter((g) => !g.ok && g.warn_only).length);
  const devices = $derived(
    r.order.map((n) => r.stages[n]).filter((st) => st.backend).map((st) => ({ stage: st.name, engine: st.engine, ...deviceLabel(st.backend) })),
  );
  const nowDevice = $derived(cur ? deviceLabel(cur.backend ?? cur.lane) : devices.length ? devices[devices.length - 1] : deviceLabel(null));
  const lastFrameT = $derived.by(() => {
    let best: { seq: number; t: number | null } | null = null;
    for (const n of r.order) {
      const f = r.stages[n].frame;
      if (f && (!best || f.seq > best.seq)) best = { seq: f.seq, t: f.t_out };
    }
    return best?.t ?? null;
  });
  const PICTURE = new Set(['skin', 'bokeh', 'render']);

  // #22 live scrub: the stage whose rendered frames to scrub (the running one, else the last that kept frames).
  const autoStage = $derived.by(() => {
    const fs = s.frames.byStage;
    if (r.current && fs[r.current]?.length) return r.current;
    let best: string | null = null;
    let seq = -1;
    for (const n of r.order) {
      const f = newestFrame(fs[n] ?? []);
      if (f && f.seq > seq) [best, seq] = [n, f.seq];
    }
    return best;
  });
  let following = $state(true);
  let pinned = $state<KeptFrame | null>(null);
  // While the user holds a rendered frame, the scrub stays on that stage even if a later stage starts sending frames;
  // following, it moves to the newest stage.
  let holdStage = $state<string | null>(null);
  $effect(() => {
    const f = following;
    untrack(() => (holdStage = f ? null : (holdStage ?? autoStage)));
  });
  const scrubStage = $derived(!following && holdStage ? holdStage : autoStage);
  const kept = $derived(scrubStage ? (s.frames.byStage[scrubStage] ?? []) : []);
  // With kept frames on the server (frame_history), a page opened mid-run loads what was rendered before it.
  $effect(() => {
    const st = r.current;
    if (st && app.caps.frame_history && !untrack(() => s.frames.byStage[st])) s.frames.reload(st, true);
  });

  // The playhead follows the live frame while following; a pinned frame holds it; moving the timeline playhead by
  // hand while frames are kept pins the nearest rendered frame (the timeline is a second scrub bar).
  let autoT = -1;
  const setScrub = (t: number) => {
    autoT = t;
    scrub = t;
  };
  $effect(() => {
    const t = lastFrameT;
    if (t != null && !r.ended && following) untrack(() => setScrub(t));
  });
  $effect(() => {
    const p = pinned;
    if (p) untrack(() => setScrub(p.t_out));
  });
  $effect(() => {
    const t = scrub;
    untrack(() => {
      if (t === autoT || !kept.length || r.ended) return;
      const f = nearestFrame(kept, t);
      if (f) {
        following = false;
        pinned = f;
        autoT = f.t_out;
      }
    });
  });

  onMount(() =>
    bindKeys([
      { keys: 'F', what: 'Show or hide the stage strip', group: 'Run', run: () => (strip = !strip) },
      { keys: 'R', what: 'Re-run the selected stage', group: 'Run', run: () => void rerun() },
      { keys: 'ArrowLeft / ArrowRight', what: 'Select the previous or next stage', group: 'Run', run: (e) => step(e.key === 'ArrowLeft' ? -1 : 1) },
    ]),
  );
  onMount(() => {
    const timer = window.setInterval(() => (clock = Date.now() / 1000), 500);
    return () => window.clearInterval(timer);
  });

  function step(d: number) {
    const i = r.order.indexOf(selected ?? r.current ?? r.order[0]);
    selected = r.order[Math.min(r.order.length - 1, Math.max(0, i + d))] ?? null;
  }
  async function rerun() {
    const stage = selected ?? r.current;
    if (!stage) return;
    try {
      await app.client.rerun(s.take, s.profile, stage);
      app.toast('ok', `Re-running ${stage}`);
      await s.refreshRun();
    } catch (e) {
      app.error(e, `Could not re-run ${stage}`);
    }
  }
  const thumbFor = (name: string) => {
    const st = r.stages[name];
    const img = [...st.previews].reverse().find((p) => p.kind === 'image');
    if (img) return app.client.preview(s.take, s.profile, img.path);
    if (st.frame) return app.client.live(s.take, s.profile, name, st.frame.seq);
    return null;
  };
  const tiles = $derived(r.order.filter((n) => r.stages[n] && (r.stages[n].status === 'running' || thumbFor(n))));

  import SourceList from '../components/SourceList.svelte';
</script>

{#if !r.run && (s.conn === 'live' || s.conn === 'norun') && !s.status}
  <div class="fresh">
    <div class="left"><LiveFrame {s} {onstart} /></div>
    <aside class="side">
      <section class="panel card">
        <header><span class="label">What happens next</span></header>
        <p class="muted small">Start the run and every stage, its frames and the agent's choices appear here while it works. You review each decision before the master is made.</p>
      </section>
      {#if s.sources.length}
        <section class="panel card" aria-label="Sources of this take">
          <header><span class="label">Sources</span><div class="sp"></div><span class="muted num">{s.sources.length} file{s.sources.length === 1 ? '' : 's'}</span></header>
          <SourceList sources={s.sources} />
        </section>
      {/if}
    </aside>
  </div>
{:else}
  <div class="run">
    {#if r.order.length}
      <Stepper run={r} {selected} lastSecs={s.lastSecs} now={liveNow} onselect={(n) => (selected = selected === n ? null : n)} />
    {:else if s.conn === 'live' || s.conn === 'norun'}
      <div class="panel norun">No run yet for this profile: the pipeline's stages appear here as soon as it starts.</div>
    {:else}
      <div class="panel skeleton" style="height:76px"></div>
    {/if}

    <div class="grid">
      <div class="left">
        <LiveFrame {s} {onstart} fit pinned={following ? null : pinned} pinnedStage={scrubStage} />
        {#if scrubStage && kept.length}
          <LiveScrub frames={kept} stage={scrubStage} duration={s.duration} bind:following bind:pinned />
        {/if}
        {#if strip && tiles.length}
          <!-- Only stages with a picture (their last frame or preview image), and the one running: they fit the row. -->
          <div class="strip" aria-label="Stage previews">
            {#each tiles as name (name)}
              {@const st = r.stages[name]}
              {@const th = thumbFor(name)}
              <button class="sc {st.status}" class:sel={selected === name} style="--c:var(--c-{st.layer})" onclick={() => (selected = selected === name ? null : name)}>
                <span class="th">{#if th}<img src={th} alt="" loading="lazy" />{/if}</span>
                <span class="nm"><b>{name}</b><span class="num">{st.status === 'done' ? (st.cache === 'hit' ? 'cached' : st.cache === 'skip' ? 'skip' : fmtSecs(st.secs)) : st.status === 'running' ? `${Math.round((st.fraction ?? 0) * 100)}%` : ''}</span></span>
              </button>
            {/each}
          </div>
        {/if}
      </div>

      <div class="side">
        {#if focus && selected}
          <section class="panel card enter stagecard" aria-label="Stage {focus.name}">
            <header><h3>{focus.name}</h3><span class="chip" style="color:var(--c-{focus.layer})">{focus.layer}</span><div class="sp"></div><Button variant="ghost" size="icon-sm" aria-label="Close" onclick={() => (selected = null)}><Icon name="x" /></Button></header>
            <dl>
              <dt>Status</dt><dd>{focus.status}{focus.cache ? ` (${focus.cache === 'hit' ? 'cached' : focus.cache === 'skip' ? 'skipped' : 'ran'})` : ''}</dd>
              {#if focus.secs != null}<dt>Took</dt><dd class="num">{fmtSecs(focus.secs)}</dd>{/if}
              {#if focus.backend}<dt>Device</dt><dd>{deviceLabel(focus.backend).name}{focus.engine ? ` · ${focus.engine}` : ''}</dd>{/if}
              {#if focus.message}<dt>Note</dt><dd>{focus.message}</dd>{/if}
            </dl>
            {#if focus.error}<p class="err"><b>{focus.error.kind}</b>: {focus.error.message}<br /><span class="mono">{focus.error.fix}</span></p>{/if}
            {#if PICTURE.has(focus.name) && focus.status === 'done'}
              <BeforeAfter take={s.take} profile={s.profile} stage={focus.name} at={scrub} compact />
            {/if}
            <Button variant="outline" size="sm" disabled={!!s.active} onclick={rerun}><Icon name="rerun" />Re-run {focus.name} <span class="kbd">R</span></Button>
          </section>
        {/if}

        <section class="panel card now" aria-live="polite">
          <Ring value={r.ended ? (r.ok ? 1 : overall) : overall} />
          <div>
            <h2>{cur ? headline(cur.name) : r.ended ? (r.ok ? 'All done' : `Stopped at ${r.failed ?? 'a stage'}`) : s.active ? 'Starting' : 'Idle'}</h2>
            <p>
              {#if cur}{cur.pieces ? `piece ${(cur.piece ?? 0) + 1} of ${cur.pieces} · ` : ''}{cur.layer} layer · stage {cur.index + 1} of {r.order.length}
              {:else}{completion}{/if}
            </p>
            {#if cur}<p class="device"><span class="chip dev {nowDevice.kind}">{nowDevice.kind}</span>{nowDevice.name}{cur.engine ? ` · ${cur.engine}` : ''}</p>{/if}
          </div>
          <div class="kv">
            <div><small>Speed</small><b class="num" data-testid="live-speed">{speed ?? '–'}</b></div>
            <div><small>Stage left</small><b class="num" data-testid="stage-left">{stageLeft != null ? fmtSecs(stageLeft) : '–'}</b></div>
            <div><small>Run left</small><b class="num" data-testid="run-left">{eta != null ? fmtSecs(eta) : '–'}</b></div>
          </div>
        </section>

        {#if r.notices.length}
          <section class="panel card notices" aria-label="Notices">
            <header><span class="label">Going on degraded</span><div class="sp"></div><span class="num muted">{r.notices.length}</span></header>
            <ul>
              {#each r.notices.slice(-4) as n (n.stage + n.message)}
                <li class={n.kind}><i></i><div><b>{n.stage}</b> {n.message}{#if n.fix}<span class="mono">{n.fix}</span>{/if}</div></li>
              {/each}
            </ul>
          </section>
        {/if}

        {#if laneRows.length}
          <LanePanel rows={laneRows} run={r} />
        {:else}
        <section class="panel card">
          <header><span class="label">Device</span><div class="sp"></div><span class="chip dev {nowDevice.kind}">{nowDevice.kind === 'remote' ? 'remote' : nowDevice.kind === 'gpu' ? 'GPU' : 'CPU'}</span></header>
          <div class="devrow">
            <span class="devic {nowDevice.kind}"><Icon name={nowDevice.kind === 'remote' ? 'cloud' : 'chip'} size={18} /></span>
            <div><b>{nowDevice.name}</b><p>{cur?.engine ?? (cur ? `${cur.name} on this machine` : 'waiting for a stage')}</p></div>
          </div>
          {#if devices.length}
            <ul class="devs">
              {#each devices.slice(-4) as d (d.stage)}<li><span>{d.stage}</span><span class="mono">{d.name}</span></li>{/each}
            </ul>
          {/if}
        </section>
        {/if}

        {#if s.sources.length}
          <section class="panel card" aria-label="Sources">
            <header><span class="label">Sources</span><div class="sp"></div><span class="muted num">{s.sources.length} file{s.sources.length === 1 ? '' : 's'}</span></header>
            <SourceList sources={s.sources} />
          </section>
        {/if}

        <section class="panel card gates">
          <header><span class="label">Gates</span><div class="sp"></div><span class="num muted">{r.gates.length ? `${r.gates.length - gatesBad - gatesWarn} passed${gatesWarn ? ` · ${gatesWarn} warn` : ''}${gatesBad ? ` · ${gatesBad} failed` : ''}` : 'none yet'}</span></header>
          {#if r.gates.length}
            <ul>
              {#each r.gates.slice(-6) as g, i (i)}
                <li class:bad={!g.ok && !g.warn_only} class:warn={!g.ok && g.warn_only}><i></i>{g.gate.replace(/_/g, ' ')}<span>{g.ok ? 'ok' : g.warn_only ? 'warn only' : 'failed'}</span></li>
              {/each}
            </ul>
          {:else}
            <p class="muted small">Quality gates report here as the render and QA check them.</p>
          {/if}
        </section>
      </div>
    </div>

    <Timeline duration={s.duration} bind:time={scrub} peaks={s.peaks} waveState={s.peaksState} words={s.words} pieces={s.edl?.pieces ?? []} wordsLit={r.ended || r.stages.captions?.status === 'done' ? null : (lastFrameT ?? -1)}>
      {#snippet stagesLane()}
        {#each r.order as name (name)}
          {@const st = r.stages[name]}
          <i class="seg {st.status}" style="--c:var(--c-{st.layer});--f:{st.fraction ?? 0}" title="{name}: {st.status}"></i>
        {/each}
      {/snippet}
    </Timeline>
  </div>
{/if}

<style>
  .fresh { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 14px; align-items: start; }
  @media (max-width: 1100px) { .fresh { grid-template-columns: minmax(0, 1fr); } }
  .run { display: grid; grid-template-rows: auto minmax(0, 1fr) auto; gap: 14px; height: 100%; min-height: 0; }
  .grid { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 14px; min-height: 0; }
  .left { display: flex; flex-direction: column; gap: 12px; min-height: 0; min-width: 0; }

  .side { display: flex; flex-direction: column; gap: 12px; min-height: 0; overflow: auto; }
  .card { padding: 16px; }
  .card header { display: flex; align-items: center; gap: 8px; margin-bottom: 10px; }
  .sp { flex: 1; }
  .muted { color: var(--c-muted); }
  .small { font-size: var(--fs-sm); }
  .notices ul { list-style: none; display: flex; flex-direction: column; gap: 8px; margin: 0; padding: 0; }
  .notices li { display: grid; grid-template-columns: 8px minmax(0, 1fr); gap: 10px; font-size: var(--fs-sm); overflow-wrap: anywhere; }
  .notices li i { width: 8px; height: 8px; border-radius: 50%; margin-top: 6px; background: var(--c-muted); }
  .notices li.warning i { background: var(--c-warn, var(--c-safety)); }
  .notices .mono { display: block; color: var(--c-muted); margin-top: 2px; }
  .now { display: grid; grid-template-columns: auto 1fr; gap: 14px 16px; align-items: center; }
  .now h2 { font-size: var(--fs-xl); }
  .now p { color: var(--c-muted); font-size: var(--fs-sm); margin-top: 2px; }
  .now .device { display: flex; align-items: center; gap: 7px; margin-top: 7px; }
  .now .device .chip { height: 20px; padding: 0 7px; font-size: var(--fs-xs); text-transform: uppercase; }
  .kv { grid-column: 1 / -1; display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .kv div { background: var(--c-raised); border: 1px solid var(--c-line); border-radius: var(--r-md); padding: 8px 10px; }
  .kv small { display: block; color: var(--c-faint); font-size: var(--fs-xs); margin-bottom: 2px; }
  .kv b { font-size: var(--fs-lg); font-weight: 600; }
  .devrow { display: flex; gap: 12px; align-items: center; }
  .devrow p { color: var(--c-muted); font-size: var(--fs-sm); }
  .devic { width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center; background: var(--c-raised); color: var(--c-muted); }
  .devic.remote, .devic.gpu { color: var(--c-picture); background: color-mix(in srgb, var(--c-picture) 14%, transparent); }
  .chip.dev.remote, .chip.dev.gpu { color: var(--c-picture); }
  .devs { list-style: none; margin: 10px 0 0; padding: 0; font-size: var(--fs-sm); }
  .devs li { display: flex; justify-content: space-between; padding: 4px 0; color: var(--c-muted); border-top: 1px solid var(--c-line); }
  .gates ul { list-style: none; margin: 0; padding: 0; }
  .gates li { display: flex; align-items: center; gap: 10px; padding: 5px 0; text-transform: capitalize; }
  .gates li i { width: 8px; height: 8px; border-radius: 50%; background: var(--c-ok); }
  .gates li.warn i { background: var(--c-warn); }
  .gates li.bad i { background: var(--c-bad); }
  .gates li span { margin-left: auto; color: var(--c-muted); font-size: var(--fs-sm); text-transform: none; }
  .stagecard dl { display: grid; grid-template-columns: 80px 1fr; gap: 4px 10px; margin: 0 0 12px; font-size: var(--fs-sm); }
  .stagecard dt { color: var(--c-faint); }
  .stagecard dd { margin: 0; }
  .stagecard h3 { font-size: var(--fs-lg); }
  .err { color: var(--c-bad); font-size: var(--fs-sm); margin-bottom: 10px; }
  .strip { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 2px; flex: none; }
  .sc { flex: 1 1 0; min-width: 112px; max-width: 200px; border-radius: var(--r-md); background: var(--c-surface); border: 1px solid var(--c-line); padding: 0; overflow: hidden; cursor: pointer; text-align: left; transition-property: border-color, opacity; transition-duration: var(--m-fast); }
  .sc .th { display: block; height: 64px; background: linear-gradient(160deg, var(--c-raised), var(--c-surface)); }
  .sc .th img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .sc.waiting { opacity: 0.55; }
  .sc.waiting .th { background: repeating-linear-gradient(135deg, var(--c-raised) 0 8px, var(--c-surface) 8px 16px); }
  .sc.running { border-color: var(--c); }
  .sc.failed { border-color: var(--c-bad); }
  .sc.sel { box-shadow: 0 0 0 2px var(--c-accent); }
  .sc .nm { display: flex; justify-content: space-between; gap: 6px; padding: 6px 8px; font-size: var(--fs-sm); }
  .sc .nm b { font-weight: 500; overflow: hidden; text-overflow: ellipsis; }
  .sc .nm span { color: var(--c-faint); font-size: var(--fs-xs); }
  .seg { flex: 1; height: 100%; border-radius: 4px; background: var(--c-raised); position: relative; overflow: hidden; }
  .seg.done { background: color-mix(in srgb, var(--c) 80%, transparent); }
  .seg.failed { background: var(--c-bad); }
  .seg.running::after { content: ''; position: absolute; inset: 0 auto 0 0; width: calc(var(--f) * 100%); background: var(--c); transition: width var(--m-slow) var(--m-ease); }
  .seg.running { box-shadow: inset 0 0 0 1px var(--c); }
  .norun { min-height: 76px; display: flex; align-items: center; padding: 0 20px; color: var(--c-muted); font-size: var(--fs-sm); }
  .srcs { margin: 16px auto 0; width: min(440px, 100%); text-align: left; }
  @media (max-width: 1099px) {
    .run { height: auto; grid-template-rows: auto auto auto; }
    .grid { grid-template-columns: minmax(0, 1fr); min-height: auto; }
    .left, .side { min-height: auto; }
    .side { overflow: visible; }
  }
  @media (max-width: 600px) {
    .run { display: flex; flex-direction: column; height: auto; min-height: 0; }
    .grid { display: flex; flex-direction: column; min-height: auto; }
    .run, .left, .side { gap: 10px; }
    .left, .side { flex: none; width: 100%; min-height: auto; overflow: visible; }
    .card { padding: 12px; }
    .now { grid-template-columns: auto minmax(0, 1fr); gap: 10px; }
    .now h2 { font-size: var(--fs-lg); }
    .kv { gap: 5px; }
    .kv div { padding: 7px; min-width: 0; }
    .kv b { font-size: var(--fs-md); }
    .strip { max-width: 100%; display: grid; grid-auto-flow: column; grid-auto-columns: minmax(132px, 68%); overflow-x: auto; scroll-snap-type: x proximity; padding: 0 18px 6px 0; background: linear-gradient(90deg, transparent calc(100% - 18px), var(--c-bg)); }
    .sc { max-width: none; width: 100%; scroll-snap-align: start; }
    .sc .th { height: 72px; }
  }
  @media (pointer: coarse) and (min-width: 1100px) {
    .run { height: auto; min-height: 100%; grid-template-rows: auto auto auto; }
    .grid, .left, .side { min-height: auto; }
    .side { overflow: visible; }
  }
</style>
