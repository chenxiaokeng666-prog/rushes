<script lang="ts">
  import { onMount } from 'svelte';
  import { app } from '../lib/app.svelte';
  import { Session } from '../lib/session.svelte';
  import { bindKeys } from '../lib/keys';
  import { autonomy, runRequestFor } from '../lib/autonomy.svelte';
  import Icon from '../components/Icon.svelte';
  import Logo from '../components/Logo.svelte';
  import AgentPanel from '../components/AgentPanel.svelte';
  import AutonomyDial from '../components/AutonomyDial.svelte';
  import RunView from './RunView.svelte';
  import ReviewView from './ReviewView.svelte';
  import OutputsView from './OutputsView.svelte';
  import RunSwitcher from '../components/RunSwitcher.svelte';
  import RunNotice from '../components/RunNotice.svelte';
  import EmptyState from '../components/EmptyState.svelte';
  import { TakeRuns } from '../lib/takeRuns.svelte';

  let { take, profile }: { take: string; profile: string } = $props();
  // The shell is keyed on take/profile by App, so the initial values are the only ones.
  // svelte-ignore state_referenced_locally
  const s = new Session(take, profile);
  // svelte-ignore state_referenced_locally
  const runs = new TakeRuns(take);
  let busy = $state(false);

  onMount(() => {
    s.open();
    runs.open();
    const unbind = bindKeys([
      { keys: '1', what: 'Progress view', group: 'General', run: () => app.go({ view: 'run' }) },
      { keys: '2', what: 'Review view', group: 'General', run: () => app.go({ view: 'review' }) },
      { keys: '3', what: 'Outputs: everything the run made', group: 'General', run: () => app.go({ view: 'outputs' }) },
      { keys: 'I', what: 'Show or hide the agent panel', group: 'General', run: () => (app.agentOpen = !app.agentOpen) },
      { keys: 'P', what: 'Pause or resume the run (with confirmation)', group: 'Run', run: () => void confirmKeyControl() },
      { keys: 'O', what: 'Open the output folder', group: 'Run', run: () => (app.caps.open_folder ? void openOut() : undefined) },
    ]);
    return () => {
      unbind();
      s.close();
      runs.close();
    };
  });

  async function startRun() {
    busy = true;
    try {
      await app.client.run(take, runRequestFor(profile, autonomy.level, app.caps.signoff));
      await s.refreshRun();
      void runs.refresh();
      app.go({ view: 'run' });
    } catch (e) {
      app.error(e, 'Could not start the run');
    } finally {
      busy = false;
    }
  }
  async function startFromHeader() {
    if (!runs.loaded) await runs.refresh();
    const completed = runs.row(profile)?.status === 'done' || (s.run.ended && s.run.ok === true);
    if (completed && !confirm(`Run ${take} again? A new full run may replace outputs for ${profile}.`)) return;
    await startRun();
  }
  async function control(action: 'pause' | 'resume' | 'cancel') {
    if (!s.active) return;
    busy = true;
    try {
      s.active = await app.client.control(s.active.run_id, action);
      if (action === 'cancel') app.toast('info', 'Run cancelled');
    } catch (e) {
      app.error(e, `Could not ${action} the run`);
    } finally {
      busy = false;
    }
  }
  function confirmKeyControl() {
    if (!s.active) return;
    const action = s.active.state === 'paused' ? 'resume' : 'pause';
    if (confirm(`${action === 'pause' ? 'Pause' : 'Resume'} this run?`)) void control(action);
  }
  function cancelRun() {
    if (!s.active) return;
    const current = s.run.current ? s.run.stages[s.run.current] : null;
    const lost = current?.fraction != null ? ` ${Math.round(current.fraction * 100)}% of ${current.name} has run and will be lost.` : ' Work already completed in the current stage may be lost.';
    if (confirm(`Cancel the run for ${take}?${lost}`)) void control('cancel');
  }
  async function openOut() {
    try {
      const r = await app.client.openFolder(take, profile, 'out');
      app.toast('ok', `Opened ${r.path}`);
    } catch (e) {
      const path = (e as { envelope?: { error?: { file?: string } } }).envelope?.error?.file;
      if (path) {
        await navigator.clipboard?.writeText(path).catch(() => undefined);
        app.toast('info', `The output folder is on the machine running Rushes; path copied: ${path}`);
      } else app.error(e, 'Could not open the output folder');
    }
  }

  const live = $derived(!!s.active);
  const paused = $derived(s.active?.state === 'paused');
</script>

<header class="bar">
  <button class="brand" onclick={() => app.go({ view: 'takes', take: null })} aria-label="All takes"><Logo /><span>Rushes</span></button>
  <nav class="crumb" aria-label="Take">
    <span class="take" title={take}>{take}</span>
    <RunSwitcher {profile} {runs} />
  </nav>
  <div class="tabs" role="tablist">
    <button role="tab" aria-selected={app.route.view === 'run'} class:on={app.route.view === 'run'} onclick={() => app.go({ view: 'run' })}>Progress <span class="kbd">1</span></button>
    <button role="tab" aria-selected={app.route.view === 'review'} class:on={app.route.view === 'review'} onclick={() => app.go({ view: 'review' })}>Review <span class="kbd">2</span></button>
    <button role="tab" aria-selected={app.route.view === 'outputs'} class:on={app.route.view === 'outputs'} onclick={() => app.go({ view: 'outputs' })}>Outputs <span class="kbd">3</span></button>
  </div>
  <span class="conn {s.conn === 'norun' ? 'live' : s.conn}" title={s.conn === 'live' || s.conn === 'norun' ? 'Connected to Rushes' : s.conn === 'busy' ? 'Too many open windows on this take; retrying' : 'Reconnecting to Rushes'}>
    <i></i>{s.conn === 'live' ? (live ? (paused ? 'Paused' : 'Live') : 'Idle') : s.conn === 'norun' ? 'No run yet' : s.conn === 'busy' ? 'Busy' : s.conn === 'retrying' ? 'Reconnecting' : 'Connecting'}
  </span>
  <div class="sp"></div>
  <AutonomyDial />
  {#if live && !s.loadError}
    <button class="btn sm" disabled={busy} onclick={() => control(paused ? 'resume' : 'pause')}><Icon name={paused ? 'play' : 'pause'} size={14} />{paused ? 'Resume' : 'Pause'}</button>
    <button class="btn sm danger" disabled={busy} onclick={cancelRun}><Icon name="stop" size={14} />Cancel</button>
  {:else if !s.loadError}
    <button class="btn sm primary" disabled={busy} onclick={startFromHeader}><Icon name="play" size={14} />Run</button>
  {/if}
  {#if app.caps.open_folder}<button class="btn sm ghost" onclick={openOut} title="Open the output folder (O)"><Icon name="folder" />Output</button>{/if}
  <button class="btn sm ghost icon" aria-label="Keyboard shortcuts" onclick={() => (app.sheet = true)}><Icon name="keyboard" /></button>
  <button class="btn sm ghost icon" class:on={app.agentOpen} aria-label="Agent panel" aria-pressed={app.agentOpen} onclick={() => (app.agentOpen = !app.agentOpen)}><Icon name="bot" /></button>
</header>

{#if !s.loadError}<RunNotice {s} {runs} {profile} {busy} onresume={startRun} />{/if}

<div class="body" class:agent={app.agentOpen}>
  <div class="view">
    {#if s.loadError}
      <div class="panel missing">
        <EmptyState icon="warn" title={s.loadError.status === 404 ? `No take called ${take}` : `No profile called ${profile}`}>
          <p>{s.loadError.message}</p>
          {#if s.loadError.fix}<p class="fix">{s.loadError.fix}</p>{/if}
          <button class="btn" onclick={() => app.go({ view: 'takes', take: null })}>Back to all takes</button>
        </EmptyState>
      </div>
    {:else if app.route.view === 'review'}
      <ReviewView {s} />
    {:else if app.route.view === 'outputs'}
      <OutputsView {s} {runs} />
    {:else}
      <RunView {s} />
    {/if}
  </div>
  {#if app.agentOpen}
    <div class="side"><AgentPanel {s} /></div>
  {/if}
</div>

<style>
  .bar { display: flex; align-items: center; gap: 12px; padding: 14px 24px; min-height: 64px; }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 650; font-size: var(--fs-lg); background: none; border: none; cursor: pointer; padding: 4px; border-radius: var(--r-md); }
  .crumb { display: flex; align-items: center; gap: 8px; min-width: 0; color: var(--c-muted); }
  .take { color: var(--c-text); font-weight: 600; max-width: 280px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .tabs { display: flex; padding: 3px; gap: 2px; background: var(--c-surface); border: 1px solid var(--c-line); border-radius: var(--r-md); margin-left: 8px; }
  .tabs button { display: inline-flex; align-items: center; gap: 8px; border: none; background: transparent; color: var(--c-muted); padding: 6px 12px; border-radius: 7px; cursor: pointer; font-weight: 500; transition-property: background-color, color; transition-duration: var(--m-fast); }
  .tabs button.on { background: var(--c-raised); color: var(--c-text); box-shadow: var(--e-1); }
  .conn { display: inline-flex; align-items: center; gap: 7px; font-size: var(--fs-sm); color: var(--c-muted); }
  .conn i { width: 8px; height: 8px; border-radius: 50%; background: var(--c-faint); }
  .conn.live i { background: var(--c-ok); box-shadow: 0 0 0 3px color-mix(in srgb, var(--c-ok) 22%, transparent); }
  .conn.retrying i { background: var(--c-warn); animation: pulse 1.2s ease-in-out infinite; }
  .sp { flex: 1; }
  .btn.on { color: var(--c-accent); }
  .body { flex: 1; min-height: 0; display: grid; grid-template-columns: 1fr; gap: 16px; padding: 0 24px 20px; }
  .body.agent { grid-template-columns: minmax(0, 1fr) 360px; }
  .side { min-width: 0; min-height: 0; display: flex; flex-direction: column; }
  .side > :global(*) { flex: 1; min-height: 0; }
  @media (max-width: 1399px) {
    .body.agent { grid-template-columns: minmax(0, 1fr); }
    .side { position: fixed; z-index: 30; right: 16px; top: 72px; bottom: 16px; width: min(380px, calc(100vw - 32px)); border-radius: var(--r-xl); box-shadow: var(--e-3); }
  }
  .view { min-width: 0; min-height: 0; display: flex; flex-direction: column; }
  .missing { flex: 1; display: grid; place-items: center; padding: 24px; }
  .missing :global(.fix) { color: var(--c-muted); }
  @media (max-width: 1099px) {
    .bar { flex-wrap: wrap; padding: 10px 16px; gap: 8px; }
    .brand { order: 1; }
    .crumb { order: 1; flex: 1; }
    .take { max-width: 180px; flex: 1; }
    .conn { order: 1; }
    .bar > .sp { display: none; }
    .bar > :global(.dial) { order: 2; }
    .bar > :global(.btn) { order: 2; }
    .tabs { order: 3; width: 100%; margin: 0; }
    .tabs button { flex: 1; justify-content: center; }
    .body { overflow-y: auto; overflow-x: hidden; padding: 0 16px 16px; }
    .view { flex: none; min-height: 100%; }
  }
  @media (max-width: 600px) {
    .bar { padding: 8px 10px; }
    .brand span { display: none; }
    .take { max-width: 76px; }
    .crumb :global(.cur .n) { display: none; }
    .conn { font-size: var(--fs-xs); }
    .bar > :global(.dial) { width: 100%; }
    .body { padding: 0 10px 10px; }
    .side { top: 8px; right: 8px; bottom: 8px; width: calc(100vw - 16px); }
    .missing { min-height: 360px; padding: 16px; }
  }
</style>
