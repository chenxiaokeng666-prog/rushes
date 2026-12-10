<script lang="ts">
  import * as Tabs from '$lib/components/ui/tabs';
  import { Button } from '$lib/components/ui/button';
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
    <h1 class="take" title={take}>{take}</h1>
    <RunSwitcher {profile} {runs} />
  </nav>
  <Tabs.Root value={app.route.view} onValueChange={(v) => app.go({ view: v as 'run' | 'review' | 'outputs' })} class="tabs">
    <Tabs.List aria-label="View" class="h-9">
      <Tabs.Trigger value="run" class="px-3">Progress <span class="kbd">1</span></Tabs.Trigger>
      <Tabs.Trigger value="review" class="px-3">Review <span class="kbd">2</span></Tabs.Trigger>
      <Tabs.Trigger value="outputs" class="px-3">Outputs <span class="kbd">3</span></Tabs.Trigger>
    </Tabs.List>
  </Tabs.Root>
  <span class="conn {s.conn === 'norun' ? 'live' : s.conn}" title={s.conn === 'live' || s.conn === 'norun' ? 'Connected to Rushes' : s.conn === 'busy' ? 'Too many open windows on this take; retrying' : 'Reconnecting to Rushes'}>
    <i></i><span class="word">{s.conn === 'live' ? (live ? (paused ? 'Paused' : 'Live') : 'Idle') : s.conn === 'norun' ? 'No run yet' : s.conn === 'busy' ? 'Busy' : s.conn === 'retrying' ? 'Reconnecting' : 'Connecting'}</span>
  </span>
  <div class="sp"></div>
  <AutonomyDial {take} {profile} />
  {#if live && !s.loadError}
    <Button variant="outline" size="sm" disabled={busy} onclick={() => control(paused ? 'resume' : 'pause')}><Icon name={paused ? 'play' : 'pause'} size={14} />{paused ? 'Resume' : 'Pause'}</Button>
    <Button variant="destructive" size="sm" disabled={busy} onclick={cancelRun}><Icon name="stop" size={14} />Cancel</Button>
  {:else if !s.loadError}
    <Button variant="default" size="sm" disabled={busy} onclick={startFromHeader}><Icon name="play" size={14} />Run</Button>
  {/if}
  {#if app.caps.open_folder}<Button variant="ghost" size="sm" onclick={openOut} title="Open the output folder (O)"><Icon name="folder" /><span class="outlabel">Output</span></Button>{/if}
  <Button variant="ghost" size="icon-sm" aria-label="Keyboard shortcuts" onclick={() => (app.sheet = true)}><Icon name="keyboard" /></Button>
  <Button variant={app.agentOpen ? 'secondary' : 'ghost'} size="icon-sm" aria-label="Agent panel" aria-pressed={app.agentOpen} onclick={() => (app.agentOpen = !app.agentOpen)}><Icon name="bot" /></Button>
</header>

{#if !s.loadError}<RunNotice {s} {runs} {profile} {busy} onresume={startRun} />{/if}

<div class="body" class:agent={app.agentOpen}>
  <div class="view">
    {#if s.loadError}
      <div class="panel missing">
        <EmptyState icon="warn" title={s.loadError.status === 404 ? `No take called ${take}` : `No profile called ${profile}`}>
          <p>{s.loadError.message}</p>
          {#if s.loadError.fix}<p class="fix">{s.loadError.fix}</p>{/if}
          <Button variant="outline" onclick={() => app.go({ view: 'takes', take: null })}>Back to all takes</Button>
        </EmptyState>
      </div>
    {:else if app.route.view === 'review'}
      <ReviewView {s} />
    {:else if app.route.view === 'outputs'}
      <OutputsView {s} {runs} />
    {:else}
      <RunView {s} onstart={startRun} />
    {/if}
  </div>
  {#if app.agentOpen}
    <div class="side"><AgentPanel {s} /></div>
  {/if}
</div>

<style>
  .bar { display: flex; align-items: center; gap: 12px; padding: 12px 24px 30px; min-height: 64px; }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 650; font-size: var(--fs-lg); background: none; border: none; cursor: pointer; padding: 4px; border-radius: var(--r-md); }
  .crumb { display: flex; align-items: center; gap: 8px; color: var(--c-muted); }
  .crumb > :global(*:not(.take)) { flex-shrink: 0; }
  .brand { flex-shrink: 0; }
  .conn { white-space: nowrap; flex-shrink: 0; }
  .bar { position: relative; }
  @media (max-width: 1249px) { .take { max-width: 96px !important; } }
  @media (max-width: 1399px) {
    .take { max-width: 160px; min-width: 48px; }
    .crumb { gap: 6px; }
    .brand span { display: none; }
    .bar { flex-wrap: wrap; gap: 8px; }
    .bar :global(.dial button) { padding-inline: 10px; }
    /* Room for everything on one row down to tablet width: the connection word and the Output label become hints. */
    .conn .word, .bar :global(.outlabel) { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
  }
  .take { margin: 0; font-size: inherit; line-height: inherit; color: var(--c-text); font-weight: 600; max-width: 280px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bar :global(.tabs) { margin-left: 8px; }
  .conn { display: inline-flex; align-items: center; gap: 7px; font-size: var(--fs-sm); color: var(--c-muted); }
  .conn i { width: 8px; height: 8px; border-radius: 50%; background: var(--c-faint); }
  .conn.live i { background: var(--c-ok); box-shadow: 0 0 0 3px color-mix(in srgb, var(--c-ok) 22%, transparent); }
  .conn.retrying i { background: var(--c-warn); animation: pulse 1.2s ease-in-out infinite; }
  .sp { flex: 1; }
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
    .bar { flex-wrap: wrap; padding: 10px 16px 30px; gap: 12px 8px; --says-x: 16px; }
    .bar :global(.tabs) { margin-top: 4px !important; }
    .brand { order: 1; }
    .crumb { order: 1; flex: 1; }
    .take { max-width: 180px; flex: 1; }
    .conn { order: 1; }
    .bar > .sp { display: none; }
    .bar :global(.dial) { order: 2; }
    .bar > :global([data-slot='button']) { order: 2; }
    .bar :global(.tabs) { order: 3; width: 100%; margin: 0; }
    .bar :global(.tabs [role='tablist']) { width: 100%; }
    .body { overflow-y: auto; overflow-x: hidden; padding: 0 16px 16px; }
    .view { flex: none; min-height: 100%; }
  }
  @media (max-width: 600px) {
    .bar { padding: 8px 10px 30px; --says-x: 10px; }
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
