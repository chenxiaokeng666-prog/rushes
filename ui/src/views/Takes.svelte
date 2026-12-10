<script lang="ts">
  import { onMount } from 'svelte';
  import { app } from '../lib/app.svelte';
  import type { Take } from '../lib/types';
  import Icon from '../components/Icon.svelte';
  import Logo from '../components/Logo.svelte';
  import EmptyState from '../components/EmptyState.svelte';

  let takes = $state<Take[] | null>(null);
  let failed = $state(false);
  let starting = $state<string | null>(null);

  async function load() {
    try {
      takes = await app.client.takes();
      failed = false;
    } catch (e) {
      failed = true;
      app.error(e, 'Could not list the takes');
    }
  }
  onMount(() => {
    void load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  });

  async function start(take: string, profile: string) {
    starting = take;
    try {
      await app.client.run(take, { profile });
      app.go({ view: 'run', take, profile });
    } catch (e) {
      app.error(e, `Could not start ${take}`);
    } finally {
      starting = null;
    }
  }
  function startFromCard(take: string, profile: string, again: boolean) {
    if (again && !confirm(`Run ${take} again? A new full run may replace outputs for ${profile}.`)) return;
    void start(take, profile);
  }

  const statusText: Record<string, string> = { done: 'Finished', failed: 'Failed', partial: 'Part done', none: 'Not run' };
  const thumb = (t: Take, p: string) => app.client.preview(t.take, p, 'out/thumbnail_1.jpg');
  // No thumbnail yet: try the last rendered live frame, then show the plain card.
  function fallback(e: Event, t: Take, p: string) {
    const img = e.currentTarget as HTMLImageElement;
    if (img.dataset.fallback) return void (img.style.visibility = 'hidden');
    img.dataset.fallback = '1';
    img.src = app.client.live(t.take, p, 'render', 0);
  }
  import SourceList from '../components/SourceList.svelte';
  import { leadRun, runTime, type RunRow } from '../lib/runs';

  // #16: a card leads with the running run, else the newest. An older serve does not send `updated`, so a
  // take with several run folders reads each one's stage times once (status, always for a named profile: #17).
  let times = $state<Record<string, Record<string, number | null>>>({});
  const asked = new Set<string>();
  $effect(() => {
    for (const t of takes ?? []) {
      if (t.runs.length < 2) continue;
      for (const r of t.runs as RunRow[]) {
        const k = `${t.take}/${r.profile}`;
        if (typeof r.updated === 'number' || asked.has(k)) continue;
        asked.add(k);
        app.client
          .status(t.take, r.profile)
          .then((st) => (times[t.take] = { ...times[t.take], [r.profile]: runTime(r, st) }))
          .catch(() => undefined);
      }
    }
  });
  import { takeSources } from '../lib/sources';
</script>

<header class="bar">
  <div class="brand"><Logo /><span>Rushes</span></div>
  <span class="sub">Takes</span>
  <div class="sp"></div>
  <button class="btn ghost sm" onclick={() => (app.sheet = true)} aria-label="Keyboard shortcuts"><Icon name="keyboard" /> <span class="kbd">?</span></button>
</header>

<main class="takes">
  {#if takes === null && !failed}
    <div class="grid" aria-busy="true">
      {#each [0, 1, 2] as i (i)}<div class="card"><div class="th skeleton"></div><div class="skeleton line"></div><div class="skeleton line short"></div></div>{/each}
    </div>
  {:else if failed && takes === null}
    <EmptyState icon="warn" title="Rushes is not reachable">
      <p>Start it with <span class="mono">rushes serve --open</span>, or check that this page's address is the one it printed.</p>
      <button class="btn" style="margin-top:12px" onclick={load}>Try again</button>
    </EmptyState>
  {:else if takes && takes.length === 0}
    <EmptyState icon="folder" title="No takes in this folder yet">
      <p>Put each recording in its own folder under the root that <span class="mono">rushes serve</span> was started in, then it shows up here.</p>
    </EmptyState>
  {:else if takes}
    <h1>Takes <span class="count num">{takes.length}</span></h1>
    <div class="grid">
      {#each takes as t, i (t.take)}
        {@const run = leadRun(t.runs, times[t.take])}
        <article class="card enter" style="animation-delay:{Math.min(i, 8) * 30}ms" data-take={t.take}>
          <button class="th" aria-label="Open {t.take}" onclick={() => app.go({ view: run?.status === 'done' ? 'review' : 'run', take: t.take, profile: run?.profile ?? 'talking-head' })}>
            {#if run && run.status !== 'none'}
              <img src={thumb(t, run.profile)} alt="" loading="lazy" onerror={(e) => fallback(e, t, run.profile)} />
            {/if}
          </button>
          <div class="meta">
            <!-- The status sits beside the name, never over the thumbnail (it would hide a burned-in title). -->
            <div class="head">
              <h2 title={t.take}>{t.take}</h2>
              <span class="badge {run?.running ? 'live' : run?.status ?? 'none'}">
                {#if run?.running}<i></i>Running{:else}{statusText[run?.status ?? 'none'] ?? run?.status}{/if}
              </span>
            </div>
            <p>{t.videos.length} file{t.videos.length === 1 ? '' : 's'}{#if t.profiles.length}{` · ${t.profiles.join(', ')}`}{/if}</p>
            {#if t.videos.length > 1 || t.sources?.length}<div class="srcs"><SourceList sources={takeSources(t)} compact /></div>{/if}
          </div>
          <div class="acts">
            {#if run}
              <button class="btn sm" onclick={() => app.go({ view: 'run', take: t.take, profile: run.profile })}>Progress</button>
              <button class="btn sm" disabled={!run.master && !run.draft} onclick={() => app.go({ view: 'review', take: t.take, profile: run.profile })}>Review</button>
            {/if}
            <div class="sp"></div>
            <button class="btn sm primary" disabled={!!run?.running || starting === t.take} onclick={() => startFromCard(t.take, run?.profile ?? 'talking-head', !!run && run.status !== 'none')}>
              <Icon name="play" size={14} />{run && run.status !== 'none' ? 'Run again' : 'Run'}
            </button>
          </div>
        </article>
      {/each}
    </div>
  {/if}
</main>

<style>
  .bar { display: flex; align-items: center; gap: 14px; padding: 18px 28px; }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 650; font-size: var(--fs-lg); }
  .sub { color: var(--c-muted); }
  .sp { flex: 1; }
  .takes { padding: 8px 28px 28px; overflow: auto; flex: 1; }
  h1 { font-size: var(--fs-2xl); margin: 6px 0 18px; display: flex; align-items: center; gap: 10px; }
  .count { font-size: var(--fs-sm); color: var(--c-muted); background: var(--c-raised); border: 1px solid var(--c-line); border-radius: var(--r-pill); padding: 2px 9px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 18px; }
  .card { background: var(--c-surface); border: 1px solid var(--c-line); border-radius: var(--r-xl); padding: 10px; display: flex; flex-direction: column; gap: 10px; box-shadow: var(--e-1); transition-property: border-color, transform; transition-duration: var(--m-base); transition-timing-function: var(--m-ease); }
  .card:hover { border-color: color-mix(in srgb, var(--c-accent) 45%, var(--c-line)); }
  .th { position: relative; aspect-ratio: 16 / 9; border-radius: 10px; overflow: hidden; border: none; padding: 0; cursor: pointer; background: linear-gradient(135deg, var(--c-raised), var(--c-hover)); }
  .th img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .th.skeleton { cursor: default; }
  .head { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .head h2 { flex: 1; min-width: 0; }
  .badge { flex: none; display: inline-flex; align-items: center; gap: 6px; height: 24px; padding: 0 10px; border-radius: var(--r-pill); font-size: var(--fs-sm); font-weight: 600; background: var(--c-raised); border: 1px solid var(--c-line); color: var(--c-muted); }
  .badge.done { color: var(--c-ok); }
  .badge.failed { color: var(--c-bad); }
  .badge.partial { color: var(--c-warn); }
  .badge.live { color: var(--c-picture); }
  .badge.live i { width: 7px; height: 7px; border-radius: 50%; background: currentColor; animation: pulse 1.6s ease-in-out infinite; }
  .meta { padding: 0 6px; }
  .meta h2 { font-size: var(--fs-lg); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .meta p { color: var(--c-muted); font-size: var(--fs-sm); }
  .srcs { margin-top: 8px; }
  .acts { display: flex; gap: 8px; align-items: center; padding: 0 4px 4px; }
  .line { height: 14px; margin: 0 6px; }
  .line.short { width: 50%; }
</style>
