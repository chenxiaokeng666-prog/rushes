<script lang="ts">
  // Home: every project (a take folder under the serve root) with its state and its next action, and a clear way to
  // start a new one. First run (no projects): how it works in three steps, New project, and the bundled example.
  import { onMount } from 'svelte';
  import { app } from '../lib/app.svelte';
  import type { Status, Take } from '../lib/types';
  import { leadRun, runTime, ago, type RunRow } from '../lib/runs';
  import { projectState, DOCS_URL, FIRST_VIDEO_URL, type ProjectState } from '../lib/home';
  import { takeSources } from '../lib/sources';
  import { Button } from '$lib/components/ui/button';
  import { Badge } from '$lib/components/ui/badge';
  import { Progress } from '$lib/components/ui/progress';
  import * as DropdownMenu from '$lib/components/ui/dropdown-menu';
  import Icon from '../components/Icon.svelte';
  import AppHeader from '../components/AppHeader.svelte';
  import EmptyState from '../components/EmptyState.svelte';
  import SourceList from '../components/SourceList.svelte';

  let takes = $state<Take[] | null>(null);
  let failed = $state(false);
  let starting = $state<string | null>(null);
  let trying = $state(false);
  // Live status of running runs (for "Running 42%"), and stage times of takes with several run folders (#16).
  let live = $state<Record<string, Status>>({});
  let times = $state<Record<string, Record<string, number | null>>>({});

  async function load() {
    try {
      takes = await app.client.takes();
      failed = false;
      for (const t of takes) {
        const r = leadRun(t.runs, times[t.take]);
        if (r?.running)
          app.client
            .status(t.take, r.profile)
            .then((st) => (live[t.take] = st))
            .catch(() => undefined);
      }
    } catch (e) {
      failed = true;
      app.error(e, 'Could not list the projects');
    }
  }
  onMount(() => {
    void load();
    const t = setInterval(load, 4000);
    return () => clearInterval(t);
  });

  // #16: a card leads with the running run, else the newest. An older serve does not send `updated`, so a
  // take with several run folders reads each one's stage times once (status, always for a named profile: #17).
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

  const sorted = $derived(
    [...(takes ?? [])].sort((a, b) => {
      const ra = leadRun(a.runs, times[a.take]);
      const rb = leadRun(b.runs, times[b.take]);
      return Number(!!rb?.running) - Number(!!ra?.running) || (runTime(rb ?? ({} as RunRow)) ?? 0) - (runTime(ra ?? ({} as RunRow)) ?? 0) || a.take.localeCompare(b.take);
    }),
  );
  const hasSample = $derived(!!takes?.some((t) => t.take === 'sample-take'));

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
  function runAgain(take: string, profile: string) {
    if (!confirm(`Run ${take} again? A new full run may replace outputs for ${profile}.`)) return;
    void start(take, profile);
  }
  function act(t: Take, run: RunRow | undefined, st: ProjectState) {
    const profile = run?.profile ?? 'talking-head';
    switch (st.action.id) {
      case 'add':
      case 'start':
        return app.go({ view: 'new', take: t.take });
      case 'watch':
        return app.go({ view: 'run', take: t.take, profile });
      case 'review':
        return app.go({ view: 'review', take: t.take, profile });
      case 'open':
        return app.go({ view: app.caps.outputs ? 'outputs' : 'review', take: t.take, profile });
      case 'resume':
        return void start(t.take, profile); // no --force: finished stages come from the cache
    }
  }
  async function tryExample() {
    trying = true;
    try {
      const ex = await app.client.example();
      app.go({ view: 'new', take: ex.take });
    } catch (e) {
      app.error(e, 'Could not add the example');
    } finally {
      trying = false;
    }
  }

  const thumb = (t: Take, p: string) => app.client.preview(t.take, p, 'out/thumbnail_1.jpg');
  // No thumbnail yet: try the last rendered live frame, then a still of the footage, then the plain card.
  function fallback(e: Event, t: Take, p: string) {
    const img = e.currentTarget as HTMLImageElement;
    const step = Number(img.dataset.fallback ?? 0);
    img.dataset.fallback = String(step + 1);
    if (step === 0) img.src = app.client.live(t.take, p, 'render', 0);
    else if (step === 1 && app.caps.source_media && t.videos[0]) img.src = app.client.poster(t.take, t.videos[0]);
    else img.style.visibility = 'hidden';
  }
  const ICON: Record<string, string> = { empty: 'circle-dashed', new: 'circle', running: 'loader', review: 'eye', done: 'circle-check', stopped: 'alert' };
  const STEPS = [
    { n: 1, title: 'Add footage', text: 'Upload a recording, or copy it into the project folder. One take can be several files: camera, screen, audio.' },
    { n: 2, title: 'Pick a profile', text: 'The format and the look: talking head, screen tutorial, podcast and more. Make your own in a minute.' },
    { n: 3, title: 'Review and export', text: 'Rushes cuts, mixes and captions it. You approve or change each decision, then export the master.' },
  ];
</script>

<AppHeader current="projects" />

<main class="home">
  {#if takes === null && !failed}
    <div class="intro"><div class="skeleton h-8 w-48"></div></div>
    <div class="grid" aria-busy="true">
      {#each [0, 1, 2] as i (i)}<div class="card"><div class="th skeleton"></div><div class="skeleton line"></div><div class="skeleton line short"></div></div>{/each}
    </div>
  {:else if failed && takes === null}
    <EmptyState icon="warn" title="Rushes is not reachable">
      <p>Start it with <span class="mono">rushes serve --open</span>, or check that this page's address is the one it printed.</p>
      <Button variant="outline" class="mt-3" onclick={load}>Try again</Button>
    </EmptyState>
  {:else if takes && takes.length === 0}
    <section class="first enter" aria-labelledby="first-title">
      <h1 id="first-title">Turn raw footage into a finished video</h1>
      <p class="lede">Rushes edits a recording for you, and shows every decision so you can change it.</p>
      <div class="ctas">
        <Button size="lg" onclick={() => app.go({ view: 'new', take: null })}><Icon name="plus" size={16} />New project</Button>
        {#if app.caps.example}
          <Button size="lg" variant="outline" disabled={trying} onclick={tryExample}><Icon name="sample" size={16} />Try the example</Button>
        {/if}
      </div>
      <ol class="steps" aria-label="How it works">
        {#each STEPS as s (s.n)}
          <li>
            <span class="n num" aria-hidden="true">{s.n}</span>
            <h2>{s.title}</h2>
            <p>{s.text}</p>
          </li>
        {/each}
      </ol>
      <p class="docs">New to Rushes? <a href={FIRST_VIDEO_URL} target="_blank" rel="noopener noreferrer">Your first video, step by step</a> · <a href={DOCS_URL} target="_blank" rel="noopener noreferrer">Documentation</a></p>
    </section>
  {:else if takes}
    <div class="intro">
      <div>
        <h1>Projects <span class="count num">{takes.length}</span></h1>
        <p class="sub">Each project is a folder of footage under the folder <span class="mono">rushes serve</span> was started in.</p>
      </div>
      <div class="flex flex-wrap items-center gap-2">
        {#if app.caps.example && !hasSample}
          <Button variant="outline" disabled={trying} onclick={tryExample}><Icon name="sample" size={15} />Try the example</Button>
        {/if}
        <Button onclick={() => app.go({ view: 'new', take: null })}><Icon name="plus" size={16} />New project</Button>
      </div>
    </div>
    <div class="grid">
      {#each sorted as t, i (t.take)}
        {@const run = leadRun(t.runs, times[t.take])}
        {@const st = projectState(t.videos.length, run, live[t.take])}
        {@const profile = run?.profile ?? 'talking-head'}
        <article class="card enter" style="animation-delay:{Math.min(i, 8) * 30}ms" data-take={t.take} data-state={st.kind} aria-labelledby="take-{i}">
          <button class="th" aria-label="{st.action.label}: {t.take}" onclick={() => act(t, run, st)}>
            <!-- Under any picture: shows when there is none or it fails to load. -->
            <span class="ph" aria-hidden="true"><Icon name={t.videos.length ? 'film' : 'folder-plus'} size={22} /></span>
            {#if run && run.status !== 'none'}
              <img src={thumb(t, run.profile)} alt="" loading="lazy" onerror={(e) => fallback(e, t, run.profile)} />
            {:else if app.caps.source_media && t.videos[0]}
              <img src={app.client.poster(t.take, t.videos[0])} alt="" loading="lazy" onerror={(e) => ((e.currentTarget as HTMLImageElement).style.visibility = 'hidden')} />
            {/if}
          </button>
          <div class="meta">
            <!-- The status sits beside the name, never over the thumbnail (it would hide a burned-in title). -->
            <div class="head">
              <h2 id="take-{i}" title={t.take}>{t.take}</h2>
              <Badge variant="outline" class="badge {st.kind}" data-testid="project-status">
                <span class={st.kind === 'running' ? 'spin' : ''}><Icon name={ICON[st.kind]} size={12} /></span>{st.label}
              </Badge>
            </div>
            <p>
              {t.videos.length} file{t.videos.length === 1 ? '' : 's'}{#if t.profiles.length}{` · ${t.profiles.join(', ')}`}{/if}{#if run && runTime(run)}{` · ${ago(runTime(run))}`}{/if}
            </p>
            {#if st.kind === 'running'}
              <Progress value={st.progress === null ? null : st.progress * 100} max={100} class="mt-2 h-1" aria-label="Progress of {t.take}" />
            {/if}
            {#if t.videos.length > 1 || t.sources?.length}<div class="srcs"><SourceList sources={takeSources(t)} compact /></div>{/if}
          </div>
          <div class="acts">
            <Button size="sm" variant={st.kind === 'running' ? 'outline' : 'default'} disabled={starting === t.take} onclick={() => act(t, run, st)}>
              {st.action.label}<Icon name="arrow-right" size={14} />
            </Button>
            {#if st.kind === 'done'}
              <Button size="sm" variant="ghost" onclick={() => app.go({ view: 'review', take: t.take, profile })}>Review</Button>
            {/if}
            <div class="flex-1"></div>
            {#if run}
              <DropdownMenu.Root>
                <DropdownMenu.Trigger>
                  {#snippet child({ props })}
                    <Button {...props} size="icon-sm" variant="ghost" aria-label="More for {t.take}"><Icon name="dots" size={16} /></Button>
                  {/snippet}
                </DropdownMenu.Trigger>
                <DropdownMenu.Content align="end" class="w-44">
                  <DropdownMenu.Item onSelect={() => app.go({ view: 'run', take: t.take, profile })}>Progress</DropdownMenu.Item>
                  <DropdownMenu.Item disabled={!run.master && !run.draft} onSelect={() => app.go({ view: 'review', take: t.take, profile })}>Review</DropdownMenu.Item>
                  <DropdownMenu.Separator />
                  <DropdownMenu.Item disabled={!!run.running || starting === t.take} onSelect={() => (run.status !== 'none' ? runAgain(t.take, profile) : start(t.take, profile))}>
                    {run.status !== 'none' ? 'Run again' : 'Run'}
                  </DropdownMenu.Item>
                </DropdownMenu.Content>
              </DropdownMenu.Root>
            {/if}
          </div>
        </article>
      {/each}
      <button class="card add" onclick={() => app.go({ view: 'new', take: null })}>
        <span class="plus" aria-hidden="true"><Icon name="plus" size={20} /></span>
        <span class="t">New project</span>
        <span class="s">Add footage, pick a profile, start</span>
      </button>
    </div>
  {/if}
</main>

<style>
  .home { padding: 8px 28px 40px; overflow: auto; flex: 1; }
  .intro { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin: 12px 0 24px; }
  h1 { font-size: var(--fs-2xl); display: flex; align-items: center; gap: 10px; letter-spacing: -0.02em; }
  .sub { color: var(--c-muted); margin-top: 6px; max-width: 60ch; }
  .count { font-size: var(--fs-sm); color: var(--c-muted); background: var(--c-raised); border: 1px solid var(--c-line); border-radius: var(--r-pill); padding: 2px 9px; font-weight: 500; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }
  .card { background: var(--c-surface); border: 1px solid var(--c-line); border-radius: var(--r-xl); padding: 10px; display: flex; flex-direction: column; gap: 12px; box-shadow: var(--e-1); transition: border-color var(--m-fast) var(--m-ease); }
  .card:hover { border-color: color-mix(in srgb, var(--c-text) 22%, var(--c-line)); }
  .th { position: relative; aspect-ratio: 16 / 9; border-radius: 10px; overflow: hidden; border: none; padding: 0; background: var(--c-raised); display: grid; place-items: center; }
  .th img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block; }
  .th.skeleton { cursor: default; }
  .ph { color: var(--c-faint); }
  .head { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .head h2 { flex: 1; min-width: 0; font-size: var(--fs-lg); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .head :global(.badge) { flex: none; gap: 6px; height: 24px; padding: 0 9px; font-size: var(--fs-sm); color: var(--c-muted); }
  .head :global(.badge.done), .head :global(.badge.running) { color: var(--c-text); }
  .head :global(.badge.review) { color: var(--c-text); border-color: var(--c-text); }
  .head :global(.badge.stopped) { color: var(--c-warn); }
  .spin { display: inline-flex; animation: spin 1.2s linear infinite; }
  .meta { padding: 0 6px; display: flex; flex-direction: column; gap: 4px; }
  .meta p { color: var(--c-muted); font-size: var(--fs-sm); }
  .srcs { margin-top: 6px; }
  .acts { display: flex; gap: 8px; align-items: center; padding: 0 4px 4px; margin-top: auto; }
  .line { height: 14px; margin: 0 6px; }
  .line.short { width: 50%; }
  .add { align-items: center; justify-content: center; min-height: 220px; border-style: dashed; background: transparent; box-shadow: none; color: var(--c-muted); gap: 6px; font: inherit; }
  .add:hover { color: var(--c-text); background: var(--c-surface); }
  .add .plus { width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center; border: 1px solid var(--c-line); background: var(--c-raised); color: var(--c-text); margin-bottom: 6px; }
  .add .t { font-weight: 600; color: var(--c-text); font-size: var(--fs-lg); }
  .add .s { font-size: var(--fs-sm); }

  .first { max-width: 880px; margin: 7vh auto 0; text-align: center; display: flex; flex-direction: column; align-items: center; }
  .first h1 { font-size: clamp(26px, 3.2vw, 36px); line-height: 1.15; justify-content: center; max-width: 22ch; }
  .lede { color: var(--c-muted); font-size: var(--fs-lg); margin-top: 12px; max-width: 52ch; }
  .ctas { display: flex; gap: 10px; margin-top: 28px; flex-wrap: wrap; justify-content: center; }
  .steps { list-style: none; padding: 0; margin: 56px 0 0; display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; text-align: left; width: 100%; }
  .steps li { border: 1px solid var(--c-line); background: var(--c-surface); border-radius: var(--r-xl); padding: 20px; display: flex; flex-direction: column; gap: 8px; }
  .steps .n { width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center; border: 1px solid var(--c-line); font-weight: 600; font-size: var(--fs-sm); color: var(--c-text); margin-bottom: 4px; }
  .steps h2 { font-size: var(--fs-lg); }
  .steps p { color: var(--c-muted); }
  .docs { margin-top: 32px; color: var(--c-muted); }
  .docs a { color: var(--c-text); text-underline-offset: 3px; }
  @media (max-width: 760px) {
    .home { padding: 4px max(12px, env(safe-area-inset-right)) max(28px, env(safe-area-inset-bottom)) max(12px, env(safe-area-inset-left)); }
    .intro { align-items: flex-start; margin: 8px 0 16px; }
    .steps { grid-template-columns: 1fr; margin-top: 28px; gap: 10px; }
    .steps li { padding: 14px; display: grid; grid-template-columns: 28px 1fr; gap: 4px 10px; }
    .steps .n { grid-row: 1 / 3; margin: 0; }
    .steps p { font-size: var(--fs-sm); }
    .grid { grid-template-columns: 1fr; }
    .first { margin-top: 3vh; }
    .grid[aria-busy='true'] .card:nth-child(n + 2) { display: none; }
    article.card { display: grid; grid-template-columns: 112px minmax(0, 1fr); grid-template-rows: auto auto; gap: 8px 10px; }
    article.card .th { grid-row: 1 / 3; aspect-ratio: 16 / 9; align-self: start; }
    article.card .meta { padding: 2px 0 0; }
    article.card .acts { padding: 0; }
    article.card[data-state='empty'] { grid-template-columns: 1fr; }
    article.card[data-state='empty'] .th { display: none; }
    .head { align-items: flex-start; flex-wrap: wrap; gap: 5px; }
    .head h2 { flex-basis: 100%; }
    .acts { flex-wrap: wrap; }
    .add { min-height: 108px; display: grid; grid-template-columns: 44px 1fr; grid-template-rows: auto auto; text-align: left; padding: 14px; }
    .add .plus { grid-row: 1 / 3; margin: 0; }
    .ctas { width: 100%; }
    .ctas :global([data-slot='button']) { flex: 1 1 150px; }
  }
  @media (prefers-reduced-motion: reduce) { .spin { animation: none; } }
</style>
