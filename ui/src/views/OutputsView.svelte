<script lang="ts">
  // Everything the run made, in one place (#29): the master, the draft and the Shorts in one player; every
  // thumbnail; title, description and tags; captions; the contact sheet and QA; the EDL; the rest. Each file
  // can be opened, downloaded or its link copied. A run still going shows what exists so far and keeps looking.
  import { onMount } from 'svelte';
  import { app } from '../lib/app.svelte';
  import type { Session } from '../lib/session.svelte';
  import type { TakeRuns } from '../lib/takeRuns.svelte';
  import { bytes, fileUrl, GROUP_TITLE, grouped, KNOWN_TEXT, loadOutputs, shareLink, type Loaded, type OutputFile } from '../lib/outputs';
  import EmptyState from '../components/EmptyState.svelte';
  import Icon from '../components/Icon.svelte';

  let { s, runs }: { s: Session; runs: TakeRuns } = $props();
  const take = $derived(s.take);
  const profile = $derived(s.profile);

  let out = $state<Loaded | null>(null);
  let failed = $state(false);
  let pick = $state<string | null>(null);
  let texts = $state<Record<string, string>>({});
  let qa = $state<{ passed: number; total: number; ok: boolean } | null>(null);

  async function load() {
    try {
      out = await loadOutputs(app.client, take, profile);
      failed = false;
    } catch (e) {
      failed = true;
      app.error(e, 'Could not list the outputs');
      return;
    }
    if (out.text) {
      for (const f of out.files) {
        if (f.kind === 'video' || f.kind === 'image' || f.path in texts) continue;
        if (!/(description\.txt|meta\.json|thumbnails\.json|captions\.srt)$/.test(f.path)) continue;
        try {
          const r = await fetch(fileUrl(app.client, take, profile, f.path, false));
          if (r.ok) texts[f.path] = await r.text();
        } catch {
          /* shown as a plain file row */
        }
      }
    }
    try {
      // out/qa.json (rushes.qa): gates {name: true | false}, pass, failed [names], warned [names].
      const q = (await app.client.qa(take, profile)) as { gates?: Record<string, boolean>; pass?: boolean };
      const vals = Object.values(q.gates ?? {});
      qa = { passed: vals.filter(Boolean).length, total: vals.length, ok: q.pass ?? vals.every(Boolean) };
    } catch {
      qa = null;
    }
  }
  onMount(() => {
    void load();
    // A run still going: look again every few seconds; a finished one is read once.
    const t = setInterval(() => {
      if (out?.running || s.active) void load();
    }, 4000);
    return () => clearInterval(t);
  });

  const g = $derived(grouped(out?.files ?? []));
  const draftOk = $derived(!!runs.row(profile)?.draft && app.caps.draft);
  // The player's sources: master, draft, then each Short.
  const players = $derived([
    ...(g.video ?? []).filter((f) => f.path === 'out/master.mp4').map((f) => ({ id: f.path, label: 'Master', url: app.client.media(take, profile, 'master'), file: f as OutputFile | null })),
    ...(draftOk ? [{ id: 'draft', label: 'Draft', url: app.client.media(take, profile, 'draft'), file: null as OutputFile | null }] : []),
    ...(g.shorts ?? []).map((f, i) => ({ id: f.path, label: `Short ${i + 1}`, url: fileUrl(app.client, take, profile, f.path), file: f as OutputFile | null })),
  ]);
  const playing = $derived(players.find((p) => p.id === pick) ?? players[0] ?? null);

  const meta = $derived.by(() => {
    try {
      if (!texts['out/meta.json']) return null;
      const raw = JSON.parse(texts['out/meta.json']) as { title?: string; description?: string; tags?: string[]; snippet?: { title?: string; description?: string; tags?: string[] } };
      return { title: raw.title ?? raw.snippet?.title, description: raw.description ?? raw.snippet?.description, tags: raw.tags ?? raw.snippet?.tags ?? [] };
    } catch {
      return null;
    }
  });
  const desc = $derived(texts['out/description.txt'] ?? '');
  const title = $derived(meta?.title ?? desc.split('\n')[0] ?? '');
  const body = $derived(meta?.description ?? desc.split('\n').slice(2).join('\n').trim());
  const thumbInfo = $derived.by(() => {
    try {
      const items = (JSON.parse(texts['out/thumbnails.json'] ?? '{}').items ?? []) as { file?: string; score?: number; pass?: boolean; fails?: string[] }[];
      return Object.fromEntries(items.map((x, i) => [x.file ?? `out/thumbnail_${i + 1}.jpg`, x]));
    } catch {
      return {};
    }
  });
  const cues = $derived(
    (texts['out/captions.srt'] ?? '')
      .split(/\n\s*\n/)
      .map((b) => b.split('\n').slice(2).join(' ').trim())
      .filter(Boolean)
      .slice(0, 3),
  );
  const missingText = $derived(out && !out.text ? KNOWN_TEXT : []);
  const sideGroups = ['captions', 'checks', 'edit', 'other'] as const;
  const live = $derived(!!(out?.running || s.active));

  const name = (p: string) => p.replace(/^out\//, '');
  async function copy(text: string, what: string) {
    try {
      await navigator.clipboard.writeText(text);
      app.toast('ok', `Copied ${what}`);
    } catch {
      app.toast('error', `Could not copy ${what}`);
    }
  }
  async function openFolder() {
    try {
      const r = await app.client.openFolder(take, profile, 'out');
      app.toast('ok', `Opened ${r.path}`);
    } catch (e) {
      app.error(e, 'Could not open the output folder');
    }
  }
</script>

{#snippet actions(f: OutputFile, compact = false)}
  {#if f.kind === 'video' || f.kind === 'image' || out?.text}
    <div class="acts" class:compact>
      <a class="btn" href={fileUrl(app.client, take, profile, f.path, true)} download={name(f.path)} aria-label="Download {name(f.path)}"><Icon name="down" size={14} />{compact ? '' : 'Download'}</a>
      <a class="btn ghost" href={fileUrl(app.client, take, profile, f.path)} target="_blank" rel="noopener" aria-label="Open {name(f.path)}"><Icon name="eye" size={14} />{compact ? '' : 'Open'}</a>
      <button class="btn ghost" onclick={() => copy(shareLink(fileUrl(app.client, take, profile, f.path)), `the link to ${name(f.path)}`)} aria-label="Copy the link to {name(f.path)}"><Icon name="copy" size={14} />{compact ? '' : 'Copy link'}</button>
    </div>
  {/if}
{/snippet}

{#snippet row(f: OutputFile)}
  <li class="row">
    <span class="fn"><b class="mono">{name(f.path)}</b><small>{bytes(f.size)}</small></span>
    {@render actions(f, true)}
  </li>
{/snippet}

{#if failed && !out}
  <div class="panel fill">
    <EmptyState icon="warn" title="Could not list what this run made">
      <button class="btn" onclick={load}>Try again</button>
    </EmptyState>
  </div>
{:else if out && !out.files.length && !live}
  <div class="panel fill">
    <EmptyState icon="film" title="Nothing made yet">
      <p>The master, thumbnails, Shorts, captions and the rest show here as the run writes them.</p>
    </EmptyState>
  </div>
{:else}
  <div class="outputs" aria-busy={!out}>
    <section class="panel main" aria-label="Videos">
      <header>
        <span class="label">{GROUP_TITLE.video}</span>
        {#if live}<span class="live"><i></i>Still running: showing what exists so far</span>{/if}
        <div class="sp"></div>
        {#if players.length > 1}
          <div class="seg" role="tablist" aria-label="Video">
            {#each players as p (p.id)}
              <button role="tab" aria-selected={playing?.id === p.id} class:on={playing?.id === p.id} onclick={() => (pick = p.id)}>{p.label}</button>
            {/each}
          </div>
        {/if}
      </header>
      <div class="player">
        {#if playing}
          {#key playing.url}
            <!-- svelte-ignore a11y_media_has_caption -->
            <video src={playing.url} controls playsinline preload="metadata" aria-label={playing.label}></video>
          {/key}
        {:else}
          <p class="muted">{live ? 'The master appears here when the render writes it.' : 'No video in this run yet.'}</p>
        {/if}
      </div>
      {#if playing?.file}
        <footer><span class="muted">{playing.label} · <span class="mono">{name(playing.file.path)}</span> {bytes(playing.file.size)}</span><div class="sp"></div>{@render actions(playing.file)}</footer>
      {/if}
    </section>

    <section class="panel thumbs" aria-label="Thumbnails">
      <header><span class="label">{GROUP_TITLE.thumbnails}</span><span class="muted num">{(g.thumbnails ?? []).length || ''}</span></header>
      {#if g.thumbnails?.length}
        <ol class="strip">
          {#each g.thumbnails as f, i (f.path)}
            {@const info = thumbInfo[f.path]}
            <li class="th">
              <img src={fileUrl(app.client, take, profile, f.path)} alt="Thumbnail {i + 1}" loading="lazy" />
              <div class="cap">
                <b>{i === 0 ? 'Best' : `Option ${i + 1}`}</b>
                {#if info}<small class:bad={info.pass === false}>{info.pass === false ? `fails ${(info.fails ?? []).join(', ')}` : `score ${info.score?.toFixed(1) ?? ''}`}</small>{/if}
              </div>
              {@render actions(f, true)}
            </li>
          {/each}
        </ol>
      {:else}
        <p class="muted">{live ? 'Thumbnails come after the render.' : 'No thumbnails in this run.'}</p>
      {/if}
    </section>

    <div class="side" aria-label="Other outputs">
      <section class="panel" aria-label="Title, description, tags">
        <header><span class="label">{GROUP_TITLE.words}</span></header>
        {#if title || body}
          <h3>{title}</h3>
          {#if body}<p class="desc">{body}</p>{/if}
          {#if meta?.tags?.length}<p class="tags">{#each meta.tags as t (t)}<span class="chip">{t}</span>{/each}</p>{/if}
          <div class="acts">
            <button class="btn" onclick={() => copy(title, 'the title')}><Icon name="copy" size={14} />Copy title</button>
            <button class="btn" onclick={() => copy(body, 'the description')}><Icon name="copy" size={14} />Copy description</button>
            {#if meta?.tags?.length}<button class="btn" onclick={() => copy(meta.tags.join(', '), 'the tags')}><Icon name="copy" size={14} />Copy tags</button>{/if}
          </div>
          <ul class="rows">{#each g.words ?? [] as f (f.path)}{@render row(f)}{/each}</ul>
        {:else if g.words?.length}
          <ul class="rows">{#each g.words as f (f.path)}{@render row(f)}{/each}</ul>
        {:else}
          <p class="muted">{out && !out.text ? 'This version of rushes serve cannot send text files yet.' : 'Written by the package stage.'}</p>
        {/if}
      </section>

      {#if g.shorts?.length}
        <section class="panel" aria-label="Shorts">
          <header><span class="label">{GROUP_TITLE.shorts}</span></header>
          <ul class="rows">
            {#each g.shorts as f, i (f.path)}
              <li class="row">
                <button class="btn ghost play" onclick={() => (pick = f.path)} aria-label="Play short {i + 1}"><Icon name="play" size={14} />Short {i + 1}</button>
                <small class="muted">{bytes(f.size)}</small>
                {@render actions(f, true)}
              </li>
            {/each}
          </ul>
        </section>
      {/if}

      {#each sideGroups as key (key)}
        {#if g[key]?.length}
          <section class="panel" aria-label={GROUP_TITLE[key]}>
            <header>
              <span class="label">{GROUP_TITLE[key]}</span>
              {#if key === 'checks' && qa}<span class="qa" class:bad={!qa.ok}>{qa.passed} of {qa.total} gates passed</span>{/if}
            </header>
            {#if key === 'captions' && cues.length}<p class="cues">{#each cues as c, i (i)}<span>{c}</span>{/each}</p>{/if}
            {#if key === 'checks'}
              {#each (g.checks ?? []).filter((f) => f.kind === 'image') as f (f.path)}
                <img class="contact" src={fileUrl(app.client, take, profile, f.path)} alt="Contact sheet: a frame every few seconds of the master" loading="lazy" />
              {/each}
            {/if}
            <ul class="rows">{#each g[key] ?? [] as f (f.path)}{@render row(f)}{/each}</ul>
          </section>
        {/if}
      {/each}

      {#if missingText.length}
        <section class="panel" aria-label="Files in the output folder">
          <header><span class="label">In the output folder</span></header>
          <p class="muted">This version of <span class="mono">rushes serve</span> sends images and videos only. A finished run also writes these; open the folder to get them.</p>
          <ul class="names">{#each missingText as p (p)}<li class="mono">{name(p)}</li>{/each}</ul>
          {#if qa}<p class="qa" class:bad={!qa.ok}>QA: {qa.passed} of {qa.total} gates passed</p>{/if}
          <button class="btn" onclick={openFolder}><Icon name="folder" size={14} />Open the output folder</button>
        </section>
      {/if}
    </div>
  </div>
{/if}

<style>
  .fill { flex: 1; display: grid; place-items: center; }
  .outputs { flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) 440px; grid-template-rows: minmax(0, 1fr) auto; gap: 16px; }
  .panel { padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; min-width: 0; }
  header, footer { display: flex; align-items: center; gap: 10px; min-height: 28px; }
  .sp { flex: 1; }
  .main { grid-column: 1; grid-row: 1; min-height: 0; }
  .thumbs { grid-column: 1; grid-row: 2; }
  .side { grid-column: 2; grid-row: 1 / span 2; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; padding-right: 2px; }
  .player { position: relative; flex: 1; min-height: 0; display: grid; place-items: center; background: #05060c; border-radius: var(--r-md); overflow: hidden; }
  .player video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
  .live { display: inline-flex; align-items: center; gap: 7px; font-size: var(--fs-sm); color: var(--c-muted); }
  .live i { width: 8px; height: 8px; border-radius: 50%; background: var(--c-ok); animation: pulse 1.2s ease-in-out infinite; }
  .seg { display: flex; padding: 3px; gap: 2px; background: var(--c-raised); border-radius: var(--r-md); flex-wrap: wrap; }
  .seg button { min-height: 38px; padding: 0 14px; border: none; border-radius: 7px; background: transparent; color: var(--c-muted); cursor: pointer; font-weight: 500; }
  .seg button.on { background: var(--c-surface); color: var(--c-text); box-shadow: var(--e-1); }
  .acts { display: flex; gap: 8px; flex-wrap: wrap; }
  .acts :global(.btn) { min-height: 44px; text-decoration: none; }
  .acts.compact :global(.btn) { width: 44px; padding: 0; }
  .strip { list-style: none; margin: 0; padding: 0 0 4px; display: flex; gap: 12px; overflow-x: auto; }
  .th { flex: none; width: 260px; display: grid; gap: 6px; }
  .th img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; border-radius: var(--r-md); background: #05060c; }
  .cap { display: flex; align-items: baseline; gap: 8px; font-size: var(--fs-sm); }
  .cap small { color: var(--c-muted); font-size: var(--fs-xs); }
  .cap small.bad { color: var(--c-warn); }
  h3 { margin: 0; font-size: var(--fs-lg); }
  .desc { margin: 0; color: var(--c-muted); font-size: var(--fs-sm); line-height: 1.5; white-space: pre-wrap; }
  .tags { margin: 0; display: flex; flex-wrap: wrap; gap: 6px; }
  .rows, .names { list-style: none; margin: 0; padding: 0; display: grid; gap: 4px; }
  .row { display: flex; align-items: center; gap: 10px; min-height: 48px; }
  .fn { display: grid; flex: 1; min-width: 0; }
  .fn b { font-weight: 500; font-size: var(--fs-sm); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .fn small { color: var(--c-faint); font-size: var(--fs-xs); }
  .play { min-height: 44px; flex: 1; justify-content: flex-start; }
  .names li { font-size: var(--fs-sm); color: var(--c-muted); }
  .cues { margin: 0; display: grid; gap: 4px; font-size: var(--fs-sm); }
  .cues span { padding: 6px 10px; background: var(--c-raised); border-radius: var(--r-md); }
  .contact { width: 100%; border-radius: var(--r-md); }
  .qa { font-size: var(--fs-sm); color: var(--c-ok); margin: 0; }
  .qa.bad { color: var(--c-warn); }
  .muted { color: var(--c-muted); font-size: var(--fs-sm); margin: 0; }
  @media (pointer: coarse) {
    .seg { gap: 8px; }
    .seg button { min-height: 44px; min-width: 44px; }
    .rows { gap: 8px; }
  }
  @media (max-width: 1099px) {
    .outputs { display: flex; flex-direction: column; overflow: visible; }
    .main, .thumbs, .side { min-height: auto; }
    .main .player { flex: none; aspect-ratio: 16 / 9; }
    .side { overflow: visible; padding: 0; }
  }
  @media (max-width: 600px) {
    .panel { padding: 12px; }
    header, footer { flex-wrap: wrap; }
    .th { width: min(260px, calc(100vw - 58px)); }
    .row { align-items: flex-start; flex-wrap: wrap; }
  }
</style>
