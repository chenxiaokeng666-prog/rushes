<script lang="ts">
  import { app } from '../lib/app.svelte';
  import type { Session } from '../lib/session.svelte';
  import { fmtTime, headline } from '../lib/runModel';
  import type { KeptFrame } from '../lib/frameStrip';
  import { fmtSecs, runEta } from '../lib/runModel';
  import { ROLE_LABEL, resolution } from '../lib/sources';
  import type { Source } from '../lib/types';
  import { Button } from '$lib/components/ui/button';
  import Icon from './Icon.svelte';

  // The preview is a state machine, and every state shows something useful in the same 16:9 box:
  //   nofootage  no file in the take yet: where to put them
  //   source     footage, no run yet: the footage itself (or a still and its facts) and Start run
  //   running    a run going, no frame yet: the stage checklist, the headline and the time left, on a still
  //   frame      the newest live frame (or the one the user scrubbed to), with its stage
  //   failed     the run stopped: the cause and the fix in plain words, and Retry
  //   done       the run finished: the master (else the draft) plays here
  // `pinned`: a rendered frame the user scrubbed to (#22); null follows the live frame.
  let {
    s,
    pinned = null,
    pinnedStage = null,
    onstart,
    fit = false,
  }: { s: Session; pinned?: KeptFrame | null; pinnedStage?: string | null; onstart?: () => void | Promise<void>; fit?: boolean } = $props();

  // The stage whose frame to show: the running one if it has a frame, else the latest that had one.
  const latest = $derived.by(() => {
    const r = s.run;
    const cur = r.current ? r.stages[r.current] : null;
    if (cur?.frame) return cur;
    let best = null;
    for (const n of r.order) {
      const st = r.stages[n];
      if (st.frame && (!best || st.frame.seq > best.frame!.seq)) best = st;
    }
    return best;
  });
  const lastImage = $derived([...s.run.previews].reverse().find((p) => p.kind === 'image') ?? null);
  const wanted = $derived(
    pinned
      ? pinned.src
      : latest?.frame
      ? app.client.live(s.take, s.profile, latest.name, latest.frame.seq)
      : lastImage
        ? app.client.preview(s.take, s.profile, lastImage.path)
        : null,
  );

  // Preload, then swap, so the picture never flashes empty between frames.
  let shown = $state<string | null>(null);
  let key = $state(0);
  $effect(() => {
    const src = wanted;
    if (!src || src === shown) return;
    const img = new Image();
    img.onload = () => {
      shown = src;
      key++;
    };
    img.src = src;
  });

  const tOut = $derived(pinned ? pinned.t_out : (latest?.frame?.t_out ?? null));
  // Caption words around the frame's output time: the ones already spoken are lit, the current one highlighted.
  const line = $derived.by(() => {
    const w = s.words?.words;
    if (!w?.length || tOut === null) return [];
    let i = w.findIndex((x) => x[1] > tOut);
    if (i < 0) i = w.length - 1;
    const a = Math.max(0, i - 4);
    return w.slice(a, a + 9).map((x, k) => ({ text: x[2], state: x[0] > tOut ? 'later' : a + k === i ? 'now' : 'said' }));
  });
  const main = $derived<Source | null>(s.sources.find((x) => x.role === 'main') ?? s.sources.find((x) => x.role !== 'audio') ?? s.sources[0] ?? null);
  const isVideo = (x: Source | null) => !!x && !/\.(wav|flac|m4a|mp3|aac|ogg|opus)$/i.test(x.file);
  const mode = $derived.by(() => {
    if (pinned) return 'frame';
    const r = s.run;
    if (r.ended && r.ok === true) return 'done';
    if (r.ended && r.ok === false) return 'failed';
    if (shown && (r.current || r.run || s.active)) return 'frame';
    if (r.current || s.active || (r.run && !r.ended)) return 'running';
    if (shown) return 'frame';
    return s.sources.length ? 'source' : 'nofootage';
  });
  // The take's own picture: the source plays when serve can send it, else a still, else nothing (the facts stay).
  let sourceBroken = $state(false);
  let posterBroken = $state(false);
  let outBroken = $state<'master' | 'draft' | 'both' | null>(null);
  const posterUrl = $derived(app.caps.source_media && isVideo(main) && !posterBroken ? app.client.poster(s.take, main!.file) : null);
  const sourceUrl = $derived(app.caps.source_media && main && !sourceBroken ? app.client.source(s.take, main.file) : null);
  const outUrl = $derived(outBroken === 'both' ? null : app.client.media(s.take, s.profile, outBroken === 'master' ? 'draft' : 'master'));
  // Stage checklist around the current stage: two done, the one now, the next three.
  const checklist = $derived.by(() => {
    const r = s.run;
    const i = r.current ? r.order.indexOf(r.current) : r.order.findIndex((n) => r.stages[n].status !== 'done');
    if (i < 0) return [];
    return r.order.slice(Math.max(0, i - 2), i + 4).map((n) => ({ name: n, status: r.stages[n].status, now: n === r.current }));
  });
  const eta = $derived(runEta(s.run, s.lastSecs));
  const facts = $derived.by(() => {
    if (!main) return [];
    const f: string[] = [];
    if (main.duration) f.push(fmtSecs(main.duration));
    if (resolution(main)) f.push(`${resolution(main)}${main.width && main.height ? ` (${main.width}×${main.height})` : ''}`);
    if (main.fps) f.push(`${Math.round(main.fps * 100) / 100} fps`);
    if (main.audio != null) f.push(main.audio === 0 ? 'no audio' : `${main.audio} audio track${main.audio === 1 ? '' : 's'}`);
    return f;
  });
  const failure = $derived.by(() => {
    const r = s.run;
    const fe = r.failed ? r.stages[r.failed]?.error : null;
    return fe ?? r.endError;
  });
  // One short line for screen readers when the box changes state (not on every frame).
  const said = $derived(
    mode === 'failed' ? `Run stopped at ${s.run.failed ?? 'a stage'}${failure?.message ? `: ${failure.message}` : ''}` : mode === 'done' ? 'Run finished; the video is ready' : mode === 'running' || mode === 'frame' ? (s.run.current ? `Running ${s.run.current}` : 'Run starting') : '',
  );
  let busy = $state(false);
  async function retry() {
    if (!onstart || busy) return;
    busy = true;
    try {
      await onstart();
    } finally {
      busy = false;
    }
  }
  const kindLabel = $derived(latest?.frame?.kind === 'matte' ? 'matte' : latest?.frame?.kind === 'overlay' ? 'overlay' : 'frame');
</script>

<div class="pv" class:fit>
<p class="sr-only" role="status">{said}</p>
<figure class="frame" aria-label={mode === 'frame' ? 'Live frame' : 'Preview'} data-mode={mode}>
  {#if mode === 'frame' && shown}
    {#key key}
      <img class="enter" src={shown} alt={latest ? `Live ${latest.name} frame` : 'Latest preview'} />
    {/key}
    <div class="chips">
      {#if pinned}
        <span class="chip pin"><i></i>{pinnedStage ?? latest?.name ?? 'rendered'} · rendered frame</span>
        <span class="chip num">{fmtTime(pinned.t_out, true)}</span>
      {:else if latest}
        <span class="chip live" class:on={s.run.current === latest.name}><i></i>{latest.name} {kindLabel}</span>
        {#if tOut !== null}<span class="chip num">{fmtTime(tOut, true)}</span>{/if}
        {#if s.run.current && eta != null}<span class="chip num">{fmtSecs(eta)} left</span>{/if}
      {:else if lastImage}
        <span class="chip">{lastImage.stage} preview</span>
      {/if}
    </div>
    {#if line.length}
      <figcaption class="cap" aria-hidden="true">
        {#each line as w, i (i)}<span class={w.state}>{w.text}</span>{' '}{/each}
      </figcaption>
    {/if}
  {:else if mode === 'done' && outUrl}
    {#key outUrl}
      <!-- svelte-ignore a11y_media_has_caption -->
      <video class="media" src={outUrl} controls preload="metadata" playsinline onerror={() => (outBroken = outBroken === 'master' ? 'both' : 'master')}></video>
    {/key}
    <div class="chips"><span class="chip"><Icon name="circle-check" size={12} />{outBroken === 'master' ? 'Draft' : 'Master'}</span></div>
  {:else if mode === 'source' && sourceUrl && isVideo(main)}
    <!-- svelte-ignore a11y_media_has_caption -->
    <video class="media" src={sourceUrl} poster={posterUrl ?? undefined} controls preload="metadata" playsinline onerror={() => (sourceBroken = true)}></video>
    <div class="chips"><span class="chip">{ROLE_LABEL[main!.role] ?? 'Source'} · {main!.file}</span></div>
    <div class="bar">
      <div class="bt"><h2 class="bth">This take has not run yet</h2><span>{facts.join(' · ')}</span></div>
      {#if onstart}<Button onclick={retry} disabled={busy}><Icon name="play" size={14} />Start run</Button>{/if}
    </div>
  {:else}
    {#if (mode === 'source' || mode === 'running' || mode === 'failed' || mode === 'done') && posterUrl}
      <img class="backdrop" src={posterUrl} alt="" onerror={() => (posterBroken = true)} />
    {/if}
    <div class="state {mode}">
      {#if mode === 'nofootage'}
        <span class="ic" aria-hidden="true"><Icon name="upload" size={20} /></span>
        <h2 class="h">Add footage to start</h2>
        <p class="sub">This take has no video or audio files yet. Add them, and the picture shows here.</p>
        <Button variant="outline" href="#/new/{encodeURIComponent(s.take)}"><Icon name="folder-plus" size={15} />Add footage</Button>
      {:else if mode === 'source'}
        <span class="ic" aria-hidden="true"><Icon name="film" size={20} /></span>
        <h2 class="h">This take has not run yet</h2>
        {#if main}<p class="sub"><b class="fn">{main.file}</b></p>{/if}
        {#if facts.length}<p class="facts num">{facts.join(' · ')}</p>{/if}
        {#if onstart}<Button onclick={retry} disabled={busy}><Icon name="play" size={14} />Start run</Button>{/if}
      {:else if mode === 'running'}
        <p class="eyebrow"><span class="dotpulse" aria-hidden="true"></span>{s.run.current ? 'Working' : 'Starting'}</p>
        <h2 class="h">{s.run.current ? headline(s.run.current) : 'Getting ready'}</h2>
        {#if checklist.length}
          <ol class="check" aria-label="Stages">
            {#each checklist as c (c.name)}
              <li class={c.now ? 'now' : c.status}>
                <span class="mk" aria-hidden="true">{#if c.status === 'done'}<Icon name="check" size={12} />{:else if c.now}<i></i>{/if}</span>
                {c.name}<span class="sr-only">{c.status === 'done' ? ' done' : c.now ? ' now' : ' next'}</span>
              </li>
            {/each}
          </ol>
        {/if}
        <p class="sub num">{s.run.doneCount} of {s.run.order.length || '…'} stages{#if eta != null} · about {fmtSecs(eta)} left{/if}</p>
        <p class="sub small">The picture appears here when a stage that works on frames starts.</p>
        <div class="sweep" aria-hidden="true"></div>
      {:else if mode === 'failed'}
        <span class="ic bad" aria-hidden="true"><Icon name="alert" size={20} /></span>
        <h2 class="h">Stopped{s.run.failed ? ` at ${s.run.failed}` : ''}</h2>
        {#if failure}
          <p class="sub cause">{failure.message}</p>
          {#if failure.fix}<p class="sub">Fix: <code class="mono">{failure.fix}</code></p>{/if}
        {:else}
          <p class="sub">See the stage marked above for what happened.</p>
        {/if}
        {#if onstart}<Button onclick={retry} disabled={busy}><Icon name="rerun" size={14} />Retry</Button>{/if}
      {:else}
        <span class="ic" aria-hidden="true"><Icon name="circle-check" size={20} /></span>
        <h2 class="h">Finished</h2>
        <p class="sub">Open Review to watch the result and go through the decisions.</p>
      {/if}
    </div>
  {/if}
</figure>
</div>

<style>
  /* Always 16:9, never stretched: in the run view (fit) the box is the largest 16:9 that fits the space it has. */
  .pv { width: 100%; }
  .pv.fit { flex: 1 1 auto; min-height: 180px; container-type: size; display: grid; place-items: center; }
  .frame { position: relative; margin: 0; border-radius: var(--r-xl); overflow: hidden; background: #000000; border: 1px solid var(--c-line); box-shadow: var(--e-3); aspect-ratio: 16 / 9; width: 100%; }
  .pv.fit .frame { width: min(100cqw, 100cqh * 16 / 9); }
  @media (max-width: 1100px) { .pv.fit { container-type: normal; min-height: 0; } .pv.fit .frame { width: 100%; } }
  img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; outline: none; }
  .chips { position: absolute; left: 14px; top: 14px; display: flex; gap: 8px; }
  .chips .chip { background: rgba(0, 0, 0, 0.72); backdrop-filter: blur(8px); border-color: rgba(255, 255, 255, 0.1); color: #f5f5f5; }
  .live i { width: 7px; height: 7px; border-radius: 50%; background: #8c8c8c; }
  .pin i { width: 7px; height: 7px; border-radius: 2px; background: #f5f5f5; }
  .live.on i { background: #fff; box-shadow: 0 0 6px rgba(255, 255, 255, 0.6); animation: pulse 1.6s ease-in-out infinite; }
  .cap { position: absolute; left: 50%; bottom: 6%; transform: translateX(-50%); width: max-content; max-width: 90%; text-align: center; font-weight: 650; font-size: clamp(16px, 2.1vw, 30px); line-height: 1.25; text-shadow: 0 2px 10px rgba(0, 0, 0, 0.8); }
  .cap span { transition: color var(--m-base) var(--m-ease); }
  .cap .later { color: rgba(255, 255, 255, 0.38); }
  .cap .said { color: #fff; }
  .cap .now { color: #fff; text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 6px; }
  .media { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; background: #000; }
  .media:focus-visible { outline: 2px solid #ffffff; outline-offset: -2px; }
  .backdrop { opacity: 0.22; filter: blur(2px) grayscale(1); transform: scale(1.02); }
  .state { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; text-align: center; padding: 24px; color: #f5f5f5;
    background: radial-gradient(120% 90% at 50% 40%, rgba(255, 255, 255, 0.045), transparent 60%); }
  .state.nofootage { background: repeating-linear-gradient(135deg, rgba(255, 255, 255, 0.025) 0 12px, transparent 12px 24px); }
  .ic { width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center; border: 1px solid rgba(255, 255, 255, 0.14); background: rgba(255, 255, 255, 0.06); }
  .ic.bad { color: #f2726f; } /* the box is black in both themes */
  .h { font-size: var(--fs-xl); font-weight: 600; letter-spacing: -0.01em; }
  .sub { color: #a3a3a3; max-width: 56ch; }
  .sub.small { font-size: var(--fs-sm); color: #8c8c8c; }
  .sub.cause { color: #f5f5f5; }
  .fn { color: #f5f5f5; font-weight: 500; }
  .facts { color: #a3a3a3; font-size: var(--fs-sm); }
  .eyebrow { display: inline-flex; align-items: center; gap: 8px; font-size: var(--fs-xs); text-transform: uppercase; letter-spacing: 0.08em; color: #a3a3a3; font-weight: 600; }
  .dotpulse { width: 7px; height: 7px; border-radius: 50%; background: #f5f5f5; animation: pulse 1.6s ease-in-out infinite; }
  .check { list-style: none; margin: 4px 0; padding: 0; display: flex; flex-wrap: wrap; justify-content: center; gap: 6px; max-width: 640px; }
  .check li { display: inline-flex; align-items: center; gap: 6px; height: 28px; padding: 0 10px; border-radius: 999px; border: 1px solid rgba(255, 255, 255, 0.12); color: #8c8c8c; font-size: var(--fs-sm); }
  .check li.done { color: #d4d4d4; }
  .check li.now { color: #0a0a0a; background: #f5f5f5; border-color: transparent; font-weight: 600; }
  .check .mk { display: inline-grid; place-items: center; width: 12px; }
  .check li.now .mk i { width: 6px; height: 6px; border-radius: 50%; background: #0a0a0a; animation: pulse 1.6s ease-in-out infinite; }
  .sweep { position: absolute; left: 0; right: 0; bottom: 0; height: 2px; background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.55), transparent); background-size: 40% 100%; background-repeat: no-repeat; animation: sweep 1.8s var(--m-ease) infinite; }
  @keyframes sweep { from { background-position: -40% 0; } to { background-position: 140% 0; } }
  .bar { position: absolute; left: 0; right: 0; bottom: 0; display: flex; align-items: center; gap: 12px; padding: 12px 14px; background: linear-gradient(transparent, rgba(0, 0, 0, 0.78)); pointer-events: none; }
  .bar > :global(*) { pointer-events: auto; }
  .bt { flex: 1; display: flex; flex-direction: column; color: #f5f5f5; min-width: 0; }
  .bth { font-size: var(--fs-lg); font-weight: 600; }
  .bt span { color: #a3a3a3; font-size: var(--fs-sm); }
  .media + .chips + .bar { bottom: 44px; }
  @media (prefers-reduced-motion: reduce) { .sweep, .dotpulse, .check li.now .mk i { animation: none; } }
  code { background: rgba(255, 255, 255, 0.08); padding: 2px 6px; border-radius: 6px; font-size: var(--fs-sm); color: #f5f5f5; user-select: all; }
</style>
