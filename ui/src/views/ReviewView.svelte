<script lang="ts">
  import { onMount } from 'svelte';
  import { app } from '../lib/app.svelte';
  import type { Session } from '../lib/session.svelte';
  import { bindKeys } from '../lib/keys';
  import { addNote, currentIndex, decisions, KIND_COLOR, removeNote, vote, type Decision, type DecisionKind } from '../lib/reviewModel';
  import { fmtTime } from '../lib/runModel';
  import type { Box, ChangeFields, ReviewPack, SignoffStatus } from '../lib/types';
  import Timeline from '../components/Timeline.svelte';
  import DecisionList from '../components/DecisionList.svelte';
  import SignoffBar from '../components/SignoffBar.svelte';
  import BeforeAfter from '../components/BeforeAfter.svelte';
  import ShapePanel from '../components/ShapePanel.svelte';
  import Icon from '../components/Icon.svelte';
  import EmptyState from '../components/EmptyState.svelte';
  import { arrangeable, marginFor, nearest, placeBox, placeLabel, resized, step, type Arrangeable, type Place } from '../lib/arrange';

  let { s }: { s: Session } = $props();

  let pack = $state<ReviewPack | null>(null);
  let packError = $state<string | null>(null);
  let signoff = $state<SignoffStatus | null>(null);
  let source = $state<'draft' | 'master' | 'ba'>('master');
  let draftOk = $state(false);
  let draftN = $state(0); // bumps the draft URL after a new draft render
  let baStage = $state('render');
  let video = $state<HTMLVideoElement | null>(null);
  let t = $state(0);
  let playing = $state(false);
  let kinds = $state<Set<DecisionKind> | null>(null);
  let noteText = $state('');
  let noteBox = $state<HTMLInputElement | null>(null);
  let arrange = $state(false);
  let editCuts = $state(false);
  let saving = $state(false);

  const list = $derived(pack ? decisions(pack) : []);
  const cur = $derived(currentIndex(list, t, kinds ?? undefined));
  const curD = $derived(cur >= 0 ? list[cur] : null);
  const duration = $derived(pack?.runtime ?? s.duration);
  const fps = $derived(pack?.out_fps ?? 30);
  const src = $derived(source === 'draft' && draftOk ? app.client.media(s.take, s.profile, 'draft', { n: draftN || undefined }) : app.client.media(s.take, s.profile, 'master'));
  const boxes = $derived(
    pack
      ? [
          ...pack.graphics.filter((g) => g.box).map((g) => ({ id: g.id, rev: g.rev, label: g.kind, box: g.box as Box, t0: g.out0, t1: g.out1, ar: arrangeable(g.id) })),
          ...pack.overlays.filter((o) => o.box).map((o) => ({ id: o.id, rev: o.rev, label: o.owner === 'camoverlay' ? 'camera' : o.kind, box: o.box as Box, t0: o.out0, t1: o.out1, ar: arrangeable(o.id, o.owner) })),
        ]
      : [],
  );
  const activeBoxes = $derived(boxes.filter((b) => (arrange ? !!b.ar : t >= b.t0 && t < b.t1)));

  async function load() {
    const c = app.client;
    try {
      pack = await c.reviewPack(s.take, s.profile);
      packError = null;
    } catch (e) {
      packError = (e as Error).message;
    }
    c.signoff(s.take, s.profile).then((v) => (signoff = v)).catch((e) => app.error(e, 'Could not read the sign-offs'));
    if (app.caps.draft) {
      // Probe the draft: play it when there is one (R1), else the master.
      fetch(c.media(s.take, s.profile, 'draft'), { method: 'GET', headers: { Range: 'bytes=0-0' } })
        .then((r) => {
          draftOk = r.ok;
          if (r.ok) source = 'draft';
        })
        .catch(() => (draftOk = false));
    }
    void s.loadFeedback();
  }
  onMount(() => {
    void load();
    return bindKeys([
      { keys: 'Space / K', what: 'Play or pause', group: 'Review', run: () => toggle() },
      { keys: 'J', what: 'Back 5 seconds', group: 'Review', run: () => seek(t - 5) },
      { keys: 'L', what: 'Forward 5 seconds', group: 'Review', run: () => seek(t + 5) },
      { keys: ', / .', what: 'One frame back or forward', group: 'Review', run: (e) => seek(t + (e.key === ',' ? -1 : 1) / fps) },
      { keys: 'ArrowUp / ArrowDown', what: 'Previous or next decision', group: 'Review', run: (e) => jump(e.key === 'ArrowUp' ? -1 : 1) },
      { keys: 'A', what: 'Approve the current decision', group: 'Review', run: () => curD && onvote(curD, 'approve') },
      { keys: 'X', what: 'Reject the current decision', group: 'Review', run: () => curD && onvote(curD, 'reject') },
      { keys: 'N', what: 'Note at the playhead', group: 'Review', run: () => noteBox?.focus() },
      { keys: 'B', what: 'Before / after', group: 'Review', run: () => (source = source === 'ba' ? (draftOk ? 'draft' : 'master') : 'ba') },
      { keys: 'D', what: 'Draft or master', group: 'Review', run: () => (source = source === 'draft' ? 'master' : draftOk ? 'draft' : 'master') },
      { keys: 'Ctrl+Z', what: 'Undo a decision edit', group: 'Review', run: () => s.undo() },
      { keys: 'Ctrl+Y', what: 'Redo', group: 'Review', run: () => s.redo() },
      { keys: 'S', what: 'Save feedback', group: 'Review', run: () => void save() },
    ]);
  });

  function toggle() {
    if (!video || source === 'ba') return;
    if (video.paused) void video.play();
    else video.pause();
  }
  function seek(x: number) {
    t = Math.min(Math.max(0, x), duration || 0);
    if (video && Math.abs(video.currentTime - t) > 0.01) video.currentTime = t;
  }
  function jump(d: number) {
    const vis = list.map((x, i) => ({ x, i })).filter(({ x }) => !kinds || kinds.has(x.kind));
    const at = vis.findIndex(({ i }) => i === cur);
    const target = vis[Math.min(vis.length - 1, Math.max(0, (at < 0 ? (d > 0 ? -1 : 0) : at) + d))];
    if (target) seek(target.x.t0 + 0.001);
  }
  // Scrubbing the timeline moves the video; the video playing moves the timeline.
  let lastSet = 0;
  $effect(() => {
    const x = t;
    if (video && !playing && Math.abs(video.currentTime - x) > 0.05 && performance.now() - lastSet > 30) video.currentTime = x;
  });
  function ontime() {
    if (!video) return;
    lastSet = performance.now();
    t = video.currentTime;
  }
  function onvote(d: Decision, a: 'approve' | 'reject') {
    if (!d.votable) return app.toast('info', 'A word trim is shown for context; feedback cannot approve or reject it.');
    s.edit((fb, changes) => ({ fb: vote(fb, d, a), changes }));
  }
  function note() {
    if (!noteText.trim()) return;
    s.edit((fb, changes) => ({ fb: addNote(fb, t, noteText), changes }));
    noteText = '';
    noteBox?.blur();
  }
  async function save() {
    if (!app.caps.feedback || s.fbAvailable === false) return app.toast('info', 'Saving feedback comes with the R3 feedback step; your votes stay here until then.');
    saving = true;
    if (await s.saveFeedback()) app.toast('ok', 'Feedback saved');
    saving = false;
  }
  async function apply() {
    if (!app.caps.feedback) return;
    saving = true;
    try {
      if (s.fb.dirty) await s.saveFeedback();
      await app.client.applyFeedback(s.take, s.profile);
      app.toast('ok', 'Applying feedback: the affected stages re-run');
      await s.refreshRun();
    } catch (e) {
      app.error(e, 'Could not apply the feedback');
    } finally {
      saving = false;
    }
  }
  function oncutdrag(i: number, edge: 'in' | 'out', tt: number) {
    const piece = pack?.cuts.slice().sort((a, b) => a.out0 - b.out0)[i];
    if (!piece) return;
    const delta = tt - (edge === 'in' ? piece.out0 : piece.out1);
    s.edit((fb, changes) => {
      const prev = changes.find((c) => c.id === piece.id)?.value as { in?: number; out?: number } | undefined;
      const value = { ...(prev ?? {}), [edge]: Math.round(((prev?.[edge] ?? 0) + delta) * 1000) / 1000 };
      return { fb, changes: [...changes.filter((c) => c.id !== piece.id), { id: piece.id, rev: piece.rev, value, t: edge === 'in' ? piece.out0 : piece.out1, stage: 'cut', label: `piece ${piece.n} ${edge === 'in' ? 'start' : 'end'} ${delta >= 0 ? '+' : ''}${delta.toFixed(2)} s` }] };
    });
  }

  // Arrange (#20, touch first): drag a graphic to a place or the camera to a bottom corner; it snaps on release and
  // becomes a proposed change in feedback terms (graphic `place`; camera `params.corner` / `params.size`). Pointer
  // events throughout: one finger moves, two fingers on the camera resize it, arrow keys step between places.
  type Arr = { id: string; rev: string; label: string; box: Box; t0: number; ar: Arrangeable | null };
  let drag = $state<null | { id: string; x0: number; y0: number; box: Box; el: DOMRect; mode: 'move' | 'size'; grow: number }>(null);
  let live = $state<Record<string, Box>>({});
  const dragging = $derived(drag ? boxes.find((b) => b.id === drag!.id) ?? null : null);
  const fingers = new Map<number, { x: number; y: number }>();
  let pinch: { d0: number; box: Box } | null = null;
  const placed = (b: Arr) => live[b.id] ?? b.box;
  const placeOf = (b: Arr) => (b.ar ? nearest(placed(b), b.ar.places, marginFor(b.ar)) : null);

  function boxDown(e: PointerEvent, b: Arr, mode: 'move' | 'size') {
    if (!b.ar) return;
    e.stopPropagation();
    e.preventDefault();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const el = (e.currentTarget as HTMLElement).closest('.stage')!.getBoundingClientRect();
    if (fingers.size === 2 && b.ar.kind === 'camera') {
      const [p, q] = [...fingers.values()];
      pinch = { d0: Math.hypot(p.x - q.x, p.y - q.y) || 1, box: placed(b) };
    }
    const grow = mode === 'size' && placeOf(b) === 'bottom-right' ? -1 : 1; // the grip is on the inner side
    drag = { id: b.id, x0: e.clientX, y0: e.clientY, box: placed(b), el, mode, grow };
  }
  function boxMove(e: PointerEvent) {
    if (!drag || !fingers.has(e.pointerId)) return;
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const b = drag.box;
    const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
    if (pinch && fingers.size >= 2) {
      const [p, q] = [...fingers.values()];
      const k = Math.hypot(p.x - q.x, p.y - q.y) / pinch.d0;
      live = { ...live, [drag.id]: anchored(pinch.box, resized(pinch.box, pinch.box.w * k)) };
      return;
    }
    const dx = (e.clientX - drag.x0) / drag.el.width;
    const dy = (e.clientY - drag.y0) / drag.el.height;
    live = {
      ...live,
      [drag.id]: drag.mode === 'size' ? anchored(b, resized(b, b.w + dx * drag.grow)) : { ...b, x: clamp(b.x + dx, 0, 1 - b.w), y: clamp(b.y + dy, 0, 1 - b.h) },
    };
  }
  /** A resized camera keeps its bottom corner where it was. */
  function anchored(from: Box, to: Box): Box {
    const right = from.x + from.w > 0.5 + 1e-6 && from.x > 0.5 - from.w / 2;
    return { ...to, x: right ? from.x + from.w - to.w : from.x, y: from.y + from.h - to.h };
  }
  function boxUp(e: PointerEvent) {
    fingers.delete(e.pointerId);
    if (fingers.size) return; // the other finger is still down: keep going
    pinch = null;
    if (!drag) return;
    const id = drag.id;
    const moved = live[id];
    drag = null;
    const b = boxes.find((x) => x.id === id);
    if (!moved || !b?.ar) return;
    settle(b, nearest(moved, b.ar.places, marginFor(b.ar)), moved);
  }
  function boxKey(e: KeyboardEvent, b: Arr) {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!d || !b.ar) return;
    e.preventDefault();
    e.stopPropagation();
    const from = placeOf(b)!;
    const to = step(from, b.ar.places as readonly string[], d[0], d[1], placed(b), marginFor(b.ar));
    if (to !== from) settle(b, to, placed(b));
  }
  /** Snap to the place and record it, once per decision (a later move replaces the earlier one). */
  function settle(b: Arr, place: string, box: Box) {
    if (!b.ar) return;
    const snapped = placeBox(box, place, marginFor(b.ar));
    live = { ...live, [b.id]: snapped };
    const r2 = (v: number) => Math.round(v * 100) / 100;
    const same = (x: number, y: number) => Math.abs(x - y) < 0.005;
    const orig = placeBox(b.box, nearest(b.box, b.ar.places, marginFor(b.ar)), marginFor(b.ar));
    const origPlace = nearest(b.box, b.ar.places, marginFor(b.ar));
    const sized = b.ar.kind === 'camera' && !same(snapped.w, b.box.w);
    if (place === origPlace && !sized) {
      // back where the edit had it: no change left to propose
      s.edit((fb, changes) => ({ fb, changes: changes.filter((c) => c.id !== b.id) }));
      live = { ...live, [b.id]: orig };
      return;
    }
    const fbf: ChangeFields =
      b.ar.kind === 'graphic'
        ? { place: place as Place }
        : { params: { ...(place !== origPlace ? { corner: place } : {}), ...(sized ? { size: r2(snapped.w) } : {}) } };
    const what = [place !== origPlace ? `to ${placeLabel(place)}` : '', sized ? `size ${Math.round(r2(snapped.w) * 100)}%` : ''].filter(Boolean).join(', ');
    s.edit((fb, changes) => ({
      fb,
      changes: [
        ...changes.filter((c) => c.id !== b.id),
        { id: b.id, rev: b.rev, fb: fbf, t: b.t0, stage: b.ar!.kind === 'graphic' ? 'graphics' : 'camoverlay', label: `${b.label} ${what}` },
      ],
    }));
  }
  // An undo / redo that drops the change puts the box back where the edit has it.
  $effect(() => {
    const ids = new Set(s.changes.map((c) => c.id));
    for (const id of Object.keys(live)) if (!ids.has(id) && drag?.id !== id) delete live[id];
  });
</script>

<div class="review">
  <div class="toolbar">
    <SignoffBar take={s.take} profile={s.profile} status={signoff} onchange={(v) => (signoff = v)} />
    <div class="sp"></div>
    <button class="btn sm ghost icon" disabled={!s.canUndo} onclick={() => s.undo()} aria-label="Undo (Ctrl+Z)" title="Undo (Ctrl+Z)"><Icon name="undo" /></button>
    <button class="btn sm ghost icon" disabled={!s.canRedo} onclick={() => s.redo()} aria-label="Redo (Ctrl+Y)" title="Redo (Ctrl+Y)"><Icon name="redo" /></button>
    {#if app.caps.feedback && s.fbAvailable !== false}
      <button class="btn sm" disabled={saving || !s.fb.dirty} onclick={save}>Save feedback {#if s.fb.dirty}<i class="dirty" aria-label="unsaved"></i>{/if}</button>
      <button class="btn sm primary" disabled={saving} onclick={apply}><Icon name="rerun" size={14} />Apply and re-run</button>
    {:else}
      <span class="soon" title="Saving and applying feedback come with the R3 feedback step">Feedback: coming soon</span>
    {/if}
  </div>

  {#if !pack && packError}
    <div class="panel fill">
      <EmptyState icon="film" title="Nothing to review yet">
        <p>{packError}</p>
        <p class="muted">Run the take at least up to the cut; the decisions and the video show up here.</p>
      </EmptyState>
    </div>
  {:else}
    <div class="grid">
      <div class="left">
        <div class="player panel">
          <!-- svelte-ignore a11y_no_static_element_interactions -->
          <div class="stage" class:arranging={arrange} onpointermove={boxMove} onpointerup={boxUp} onpointercancel={boxUp}>
            {#if source === 'ba'}
              <BeforeAfter take={s.take} profile={s.profile} stage={baStage} at={t} onstage={(n) => (baStage = n)} />
            {:else}
              <!-- svelte-ignore a11y_media_has_caption -->
              <video
                bind:this={video}
                {src}
                preload="auto"
                playsinline
                ontimeupdate={ontime}
                onplay={() => (playing = true)}
                onpause={() => (playing = false)}
                onclick={toggle}
              ></video>
              {#if dragging?.ar}
                <!-- where it can land: every place for a graphic, the two bottom corners for the camera -->
                {#each dragging.ar.places as p (p)}
                  {@const g = placeBox(live[dragging.id] ?? dragging.box, p, marginFor(dragging.ar))}
                  <i class="slot" class:hit={placeOf(dragging) === p} style="left:{g.x * 100}%;top:{g.y * 100}%;width:{g.w * 100}%;height:{g.h * 100}%" aria-hidden="true"></i>
                {/each}
              {/if}
              {#each activeBoxes as b (b.id)}
                {@const bx = live[b.id] ?? b.box}
                <div class="box" class:edit={arrange} class:held={drag?.id === b.id} class:moved={s.changes.some((c) => c.id === b.id)} style="left:{bx.x * 100}%;top:{bx.y * 100}%;width:{bx.w * 100}%;height:{bx.h * 100}%">
                  <span>{b.label}{#if arrange && b.ar}{' · '}{placeLabel(placeOf(b) ?? '')}{/if}</span>
                  {#if arrange && b.ar}
                    <button class="move" aria-label="Place {b.label}: {placeLabel(placeOf(b) ?? '')}; drag, or arrow keys" onpointerdown={(e) => boxDown(e, b, 'move')} onkeydown={(e) => boxKey(e, b)}></button>
                    {#if b.ar.kind === 'camera'}
                      <!-- the grip sits at the camera's inner top corner, outside its box, so it never covers the move target -->
                      <button class="size" class:l={placeOf(b) === 'bottom-right'} aria-label="Resize {b.label}" onpointerdown={(e) => boxDown(e, b, 'size')}><i></i></button>
                    {/if}
                  {/if}
                </div>
              {/each}
            {/if}
            {#if source !== 'ba'}<span class="srcchip chip">{source === 'draft' && draftOk ? 'draft' : 'master'}</span>{/if}
          </div>
          <div class="ctrl">
            <button class="btn icon play" onclick={toggle} aria-label={playing ? 'Pause' : 'Play'} disabled={source === 'ba'}><Icon name={playing ? 'pause' : 'play'} /></button>
            <span class="tc mono num">{fmtTime(t, true)} <span>/ {fmtTime(duration, true)}</span></span>
            <button class="btn sm ghost" class:on={arrange} aria-pressed={arrange} onclick={() => (arrange = !arrange)} disabled={!boxes.some((b) => b.ar) || source === 'ba'} title="Drag graphics and the camera to a new place">Arrange</button>
            <button class="btn sm ghost" class:on={editCuts} aria-pressed={editCuts} onclick={() => (editCuts = !editCuts)}>Edit cuts</button>
            <div class="sp"></div>
            {#if source === 'ba'}
              <select bind:value={baStage} aria-label="Stage to compare">
                <option value="skin">skin</option><option value="bokeh">bokeh</option><option value="render">render</option>
              </select>
            {/if}
            <div class="seg" role="tablist" aria-label="Picture">
              <button role="tab" aria-selected={source === 'draft'} class:on={source === 'draft'} disabled={!draftOk} title={app.caps.draft ? (draftOk ? 'The draft render' : 'No draft yet') : 'Draft renders: coming soon (R1)'} onclick={() => (source = 'draft')}>Draft{#if !app.caps.draft}<small>soon</small>{/if}</button>
              <button role="tab" aria-selected={source === 'master'} class:on={source === 'master'} onclick={() => (source = 'master')}>Master</button>
              <button role="tab" aria-selected={source === 'ba'} class:on={source === 'ba'} onclick={() => (source = 'ba')}>Before / after</button>
            </div>
          </div>
        </div>

        <form class="note panel" onsubmit={(e) => (e.preventDefault(), note())}>
          <Icon name="note" />
          <span class="at mono num">{fmtTime(t, true)}</span>
          <input bind:this={noteBox} bind:value={noteText} placeholder="Note at the playhead…" aria-label="Note at the playhead" />
          <span class="kbd">N</span>
          <button class="btn sm" disabled={!noteText.trim()}>Add</button>
        </form>
        {#if s.fb.notes.length}
          <ul class="notes">
            {#each s.fb.notes as n, i (i)}
              <li><button class="at mono num" onclick={() => seek(n.t)}>{fmtTime(n.t, true)}</button><span>{n.text}</span><button class="btn ghost icon sm" aria-label="Remove note" onclick={() => s.edit((fb, ch) => ({ fb: removeNote(fb, i), changes: ch }))}><Icon name="x" size={12} /></button></li>
            {/each}
          </ul>
        {/if}
        <ShapePanel {s} current={curD} {fps} ondraft={() => { draftOk = true; draftN++; source = 'draft'; }} />
      </div>

      <DecisionList {list} current={cur} fb={s.fb} bind:kinds onseek={(d) => seek(d.t0 + 0.001)} {onvote} />
    </div>
  {/if}

  <Timeline
    {duration}
    bind:time={t}
    peaks={s.peaks}
    words={s.words}
    pieces={s.edl?.pieces ?? []}
    notes={s.fb.notes}
    {editCuts}
    {oncutdrag}
    markers={list.filter((d) => !kinds || kinds.has(d.kind)).map((d, i) => ({ id: d.id, t0: d.t0, t1: d.t1, color: KIND_COLOR[d.kind], current: d === curD, label: `${d.label} ${fmtTime(d.t0)}` }))}
    onmarker={(id) => {
      const d = list.find((x) => x.id === id);
      if (d) seek(d.t0 + 0.001);
    }}
  />
</div>

<style>
  .review { display: grid; grid-template-rows: auto minmax(0, 1fr) auto; gap: 12px; height: 100%; min-height: 0; }
  .toolbar { display: flex; align-items: center; gap: 8px; }
  .sp { flex: 1; }
  .soon { font-size: var(--fs-sm); color: var(--c-muted); padding: 0 6px; }
  .dirty { width: 7px; height: 7px; border-radius: 50%; background: var(--c-accent); }
  .fill { flex: 1; }
  .muted { color: var(--c-muted); }
  .grid { display: grid; grid-template-columns: minmax(0, 1fr) 420px; gap: 12px; min-height: 0; }
  .left { display: flex; flex-direction: column; gap: 10px; min-height: 0; min-width: 0; overflow: auto; }
  .left > :global(*) { flex: none; }
  .left > .player { flex: 1 1 0; min-height: 220px; display: flex; flex-direction: column; }
  .player { padding: 10px; }
  .stage { position: relative; flex: 1 1 0; min-height: 0; aspect-ratio: 16 / 9; max-width: 100%; margin: 0 auto; border-radius: var(--r-lg); overflow: hidden; background: #05060c; }
  .stage :global(.ba) { margin: 0; height: 100%; }
  .stage :global(.ba .stack) { height: 100%; }
  video { width: 100%; height: 100%; display: block; object-fit: contain; outline: none; cursor: pointer; }
  .srcchip { position: absolute; left: 10px; top: 10px; background: rgba(8, 9, 18, 0.72); color: var(--c-text); border-color: rgba(255, 255, 255, 0.1); pointer-events: none; }
  .box { position: absolute; border: 1.5px dashed color-mix(in srgb, var(--c-derived) 85%, white); border-radius: 6px; pointer-events: none; }
  .box span { position: absolute; top: -20px; left: 0; font-size: var(--fs-xs); background: var(--c-derived); color: var(--c-bg); padding: 1px 6px; border-radius: 4px; font-weight: 600; }
  .box.edit { pointer-events: auto; background: color-mix(in srgb, var(--c-derived) 12%, transparent); }
  .box .move { position: absolute; left: 0; top: 50%; transform: translateY(-50%); width: 100%; height: max(100%, 44px); min-width: 44px; min-height: 44px; background: none; border: none; cursor: grab; touch-action: none; }
  .box.held .move { cursor: grabbing; }
  .box.held { border-style: solid; transition: none; }
  .box.edit:not(.held) { transition-property: left, top, width, height; transition-duration: var(--m-fast); transition-timing-function: var(--ease-out, ease-out); }
  .box.moved { border-color: var(--c-accent); }
  .box.moved span { background: var(--c-accent); }
  /* a 44 px grip with a small visible handle, at the corner that grows */
  .box .size { position: absolute; right: -52px; top: -52px; width: 44px; height: 44px; min-width: 44px; min-height: 44px; display: grid; place-items: center; background: none; border: none; padding: 0; cursor: nesw-resize; touch-action: none; }
  .box .size.l { right: auto; left: -52px; cursor: nwse-resize; }
  .box .size i { width: 16px; height: 16px; border-radius: 5px; background: var(--c-derived); border: 2px solid var(--c-bg); }
  .stage.arranging { touch-action: none; }
  .slot { position: absolute; border: 1.5px dashed rgba(255, 255, 255, 0.28); border-radius: 6px; pointer-events: none; }
  .slot.hit { border: 2px solid var(--c-accent); background: color-mix(in srgb, var(--c-accent) 22%, transparent); }
  .ctrl { display: flex; align-items: center; gap: 10px; padding: 10px 4px 0; }
  .play { border-radius: 12px; background: var(--c-text); color: var(--c-bg); border: none; }
  .play:hover { background: var(--c-text); filter: brightness(0.92); }
  .tc { font-size: var(--fs-md); }
  .tc span { color: var(--c-faint); }
  .btn.on { color: var(--c-accent); background: var(--c-accent-soft); }
  .seg { display: flex; padding: 3px; gap: 2px; background: var(--c-raised); border: 1px solid var(--c-line); border-radius: var(--r-md); }
  .seg button { display: inline-flex; gap: 4px; align-items: baseline; border: none; background: none; color: var(--c-muted); padding: 5px 11px; border-radius: 7px; cursor: pointer; font-size: var(--fs-sm); }
  .seg button.on { background: var(--c-hover); color: var(--c-text); }
  .seg button:disabled { opacity: 0.6; cursor: not-allowed; }
  .seg small { font-size: 10px; color: var(--c-warn); }
  select { background: var(--c-raised); color: var(--c-text); border: 1px solid var(--c-line); border-radius: var(--r-sm); padding: 5px 8px; font: inherit; }
  .note { display: flex; align-items: center; gap: 10px; padding: 8px 10px 8px 14px; color: var(--c-muted); }
  .note input { flex: 1; min-height: 34px; background: transparent; border: none; color: var(--c-text); font: inherit; }
  .note input:focus { outline: none; }
  .note:focus-within { border-color: color-mix(in srgb, var(--c-accent) 50%, var(--c-line)); }
  .at { color: var(--c-words); background: color-mix(in srgb, var(--c-words) 14%, transparent); padding: 2px 7px; border-radius: 6px; font-size: var(--fs-sm); border: none; cursor: pointer; }
  .notes { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 4px; }
  .notes li { display: flex; align-items: center; gap: 10px; padding: 4px 8px; border-radius: var(--r-md); background: var(--c-surface); border: 1px solid var(--c-line); font-size: var(--fs-sm); }
  .notes li span { flex: 1; }
  @media (pointer: coarse) {
    .note input { min-height: 44px; }
  }
</style>
