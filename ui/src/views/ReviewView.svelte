<script lang="ts">
  import * as Tabs from '$lib/components/ui/tabs';
  import { Button } from '$lib/components/ui/button';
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
  import {
    arrangeable, BASELINE_DEFAULT, baselineOf, cropRect, dragBaseline, dragCentre, earliestStage, FIT, framingOf, marginFor, nearest,
    nudgeBaseline, panBy, pinchScale, placeBox, placeLabel, resized, step, zoomAt, type Arrangeable, type Framing, type Place, type View,
    bandCrossing,
    gripX,
  } from '../lib/arrange';
  import type { MoveEntry } from '../lib/types';
  import { MediaQuery } from 'svelte/reactivity';
  import MobileSheet from '../components/MobileSheet.svelte';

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
  let decisionsOpen = $state(false);
  const mobile = new MediaQuery('(max-width: 1099px)');

  const list = $derived(pack ? decisions(pack) : []);
  const cur = $derived(currentIndex(list, t, kinds ?? undefined));
  const curD = $derived(cur >= 0 ? list[cur] : null);
  const duration = $derived(pack?.runtime ?? s.duration);
  const fps = $derived(pack?.out_fps ?? 30);
  // The player shows the master, which can start with a held lead-in picture or an intro: every time here is edit time.
  const off = $derived(pack?.master_offset_s ?? 0);
  const src = $derived(source === 'draft' && draftOk ? app.client.media(s.take, s.profile, 'draft', { n: draftN || undefined }) : app.client.media(s.take, s.profile, 'master'));
  const boxes = $derived(
    pack
      ? [
          ...pack.graphics.filter((g) => g.box).map((g) => ({ id: g.id, rev: g.rev, label: g.kind, box: g.box as Box, t0: g.out0, t1: g.out1, ar: arrangeable(g.id) })),
          ...pack.overlays.filter((o) => o.box).map((o) => ({ id: o.id, rev: o.rev, label: o.owner === 'camoverlay' ? 'camera' : o.kind, box: o.box as Box, t0: o.out0, t1: o.out1, ar: arrangeable(o.id, o.owner, { camCorner: !!app.caps.cam_corner, box: o.box as Box }) })),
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
      { keys: '+ / =', what: 'Zoom the picture in', group: 'Review', run: () => zoomBy(1.25) },
      { keys: '-', what: 'Zoom the picture out', group: 'Review', run: () => zoomBy(0.8) },
      { keys: '0', what: 'Fit the picture', group: 'Review', run: () => (view = FIT) },
    ]);
  });

  function toggle() {
    if (!video || source === 'ba') return;
    if (video.paused) void video.play();
    else video.pause();
  }
  function seek(x: number) {
    t = Math.min(Math.max(0, x), duration || 0);
    if (video && Math.abs(video.currentTime - (t + off)) > 0.01) video.currentTime = t + off;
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
    if (video && !playing && Math.abs(video.currentTime - (x + off)) > 0.05 && performance.now() - lastSet > 30) video.currentTime = x + off;
  });
  function ontime() {
    if (!video) return;
    lastSet = performance.now();
    t = Math.max(0, video.currentTime - off);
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
  // "Re-run from <stage>": the earliest stage the proposed changes touch (rushes.pipeline order).
  const rerunFrom = $derived(earliestStage(s.changes.map((c) => c.stage)));
  async function apply() {
    if (!app.caps.feedback) return;
    saving = true;
    try {
      if (s.fb.dirty && !(await s.saveFeedback())) return;
      const r = await app.client.applyFeedback(s.take, s.profile);
      if (r?.conflicts?.length) app.toast('info', `${r.conflicts.length} decision(s) changed since you reviewed them; not applied: ${r.conflicts.map((c) => c.id).join(', ')}`);
      if (rerunFrom) {
        await app.client.run(s.take, { profile: s.profile, from: rerunFrom });
        app.toast('ok', `Feedback applied: re-running from ${rerunFrom}`);
      } else app.toast('ok', r?.edits_changed ? 'Feedback applied: run the take again to see it' : 'Feedback applied: nothing to change');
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
    const el = (e.currentTarget as HTMLElement).closest('.content')!.getBoundingClientRect(); // zoom included
    if (fingers.size === 2 && b.ar.kind === 'camera') {
      const [p, q] = [...fingers.values()];
      pinch = { d0: Math.hypot(p.x - q.x, p.y - q.y) || 1, box: placed(b) };
    }
    const grow = mode === 'size' && placeOf(b)?.endsWith('right') ? -1 : 1; // the grip is on the inner side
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
  /** A resized camera keeps its outer corner where it was. */
  function anchored(from: Box, to: Box): Box {
    const right = from.x + from.w > 0.5 + 1e-6 && from.x > 0.5 - from.w / 2;
    const top = from.y + from.h / 2 < 0.5;
    return { ...to, x: right ? from.x + from.w - to.w : from.x, y: top ? from.y : from.y + from.h - to.h };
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
    for (const id of Object.keys(cropLive)) if (!ids.has(id) && crop?.id !== id) delete cropLive[id];
  });

  // ---- the captions band (#20): drag it up or down to set captions.position, a per-take profile value (feedback
  // `profile`); arrow keys nudge it. It shows where every caption's baseline will sit.
  const BAND_ID = 'profile:captions.position';
  const capBase = $derived(pack ? baselineOf(pack.captions) : BASELINE_DEFAULT);
  // the master / draft chip sits top left; a box shown there (the camera in that corner) sends it top right
  const chipMoved = $derived(activeBoxes.some((b) => { const x = live[b.id] ?? b.box; return x.x < 0.2 && x.y < 0.15; }));
  // what the band crosses at its current height (shown; the captions stage decides where cues really land)
  const crossed = $derived.by(() => (arrange ? bandCrossing(activeBoxes.map((b) => ({ ...placed(b), label: b.label })), band - capH, band).map((b) => b.label) : []));
  let stageW = $state(0);
  let stageH = $state(0);
  // the grip: about 96 x 44 px, centred on the band's middle line
  const gripLeft = $derived.by(() => {
    if (!stageW || !stageH) return 0.5;
    const mid = band - capH / 2, hh = 22 / stageH + 8 / stageH;
    return gripX(activeBoxes.map((b) => placed(b)), [mid - hh, mid + hh], (96 + 16) / stageW);
  });
  const capH = $derived(pack?.captions.find((c) => c.placement?.box)?.placement?.box?.[3] ?? 0.055);
  const bandChange = $derived(s.changes.find((c) => c.id === BAND_ID));
  let bandLive = $state<number | null>(null);
  const band = $derived(bandLive ?? (bandChange?.profile?.['captions.position'] as number | undefined) ?? capBase);
  let bandG: { y0: number; b0: number; h: number } | null = null;
  function setBaseline(v: number) {
    s.edit((fb, changes) => {
      const rest = changes.filter((c) => c.id !== BAND_ID);
      if (Math.abs(v - capBase) < 0.0005) return { fb, changes: rest };
      return { fb, changes: [...rest, { id: BAND_ID, profile: { 'captions.position': v }, stage: 'captions', label: `captions baseline to ${Math.round(v * 1000) / 10}%` }] };
    });
  }
  function bandDown(e: PointerEvent) {
    e.stopPropagation();
    e.preventDefault();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    bandG = { y0: e.clientY, b0: band, h: (e.currentTarget as HTMLElement).closest('.content')!.getBoundingClientRect().height };
  }
  function bandMove(e: PointerEvent) {
    if (!bandG) return;
    e.stopPropagation();
    bandLive = dragBaseline(bandG.b0, (e.clientY - bandG.y0) / bandG.h);
  }
  function bandUp(e: PointerEvent) {
    if (!bandG) return;
    e.stopPropagation();
    bandG = null;
    if (bandLive !== null) setBaseline(bandLive);
    bandLive = null;
  }
  function bandKey(e: KeyboardEvent) {
    const d = e.key === 'ArrowUp' ? -1 : e.key === 'ArrowDown' ? 1 : 0;
    if (!d) return;
    e.preventDefault();
    e.stopPropagation();
    setBaseline(nudgeBaseline(band, d, e.shiftKey));
  }

  // ---- a camera move's framing (#20): the move under the playhead shows its crop; drag it to move the centre,
  // pinch (or the wheel, or + / -) to change its scale; arrow keys nudge. A `move:` change with params centre / scale.
  const curMove = $derived(arrange ? (pack?.moves ?? []).find((m) => t >= m.out0 && t < m.out1) ?? null : null);
  let cropLive = $state<Record<string, Framing>>({});
  let crop = $state<{ id: string; x0: number; y0: number; f0: Framing; el: DOMRect; d0: number } | null>(null);
  const cropFingers = new Map<number, { x: number; y: number }>();
  function framingNow(m: MoveEntry): Framing {
    if (cropLive[m.id]) return cropLive[m.id];
    const p = s.changes.find((c) => c.id === m.id)?.fb?.params as { centre?: number[]; scale?: number } | undefined;
    const f = framingOf(m);
    return p ? { cx: p.centre?.[0] ?? f.cx, cy: p.centre?.[1] ?? f.cy, scale: p.scale ?? f.scale } : f;
  }
  function commitFraming(m: MoveEntry, f: Framing) {
    const o = framingOf(m);
    s.edit((fb, changes) => {
      const rest = changes.filter((c) => c.id !== m.id);
      if (Math.abs(f.cx - o.cx) < 1e-3 && Math.abs(f.cy - o.cy) < 1e-3 && Math.abs(f.scale - o.scale) < 1e-3) return { fb, changes: rest };
      const label = `${m.kind} at ${fmtTime(m.out0)} framed ${f.scale.toFixed(2)}x at ${Math.round(f.cx * 100)}%, ${Math.round(f.cy * 100)}%`;
      return { fb, changes: [...rest, { id: m.id, rev: m.rev, fb: { params: { centre: [f.cx, f.cy], scale: f.scale } }, t: m.out0, stage: 'moves', label }] };
    });
  }
  function cropDown(e: PointerEvent, m: MoveEntry) {
    e.stopPropagation();
    e.preventDefault();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    cropFingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const f0 = framingNow(m);
    const [p, q] = [...cropFingers.values()];
    const d0 = q ? Math.hypot(p.x - q.x, p.y - q.y) || 1 : 0;
    crop = { id: m.id, x0: e.clientX, y0: e.clientY, f0, el: (e.currentTarget as HTMLElement).closest('.content')!.getBoundingClientRect(), d0 };
  }
  function cropMove(e: PointerEvent) {
    if (!crop || !cropFingers.has(e.pointerId)) return;
    e.stopPropagation();
    cropFingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const [p, q] = [...cropFingers.values()];
    const f =
      q && crop.d0
        ? pinchScale(crop.f0, Math.hypot(p.x - q.x, p.y - q.y) / crop.d0)
        : dragCentre(crop.f0, (e.clientX - crop.x0) / crop.el.width, (e.clientY - crop.y0) / crop.el.height);
    cropLive = { ...cropLive, [crop.id]: f };
  }
  function cropUp(e: PointerEvent, m: MoveEntry) {
    cropFingers.delete(e.pointerId);
    if (!crop) return;
    e.stopPropagation();
    if (cropFingers.size) {
      // one finger left after a pinch: carry on dragging from here
      const [p] = [...cropFingers.values()];
      crop = { ...crop, x0: p.x, y0: p.y, f0: cropLive[m.id] ?? crop.f0, d0: 0 };
      return;
    }
    const f = cropLive[m.id];
    crop = null;
    if (f) commitFraming(m, f);
  }
  function cropKey(e: KeyboardEvent, m: MoveEntry) {
    const k = e.shiftKey ? 0.05 : 0.01;
    const f = framingNow(m);
    const next =
      { ArrowLeft: dragCentre(f, -k, 0), ArrowRight: dragCentre(f, k, 0), ArrowUp: dragCentre(f, 0, -k), ArrowDown: dragCentre(f, 0, k), '+': pinchScale(f, 1.05), '=': pinchScale(f, 1.05), '-': pinchScale(f, 1 / 1.05) }[e.key];
    if (!next) return;
    e.preventDefault();
    e.stopPropagation();
    cropLive = { ...cropLive, [m.id]: next };
    commitFraming(m, next);
  }
  let wheelT: ReturnType<typeof setTimeout> | null = null;
  function cropWheel(e: WheelEvent, m: MoveEntry) {
    e.preventDefault();
    e.stopPropagation();
    const f = pinchScale(framingNow(m), Math.exp(-e.deltaY * 0.002));
    cropLive = { ...cropLive, [m.id]: f };
    if (wheelT) clearTimeout(wheelT);
    wheelT = setTimeout(() => commitFraming(m, f), 250); // one undo step per wheel gesture
  }
  function cropZoom(m: MoveEntry, k: number) {
    const f = pinchScale(framingNow(m), k);
    cropLive = { ...cropLive, [m.id]: f };
    commitFraming(m, f);
  }

  // ---- the preview's own zoom (#20): pinch on the picture (or Ctrl + wheel, a trackpad pinch) zooms about the
  // fingers, two fingers pan, one finger pans once zoomed in. A view only: nothing is written.
  let view = $state<View>(FIT);
  const viewFingers = new Map<number, { x: number; y: number }>();
  let viewG: { v0: View; d0: number; mx: number; my: number; el: DOMRect } | null = null;
  let panned = false;
  function stageDown(e: PointerEvent) {
    if (source === 'ba') return;
    viewFingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const el = (e.currentTarget as HTMLElement).getBoundingClientRect();
    const pts = [...viewFingers.values()];
    const mx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
    const my = pts.reduce((a, p) => a + p.y, 0) / pts.length;
    const d0 = pts.length >= 2 ? Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y) || 1 : 0;
    if (pts.length >= 2 || view.z > 1) {
      (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
      viewG = { v0: view, d0, mx, my, el };
    }
    panned = false;
  }
  function stageMove(e: PointerEvent) {
    if (drag) return boxMove(e);
    if (!viewG || !viewFingers.has(e.pointerId)) return;
    viewFingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const pts = [...viewFingers.values()];
    const mx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
    const my = pts.reduce((a, p) => a + p.y, 0) / pts.length;
    const { el, v0 } = viewG;
    let v = v0;
    if (pts.length >= 2 && viewG.d0) v = zoomAt(v0, Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y) / viewG.d0, (viewG.mx - el.left) / el.width, (viewG.my - el.top) / el.height);
    v = panBy(v, (mx - viewG.mx) / el.width, (my - viewG.my) / el.height);
    if (Math.abs(mx - viewG.mx) + Math.abs(my - viewG.my) > 4 || pts.length >= 2) panned = true;
    view = v;
  }
  function stageUp(e: PointerEvent) {
    if (drag) return boxUp(e);
    viewFingers.delete(e.pointerId);
    if (!viewG) return;
    const pts = [...viewFingers.values()];
    // fewer fingers now: restart from here, so lifting one finger of a pinch does not jump
    viewG = pts.length ? { ...viewG, v0: view, d0: 0, mx: pts[0].x, my: pts[0].y } : null;
  }
  function stageWheel(e: WheelEvent) {
    if (!e.ctrlKey || source === 'ba') return; // a trackpad pinch arrives as Ctrl + wheel
    e.preventDefault();
    const el = (e.currentTarget as HTMLElement).getBoundingClientRect();
    view = zoomAt(view, Math.exp(-e.deltaY * 0.01), (e.clientX - el.left) / el.width, (e.clientY - el.top) / el.height);
  }
  const zoomBy = (k: number) => (view = zoomAt(view, k, 0.5, 0.5));
  function videoClick() {
    if (panned) return void (panned = false); // the end of a pan or a pinch is not a click
    toggle();
  }
</script>

<div class="review">
  <div class="toolbar">
    <SignoffBar take={s.take} profile={s.profile} status={signoff} onchange={(v) => (signoff = v)} />
    <div class="sp"></div>
    <Button variant="ghost" size="icon-sm" disabled={!s.canUndo} onclick={() => s.undo()} aria-label="Undo (Ctrl+Z)" title="Undo (Ctrl+Z)"><Icon name="undo" /></Button>
    <Button variant="ghost" size="icon-sm" disabled={!s.canRedo} onclick={() => s.redo()} aria-label="Redo (Ctrl+Y)" title="Redo (Ctrl+Y)"><Icon name="redo" /></Button>
    {#if app.caps.feedback && s.fbAvailable !== false}
      <Button variant="outline" size="sm" disabled={saving || !s.fb.dirty} onclick={save}>Save feedback {#if s.fb.dirty}<i class="dirty" aria-label="unsaved"></i>{/if}</Button>
      <Button variant="default" size="sm" disabled={saving} onclick={apply} title={rerunFrom ? `Apply the feedback to edits.json, then run the take again from ${rerunFrom}` : 'Apply the feedback to edits.json'}><Icon name="rerun" size={14} />{rerunFrom ? `Apply and re-run from ${rerunFrom}` : 'Apply'}</Button>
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
          <div class="stage" bind:clientWidth={stageW} bind:clientHeight={stageH} class:arranging={arrange} class:zoomed={view.z > 1} onpointerdown={stageDown} onpointermove={stageMove} onpointerup={stageUp} onpointercancel={stageUp} onwheel={stageWheel}>
            {#if source === 'ba'}
              <BeforeAfter take={s.take} profile={s.profile} stage={baStage} at={t} onstage={(n) => (baStage = n)} />
            {:else}
            <div class="content" style="transform: translate({view.x * 100}%, {view.y * 100}%) scale({view.z})">
              <!-- svelte-ignore a11y_media_has_caption -->
              <video
                bind:this={video}
                {src}
                preload="auto"
                playsinline
                ontimeupdate={ontime}
                onplay={() => (playing = true)}
                onpause={() => (playing = false)}
                onclick={videoClick}
              ></video>
              {#if curMove}
                {@const f = framingNow(curMove)}
                {@const r = cropRect(f)}
                {@const m = curMove}
                <!-- the move's crop: what the frame will show; the rest is dimmed -->
                <div class="crop" class:moved={s.changes.some((c) => c.id === m.id)} class:held={crop?.id === m.id} style="left:{r.x * 100}%;top:{r.y * 100}%;width:{r.w * 100}%;height:{r.h * 100}%">
                  <span>{m.kind} · {f.scale.toFixed(2)}x</span>
                  <button
                    class="grab"
                    aria-label="Frame the {m.kind} at {fmtTime(m.out0)}: {f.scale.toFixed(2)}x at {Math.round(f.cx * 100)}%, {Math.round(f.cy * 100)}%; drag or arrow keys to move, pinch, wheel or + and - to zoom"
                    onpointerdown={(e) => cropDown(e, m)}
                    onpointermove={cropMove}
                    onpointerup={(e) => cropUp(e, m)}
                    onpointercancel={(e) => cropUp(e, m)}
                    onkeydown={(e) => cropKey(e, m)}
                    onwheel={(e) => cropWheel(e, m)}
                  ></button>
                  <div class="zoomer">
                    <Button variant="outline" size="icon-sm" aria-label="Zoom the {m.kind} out" onclick={() => cropZoom(m, 1 / 1.1)} onpointerdown={(e) => e.stopPropagation()}>−</Button>
                    <Button variant="outline" size="icon-sm" aria-label="Zoom the {m.kind} in" onclick={() => cropZoom(m, 1.1)} onpointerdown={(e) => e.stopPropagation()}>+</Button>
                  </div>
                </div>
              {/if}
              {#if arrange && pack?.captions.length}
                <!-- the captions band: where every caption's last line sits (captions.position) -->
                <div class="band" class:moved={!!bandChange} class:held={bandLive !== null} class:clash={crossed.length > 0} style="top:{(band - capH) * 100}%;height:{capH * 100}%">
                  <!-- the grip is a pill in the widest free span of its row, clear of the lower third and the camera -->
                  <button
                    class="pill"
                    style="left:{gripLeft * 100}%"
                    aria-label="Captions baseline: {Math.round(band * 1000) / 10}% of the height{crossed.length ? `, crosses the ${crossed.join(' and the ')}` : ''}; drag up or down, or arrow keys"
                    onpointerdown={bandDown}
                    onpointermove={bandMove}
                    onpointerup={bandUp}
                    onpointercancel={bandUp}
                    onkeydown={bandKey}
                  ><Icon name={crossed.length ? 'warn' : 'updown'} size={14} />{Math.round(band * 1000) / 10}%</button>
                  {#if crossed.length}<span class="crossing">crosses the {crossed.join(' and the ')}</span>{/if}
                </div>
              {/if}
              {#if dragging?.ar}
                <!-- where it can land: every place for a graphic, the corners for the camera -->
                {#each dragging.ar.places as p (p)}
                  {@const g = placeBox(live[dragging.id] ?? dragging.box, p, marginFor(dragging.ar))}
                  <i class="slot" class:hit={placeOf(dragging) === p} style="left:{g.x * 100}%;top:{g.y * 100}%;width:{g.w * 100}%;height:{g.h * 100}%" aria-hidden="true"></i>
                {/each}
              {/if}
              {#each activeBoxes as b (b.id)}
                {@const bx = live[b.id] ?? b.box}
                <div class="box" class:edit={arrange} class:graphic={b.ar?.kind === 'graphic'} class:held={drag?.id === b.id} class:moved={s.changes.some((c) => c.id === b.id)} style="left:{bx.x * 100}%;top:{bx.y * 100}%;width:{bx.w * 100}%;height:{bx.h * 100}%">
                  <span>{b.label}{#if arrange && b.ar}{' · '}{placeLabel(placeOf(b) ?? '')}{/if}</span>
                  {#if arrange && b.ar}
                    <button class="move" aria-label="Place {b.label}: {placeLabel(placeOf(b) ?? '')}; drag, or arrow keys" onpointerdown={(e) => boxDown(e, b, 'move')} onkeydown={(e) => boxKey(e, b)}></button>
                    {#if b.ar.kind === 'camera'}
                      <!-- the grip sits at the camera's inner corner, outside its box, so it never covers the move target -->
                      <button class="size" class:l={placeOf(b)?.endsWith('right')} class:b={placeOf(b)?.startsWith('top')} aria-label="Resize {b.label}" onpointerdown={(e) => boxDown(e, b, 'size')}><i></i></button>
                    {/if}
                  {/if}
                </div>
              {/each}
            </div>
            {/if}
            {#if source !== 'ba'}<span class="srcchip chip" class:right={chipMoved}>{source === 'draft' && draftOk ? 'draft' : 'master'}</span>{/if}
          </div>
          <div class="ctrl">
            <Button variant="default" size="icon" class="play rounded-xl" onclick={toggle} aria-label={playing ? 'Pause' : 'Play'} disabled={source === 'ba'}><Icon name={playing ? 'pause' : 'play'} /></Button>
            <span class="tc mono num">{fmtTime(t + off, true)} <span>/ {fmtTime(duration + off, true)}</span></span>
            <Button size="sm" variant={arrange ? 'secondary' : 'ghost'} aria-pressed={arrange} onclick={() => (arrange = !arrange)} disabled={!(boxes.some((b) => b.ar) || pack?.captions.length || pack?.moves?.length) || source === 'ba'} title="Drag graphics, the camera, the captions band and a camera move's crop">Arrange</Button>
            <Button size="sm" variant={editCuts ? 'secondary' : 'ghost'} aria-pressed={editCuts} onclick={() => (editCuts = !editCuts)}>Edit cuts</Button>
            <div class="sp"></div>
            <div class="zoom" role="group" aria-label="Picture zoom">
              <Button variant="ghost" size="icon-sm" onclick={() => zoomBy(0.8)} disabled={view.z <= 1 || source === 'ba'} aria-label="Zoom out (-)" title="Zoom out (-)">−</Button>
              <Button variant="ghost" size="sm" class="zlabel mono num" onclick={() => (view = FIT)} disabled={source === 'ba'} aria-label="Fit the picture (0); zoom {Math.round(view.z * 100)}%" title="Fit (0); pinch or Ctrl + wheel to zoom">{Math.round(view.z * 100)}%</Button>
              <Button variant="ghost" size="icon-sm" onclick={() => zoomBy(1.25)} disabled={view.z >= 4 || source === 'ba'} aria-label="Zoom in (+)" title="Zoom in (+)">+</Button>
            </div>
            {#if source === 'ba'}
              <select bind:value={baStage} aria-label="Stage to compare">
                <option value="skin">skin</option><option value="bokeh">bokeh</option><option value="render">render</option>
              </select>
            {/if}
            <Tabs.Root value={source} onValueChange={(v) => (source = v as typeof source)}>
              <Tabs.List aria-label="Picture" class="h-8">
                <Tabs.Trigger value="draft" disabled={!draftOk} title={app.caps.draft ? (draftOk ? 'The draft render' : 'No draft yet') : 'Draft renders: coming soon (R1)'}>Draft{#if !app.caps.draft}<small class="soon">soon</small>{/if}</Tabs.Trigger>
                <Tabs.Trigger value="master">Master</Tabs.Trigger>
                <Tabs.Trigger value="ba">Before / after</Tabs.Trigger>
              </Tabs.List>
            </Tabs.Root>
          </div>
        </div>

        <form class="note panel" onsubmit={(e) => (e.preventDefault(), note())}>
          <Icon name="note" />
          <span class="at mono num">{fmtTime(t, true)}</span>
          <input bind:this={noteBox} bind:value={noteText} placeholder="Note at the playhead…" aria-label="Note at the playhead" />
          <span class="kbd">N</span>
          <Button type="submit" variant="outline" size="sm" disabled={!noteText.trim()}>Add</Button>
        </form>
        {#if s.fb.notes.length}
          <ul class="notes">
            {#each s.fb.notes as n, i (i)}
              <li><button class="at mono num" onclick={() => seek(n.t)}>{fmtTime(n.t, true)}</button><span>{n.text}</span><Button variant="ghost" size="icon-sm" aria-label="Remove note" onclick={() => s.edit((fb, ch) => ({ fb: removeNote(fb, i), changes: ch }))}><Icon name="x" size={12} /></Button></li>
            {/each}
          </ul>
        {/if}
        <ShapePanel {s} current={curD} {fps} ondraft={() => { draftOk = true; draftN++; source = 'draft'; }} />
        {#if mobile.current}
          <Button class="decision-trigger" variant="outline" onclick={() => (decisionsOpen = true)}><Icon name="sliders" />Decisions <span class="num">{list.length}</span></Button>
        {/if}
      </div>

      {#if !mobile.current}<DecisionList {list} current={cur} fb={s.fb} bind:kinds onseek={(d) => seek(d.t0 + 0.001)} {onvote} />{/if}
    </div>
  {/if}

  <Timeline
    {duration}
    bind:time={t}
    peaks={s.peaks}
    waveState={s.peaksState}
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

{#if mobile.current}
  <MobileSheet bind:open={decisionsOpen} title="Decisions" description="Review, approve or reject each editing choice">
    <DecisionList {list} current={cur} fb={s.fb} bind:kinds onseek={(d) => { seek(d.t0 + 0.001); decisionsOpen = false; }} {onvote} />
  </MobileSheet>
{/if}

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
  .stage { position: relative; flex: 1 1 0; min-height: 0; aspect-ratio: 16 / 9; max-width: 100%; margin: 0 auto; border-radius: var(--r-lg); overflow: hidden; background: #000000; }
  .stage :global(.ba) { margin: 0; height: 100%; }
  .stage :global(.ba .stack) { height: 100%; }
  video { width: 100%; height: 100%; display: block; object-fit: contain; outline: none; cursor: pointer; }
  .srcchip.right { left: auto; right: 10px; }
  .srcchip { position: absolute; left: 10px; top: 10px; background: rgba(0, 0, 0, 0.72); color: var(--c-text); border-color: rgba(255, 255, 255, 0.1); pointer-events: none; }
  .box { position: absolute; border: 1.5px dashed color-mix(in srgb, var(--c-derived) 85%, white); border-radius: 6px; pointer-events: none; }
  .box span { position: absolute; top: 4px; left: 4px; max-width: calc(100% - 8px); overflow: hidden; text-overflow: ellipsis; font-size: var(--fs-xs); background: var(--c-derived); color: var(--c-bg); padding: 1px 6px; border-radius: 4px; font-weight: 600; pointer-events: none; white-space: nowrap; }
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
  .box .size.b { top: auto; bottom: -52px; }
  /* the grip reads as the box's own corner pulled outward: a bracket in the 8 px gap's corner nearest the box */
  .box .size { align-items: end; justify-items: start; }
  .box .size.l { justify-items: end; }
  .box .size.b { align-items: start; }
  .box .size i { width: 18px; height: 18px; border: 0 solid var(--c-derived); border-top-width: 4px; border-right-width: 4px; border-radius: 0 6px 0 0; filter: drop-shadow(0 0 1px var(--c-bg)); }
  .box .size.l i { border-right-width: 0; border-left-width: 4px; border-radius: 6px 0 0 0; }
  .box .size.b i { border-top-width: 0; border-bottom-width: 4px; border-radius: 0 0 6px 0; }
  .box .size.l.b i { border-radius: 0 0 0 6px; }
  .stage { touch-action: none; }
  .content { position: absolute; inset: 0; transform-origin: 0 0; }
  .stage.zoomed video { cursor: grab; }
  .band { position: absolute; left: 4%; right: 4%; border: 1.5px dashed color-mix(in srgb, var(--c-words) 80%, white); border-radius: 6px; background: color-mix(in srgb, var(--c-words) 10%, transparent); pointer-events: none; }
  .band .pill { position: absolute; top: 50%; min-width: 96px; justify-content: center; transform: translate(-50%, -50%); pointer-events: auto; display: inline-flex; align-items: center; gap: 6px; min-height: 44px; padding: 0 14px; border-radius: var(--r-pill); border: none; background: var(--c-words); color: var(--c-bg); font: 600 var(--fs-xs) / 1 inherit; white-space: nowrap; cursor: ns-resize; touch-action: none; box-shadow: var(--e-2); }
  .crop span { position: absolute; top: 4px; left: 4px; font-size: var(--fs-xs); padding: 1px 6px; border-radius: 4px; font-weight: 600; color: var(--c-bg); pointer-events: none; white-space: nowrap; }
  .crop .grab { position: absolute; inset: 0; width: 100%; height: 100%; background: none; border: none; touch-action: none; }
  .band.moved, .band.held { border-style: solid; border-color: var(--c-accent); }
  .band.clash { border-color: var(--c-warn); background: color-mix(in srgb, var(--c-warn) 14%, transparent); }
  .band.clash .pill { background: var(--c-warn); }
  .band .crossing { position: absolute; right: 0; bottom: calc(100% + 4px); font: 600 var(--fs-xs) / 1.2 inherit; color: var(--c-bg); background: var(--c-warn); padding: 2px 8px; border-radius: 4px; white-space: nowrap; pointer-events: none; }
  .band.moved .pill, .crop.moved span { background: var(--c-accent); }
  .crop { position: absolute; border: 2px solid color-mix(in srgb, var(--c-picture) 85%, white); border-radius: 4px; box-shadow: 0 0 0 200vmax rgba(0, 0, 0, 0.5); }
  .crop span { background: var(--c-picture); }
  .crop .grab { cursor: move; }
  .crop.held .grab { cursor: grabbing; }
  .crop.moved { border-color: var(--c-accent); }
  .zoomer { position: absolute; right: 6px; top: 6px; display: flex; gap: 8px; }
  .zoomer :global([data-slot='button']) { min-width: 32px; min-height: 32px; font-size: 18px; line-height: 1; background: rgba(0, 0, 0, 0.72); color: #fafafa; }
  .zoom { display: flex; align-items: center; gap: 8px; }
  :global(.zlabel) { min-width: 56px; justify-content: center; }
  .slot { position: absolute; border: 1.5px dashed rgba(255, 255, 255, 0.28); border-radius: 6px; pointer-events: none; }
  .slot.hit { border: 2px solid var(--c-accent); background: color-mix(in srgb, var(--c-accent) 22%, transparent); }
  .ctrl { display: flex; align-items: center; gap: 10px; padding: 10px 4px 0; }
  .tc { font-size: var(--fs-md); }
  .tc span { color: var(--c-faint); }
  .soon { font-size: 10px; color: var(--c-faint); }
  select { background: var(--c-raised); color: var(--c-text); border: 1px solid var(--c-line); border-radius: var(--r-sm); padding: 5px 8px; font: inherit; }
  .note { display: flex; align-items: center; gap: 10px; padding: 8px 10px 8px 14px; color: var(--c-muted); }
  .note input { flex: 1; min-height: 34px; background: transparent; border: none; color: var(--c-text); font: inherit; }
  .note input:focus { outline: none; }
  .note:focus-within { border-color: color-mix(in srgb, var(--c-accent) 50%, var(--c-line)); }
  .at { color: var(--c-words); background: color-mix(in srgb, var(--c-words) 14%, transparent); padding: 2px 7px; border-radius: 6px; font-size: var(--fs-sm); border: none; cursor: pointer; }
  .notes { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 4px; }
  .notes li { display: flex; align-items: center; gap: 10px; padding: 4px 8px; border-radius: var(--r-md); background: var(--c-surface); border: 1px solid var(--c-line); font-size: var(--fs-sm); }
  .notes li span { flex: 1; }
  :global(.decision-trigger) { width: 100%; min-height: 48px; }
  @media (pointer: coarse) {
    .note input { min-height: 44px; }
    .zoomer :global([data-slot='button']) { min-width: 44px; min-height: 44px; }
    /* A short lower-third box cannot hold its 44 px target clear of the captions grip. */
    .box.graphic .move { top: auto; bottom: calc(100% + 8px); width: 44px; height: 44px; transform: none; }
  }
  @media (max-width: 1099px) {
    .review { height: auto; grid-template-rows: auto auto auto; }
    .toolbar { flex-wrap: wrap; }
    .grid { grid-template-columns: minmax(0, 1fr); }
    .left { overflow: visible; }
    .left > .player { min-height: 0; }
    .stage { width: 100%; flex: none; }
  }
  @media (max-width: 600px) {
    .review { gap: 10px; }
    .toolbar { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .toolbar > :global(:first-child) { grid-column: 1 / -1; }
    .toolbar > .sp { display: none; }
    .toolbar > :global([data-slot='button']) { width: 100%; }
    .ctrl { flex-wrap: wrap; gap: 6px; }
    .ctrl > .sp { display: none; }
    .zoom { margin-left: auto; }
    .note { flex-wrap: wrap; padding: 8px; }
    .note input { min-width: 160px; }
    .player { padding: 6px; }
  }
</style>
