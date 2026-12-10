<script lang="ts">
  import { Slider } from '$lib/components/ui/slider';
  import { Button } from '$lib/components/ui/button';
  import { app } from '../lib/app.svelte';
  import type { Session } from '../lib/session.svelte';
  import type { Decision } from '../lib/reviewModel';
  import { fmtTime } from '../lib/runModel';
  import Icon from './Icon.svelte';

  // Shaping the video alongside the agent: a direction in plain words, live look sliders and caption timing.
  // Each control maps to the CLI: sliders are `--set` overrides for a draft run (R1), caption nudges and
  // directions are feedback entries (R3). Missing capabilities show as "coming soon", never as a dead button.
  let { s, current, fps, ondraft }: { s: Session; current: Decision | null; fps: number; ondraft?: () => void } = $props();

  let direction = $state('');
  let blur = $state(0.8);
  let skin = $state(0.5);
  let previewing = $state(false);
  let lookOpen = $state(false); // the look sliders live in a drawer so the player keeps its height at 1080p

  function propose() {
    const text = direction.trim();
    if (!text) return;
    if (!app.caps.feedback) {
      app.toast('info', 'Directions in plain words reach the agent with the feedback step (R3); kept as a note for now.');
    }
    s.edit((fb, changes) => ({ fb, changes: [...changes, { id: `direction:${Date.now().toString(36)}`, value: { direction: text }, label: `direction: ${text}` }] }));
    direction = '';
  }
  function nudge(d: Decision, frames: number) {
    const dt = frames / (fps || 30);
    s.edit((fb, changes) => {
      const prev = changes.find((c) => c.id === d.id);
      const shift = ((prev?.value as { shift?: number } | undefined)?.shift ?? 0) + dt;
      return {
        fb,
        changes: [...changes.filter((c) => c.id !== d.id), { id: d.id, rev: d.rev, value: { shift: Math.round(shift * 1000) / 1000 }, t: d.t0, stage: 'captions', label: `move caption ${shift >= 0 ? '+' : ''}${shift.toFixed(2)} s` }],
      };
    });
  }
  async function previewLook() {
    if (!app.caps.draft) return app.toast('info', 'Live look previews need draft renders (R1), coming soon.');
    previewing = true;
    try {
      // A draft run streams no events (R1): poll the run, then reload the draft proxy.
      const run = await app.client.run(s.take, { profile: s.profile, tier: 'draft', height: 480, set: [`bokeh.strength=${blur}`, `skin.strength=${skin}`] });
      app.toast('info', 'Rendering a draft with the new look');
      let r = run;
      while (r.state === 'running' || r.state === 'paused') {
        await new Promise((ok) => setTimeout(ok, 1500));
        r = await app.client.runInfo(run.run_id);
      }
      if (r.state === 'done') {
        app.toast('ok', 'Draft ready');
        ondraft?.();
      } else app.toast('error', `The draft run ${r.state}${r.stderr_tail ? `: ${r.stderr_tail.split('\n').filter(Boolean).pop()}` : ''}`);
    } catch (e) {
      app.error(e, 'Could not start the draft');
    } finally {
      previewing = false;
    }
  }
</script>

<section class="shape panel" aria-label="Shape the video">
  <form class="dir" onsubmit={(e) => (e.preventDefault(), propose())}>
    <Icon name="spark" />
    <input bind:value={direction} placeholder="Tell the agent: “tighter cut in the intro”, “less blur”…" aria-label="Direction for the agent" />
    <Button type="submit" variant="default" size="sm" disabled={!direction.trim()}><Icon name="send" size={14} />Propose</Button>
    <Button type="button" variant="ghost" size="sm" aria-expanded={lookOpen} aria-controls="look-drawer" onclick={() => (lookOpen = !lookOpen)}>Look<Icon name={lookOpen ? 'up' : 'down'} size={12} /></Button>
  </form>

  {#if s.changes.length}
    <div class="proposed">
      <span class="label">Proposed edits · applied when you save and apply feedback</span>
      <ul>
        {#each s.changes as c (c.id)}<li><span>{c.label}</span><Button variant="ghost" size="icon-sm" aria-label="Drop {c.label}" onclick={() => s.edit((fb, ch) => ({ fb, changes: ch.filter((x) => x.id !== c.id) }))}><Icon name="x" size={12} /></Button></li>{/each}
      </ul>
    </div>
  {/if}

  {#if lookOpen}
  <div class="row enter" id="look-drawer">
    <div class="slider">
      <span id="lbl-blur">Background blur <b class="num">{blur.toFixed(2)}</b></span>
      <Slider type="single" bind:value={blur} min={0} max={1.5} step={0.05} aria-labelledby="lbl-blur" thumbLabel="Background blur" />
    </div>
    <div class="slider">
      <span id="lbl-skin">Skin evening <b class="num">{skin.toFixed(2)}</b></span>
      <Slider type="single" bind:value={skin} min={0} max={0.8} step={0.05} aria-labelledby="lbl-skin" thumbLabel="Skin evening" />
    </div>
    <Button variant="outline" size="sm" disabled={previewing} onclick={previewLook} title={app.caps.draft ? 'Render a draft with these values' : 'Coming soon: needs draft renders (R1)'}>
      Preview draft{#if !app.caps.draft}<span class="soon">soon</span>{/if}
    </Button>
  </div>
  {/if}

  {#if current?.kind === 'caption'}
    <div class="row nudge">
      <span>Caption at <span class="mono num">{fmtTime(current.t0, true)}</span></span>
      <Button variant="outline" size="sm" onclick={() => nudge(current, -1)} aria-label="Caption one frame earlier">&minus;1 frame</Button>
      <Button variant="outline" size="sm" onclick={() => nudge(current, 1)} aria-label="Caption one frame later">+1 frame</Button>
    </div>
  {/if}
</section>

<style>
  .shape { padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; }
  .dir { display: flex; align-items: center; gap: 10px; color: var(--c-accent); }
  .dir input { flex: 1; min-height: 36px; border-radius: var(--r-md); border: 1px solid var(--c-line); background: var(--c-raised); color: var(--c-text); padding: 0 12px; font: inherit; }
  .dir input::placeholder { color: var(--c-faint); }
  .row { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
  .slider { display: flex; flex-direction: column; gap: 2px; min-width: 200px; flex: 1; font-size: var(--fs-sm); color: var(--c-muted); }
  .slider b { color: var(--c-text); font-weight: 600; }
  .soon { margin-left: 6px; font-size: var(--fs-xs); color: var(--c-warn); }
  .proposed ul { list-style: none; margin: 6px 0 0; padding: 0; display: flex; flex-wrap: wrap; gap: 8px; }
  .proposed li { display: inline-flex; align-items: center; gap: 4px; padding-left: 10px; border-radius: var(--r-pill); background: var(--c-accent-soft); font-size: var(--fs-sm); }
  .nudge { font-size: var(--fs-sm); color: var(--c-muted); gap: 8px; }
  @media (pointer: coarse) {
    .dir input { min-height: 44px; }
  }
</style>
