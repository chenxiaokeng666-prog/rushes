<script lang="ts">
  // New project: name it (a take folder under the serve root), add footage (upload, or copy files into the folder
  // shown; files are picked up as they arrive), pick a profile (or build one), then start the run.
  import { onMount, tick } from 'svelte';
  import { app } from '../lib/app.svelte';
  import { ApiError } from '../lib/api';
  import type { ProfileQuestion, ProfileRow, TakeFile } from '../lib/types';
  import { fmtBytes, suggestTakeName, takeNameProblem } from '../lib/home';
  import { Button } from '$lib/components/ui/button';
  import { Input } from '$lib/components/ui/input';
  import { Label } from '$lib/components/ui/label';
  import { Progress } from '$lib/components/ui/progress';
  import * as Select from '$lib/components/ui/select';
  import { RadioGroup } from 'bits-ui';
  import Icon from '../components/Icon.svelte';
  import AppHeader from '../components/AppHeader.svelte';

  let { take = null }: { take?: string | null } = $props();

  type Step = 'name' | 'footage' | 'profile' | 'start';
  const STEPS: { id: Step; label: string }[] = [
    { id: 'name', label: 'Name' },
    { id: 'footage', label: 'Footage' },
    { id: 'profile', label: 'Profile' },
    { id: 'start', label: 'Start' },
  ];
  // svelte-ignore state_referenced_locally
  let step = $state<Step>(take ? 'footage' : 'name');
  // svelte-ignore state_referenced_locally
  let name = $state(take ?? '');
  let touched = $state(false);
  let creating = $state(false);
  let exists = $state(false);
  let folder = $state('');
  let files = $state<TakeFile[]>([]);
  let other = $state(0);
  let growing = $state<Set<string>>(new Set());
  let loadedFiles = $state(false);
  let profiles = $state<ProfileRow[] | null>(null);
  let profile = $state('talking-head');
  let startingRun = $state(false);
  let copied = $state(false);
  let nameInput = $state<HTMLInputElement | null>(null);

  interface Upload {
    name: string;
    size: number;
    sent: number;
    state: 'waiting' | 'sending' | 'done' | 'failed';
    error?: string;
  }
  let uploads = $state<Upload[]>([]);
  const problem = $derived(takeNameProblem(name.trim()));
  const idx = $derived(STEPS.findIndex((s) => s.id === step));
  // Screen readers: one short status line for step changes and finished uploads (never per-percent progress), and
  // focus moves to the new step's heading so keyboard users land on it.
  let announce = $state('');
  let firstStep = true;
  $effect(() => {
    const s = step;
    if (firstStep) {
      firstStep = false;
      return;
    }
    const i = STEPS.findIndex((x) => x.id === s);
    announce = `Step ${i + 1} of ${STEPS.length}: ${STEPS[i].label}`;
    void tick().then(() => document.getElementById(`h-${s}`)?.focus());
  });
  const ready = $derived(files.length > 0 && growing.size === 0 && uploads.every((u) => u.state !== 'sending'));

  // ---- step 1: the folder
  async function create(existOk = false) {
    touched = true;
    if (problem) return;
    creating = true;
    try {
      const r = await app.client.newTake(name.trim(), existOk);
      exists = false;
      folder = r.path;
      app.go({ view: 'new', take: r.take });
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) exists = true;
      else app.error(e, 'Could not create the project folder');
    } finally {
      creating = false;
    }
  }

  // ---- step 2: footage. Poll the folder: files copied in by hand show up, and one still growing is "copying".
  // A file is ready once two polls in a row see the same size and time (or we uploaded it ourselves): a file copied in
  // by hand is never offered while it may still be partial.
  let last = new Map<string, string>();
  async function poll() {
    if (!take) return;
    try {
      const r = await app.client.files(take);
      folder = r.path;
      other = r.other;
      const g = new Set<string>();
      const sig = (f: TakeFile) => `${f.size}:${f.mtime}`;
      const ours = new Set(uploads.filter((u) => u.state === 'done').map((u) => u.name));
      for (const f of r.files) if (!ours.has(f.name) && last.get(f.name) !== sig(f)) g.add(f.name);
      last = new Map(r.files.map((f) => [f.name, sig(f)]));
      growing = g;
      files = r.files;
      if (!loadedFiles && r.files.length && step === 'footage' && !uploads.length) step = 'profile';
      loadedFiles = true;
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) {
        app.error(e, `No project called ${take}`);
        app.go({ view: 'new', take: null });
      }
    }
  }
  onMount(() => {
    if (!take) {
      if (!name) name = suggestTakeName();
      queueMicrotask(() => nameInput?.select());
      return;
    }
    // The next poll is scheduled only after this one answers, so answers never arrive out of order.
    let t: ReturnType<typeof setTimeout> | undefined;
    let stopped = false;
    const loop = async () => {
      await poll();
      if (!stopped) t = setTimeout(loop, 2000);
    };
    void loop();
    return () => {
      stopped = true;
      clearTimeout(t);
    };
  });

  let dragging = $state(false);
  let fileInput = $state<HTMLInputElement | null>(null);
  const MEDIA = /\.(mp4|mov|mkv|webm|m4v|avi|mts|wav|flac|m4a|mp3|aac|ogg|opus)$/i;

  async function send(list: FileList | File[]) {
    if (!take) return;
    const add = [...list];
    for (const f of add) {
      if (!MEDIA.test(f.name)) {
        app.toast('error', `${f.name} is not a video or audio file`, 'add .mp4, .mov, .mkv, .webm, .wav, .m4a ... files');
        continue;
      }
      uploads = [...uploads, { name: f.name, size: f.size, sent: 0, state: 'waiting' }];
    }
    // one at a time: the server takes two at most, and one keeps the disk writing in order
    for (const f of add) {
      const u = uploads.find((x) => x.name === f.name && x.state === 'waiting');
      if (!u) continue;
      u.state = 'sending';
      try {
        await app.client.upload(take, f, (sent) => (u.sent = sent));
        u.sent = u.size;
        u.state = 'done';
        announce = `${u.name} uploaded`;
      } catch (e) {
        u.state = 'failed';
        announce = `${u.name} did not upload`;
        u.error = e instanceof ApiError ? e.message : String(e);
      }
      void poll();
    }
  }
  function drop(e: DragEvent) {
    e.preventDefault();
    dragging = false;
    if (e.dataTransfer?.files?.length) void send(e.dataTransfer.files);
  }
  async function copyPath() {
    try {
      await navigator.clipboard.writeText(folder);
      copied = true;
      setTimeout(() => (copied = false), 1600);
    } catch {
      // no clipboard (plain http on another machine): select the path so Ctrl+C copies it
      const el = document.getElementById('folder-path');
      if (el) getSelection()?.selectAllChildren(el);
      app.toast('info', 'Path selected: press Ctrl+C (or Cmd+C) to copy it');
    }
  }
  async function openFolder() {
    if (!take) return;
    try {
      await app.client.openFolder(take, 'talking-head', 'take');
    } catch (e) {
      app.error(e, 'Could not open the folder');
    }
  }

  // ---- step 3: profile
  $effect(() => {
    if (step !== 'profile' || profiles) return;
    app.client
      .profiles()
      .then((p) => (profiles = p))
      .catch(() => (profiles = [{ name: 'talking-head', description: 'A person talking to the camera' }]));
  });
  let building = $state(false);
  let questions = $state<ProfileQuestion[] | null>(null);
  let answers = $state<Record<string, unknown>>({});
  let draft = $state<{ toml: string | null; errors: string[] } | null>(null);
  let saving = $state(false);
  const MAIN_Q = ['name', 'base_profile', 'description', 'caption_style', 'caption_position', 'pacing'];
  async function build() {
    building = true;
    if (!questions) {
      try {
        questions = await app.client.profileQuestions();
        answers = Object.fromEntries(questions.map((q) => [q.id, q.default]));
      } catch (e) {
        app.error(e, 'Could not load the profile questions');
        building = false;
      }
    }
  }
  async function preview() {
    try {
      draft = await app.client.profileDraft($state.snapshot(answers));
    } catch (e) {
      app.error(e, 'Could not preview the profile');
    }
  }
  async function saveProfile(overwrite = false) {
    saving = true;
    try {
      const r = await app.client.profileSave($state.snapshot(answers), overwrite);
      profiles = [...(profiles ?? []).filter((p) => p.name !== r.name), { name: r.name, description: String(answers.description ?? '') || 'Your profile' }];
      profile = r.name;
      building = false;
      draft = null;
      app.toast('ok', `Saved profile ${r.name}`);
    } catch (e) {
      if (e instanceof ApiError && e.status === 409 && confirm(`${e.message}. Replace it?`)) return saveProfile(true);
      app.error(e, 'Could not save the profile');
    } finally {
      saving = false;
    }
  }

  // ---- step 4
  async function startRun() {
    if (!take) return;
    startingRun = true;
    try {
      await app.client.run(take, { profile });
      app.go({ view: 'run', take, profile });
    } catch (e) {
      app.error(e, `Could not start ${take}`);
    } finally {
      startingRun = false;
    }
  }
  const DESCRIBE: Record<string, string> = {
    'talking-head': 'One person to camera: tight cuts, clean sound, captions.',
    'screen-tutorial': 'A screen recording with your voice, and your camera in a corner.',
    'podcast-2cam': 'Two people, two cameras: switches to whoever speaks.',
    vlog: 'Handheld and on the move: keeps the energy, trims the waits.',
    gameplay: 'Game capture with commentary.',
    'short-vertical': 'A vertical short for phones.',
  };
  const shown = $derived((profiles ?? []).filter((p) => p.name !== 'base'));
</script>

<AppHeader current="new" />

<main class="np">
  <p class="sr-only" role="status">{announce}</p>
  <div class="wrap">
    <div class="top">
      <Button variant="ghost" size="sm" href="#/" class="-ml-2 text-muted-foreground"><Icon name="back" size={15} />All projects</Button>
      <h1>New project{#if take}<span class="tk">{take}</span>{/if}</h1>
    </div>

    <ol class="stepper" aria-label="Steps">
      {#each STEPS as s, i (s.id)}
        <li class:done={i < idx} class:now={i === idx} aria-current={i === idx ? 'step' : undefined}>
          <span class="dot num" aria-hidden="true">{#if i < idx}<Icon name="check" size={13} />{:else}{i + 1}{/if}</span>
          <span class="lab">{s.label}</span>
        </li>
      {/each}
    </ol>

    {#if step === 'name'}
      <section class="panel step enter" aria-labelledby="h-name">
        <h2 id="h-name" tabindex="-1">Name your project</h2>
        <p class="help">Rushes makes a folder with this name for the footage and everything the edit produces.</p>
        <form class="row" onsubmit={(e) => (e.preventDefault(), create())}>
          <div class="field">
            <Label for="take-name">Project name</Label>
            <Input id="take-name" bind:ref={nameInput} bind:value={name} autocomplete="off" spellcheck={false} maxlength={128} aria-invalid={touched && !!problem} aria-describedby="name-msg" oninput={() => (exists = false)} />
            <p id="name-msg" class="msg" class:bad={touched && !!problem} aria-live="polite">
              {#if touched && problem}{problem}{:else}Letters, digits, spaces, dots, dashes and underscores.{/if}
            </p>
          </div>
          <Button type="submit" disabled={creating} class="self-start mt-[22px]">Create folder<Icon name="arrow-right" size={15} /></Button>
        </form>
        {#if exists}
          <div class="exists" role="alert">
            <Icon name="folder" size={16} />
            <p>A folder called <b>{name.trim()}</b> already exists.</p>
            <Button size="sm" variant="outline" onclick={() => create(true)}>Use it</Button>
          </div>
        {/if}
      </section>
    {:else if step === 'footage'}
      <section class="panel step enter" aria-labelledby="h-footage">
        <h2 id="h-footage" tabindex="-1">Add footage</h2>
        <p class="help">One recording, or the files of one take: camera, screen and audio are matched up for you.</p>

        <div class="two" class:single={!app.caps.upload}>
          {#if app.caps.upload}
            <div
              class="drop"
              class:over={dragging}
              role="group"
              aria-label="Upload footage"
              ondragover={(e) => (e.preventDefault(), (dragging = true))}
              ondragleave={() => (dragging = false)}
              ondrop={drop}
            >
              <span class="ic" aria-hidden="true"><Icon name="upload" size={20} /></span>
              <p class="t">Drop video or audio files here</p>
              <p class="s">or</p>
              <Button variant="outline" onclick={() => fileInput?.click()}>Choose files</Button>
              <input bind:this={fileInput} type="file" multiple accept="video/*,audio/*,.mkv,.mts" class="sr-only" tabindex="-1" aria-hidden="true" onchange={(e) => { const f = (e.currentTarget as HTMLInputElement).files; if (f?.length) void send(f); }} />
            </div>
          {/if}
          <div class="copy">
            <p class="t">{app.caps.upload ? 'Or copy files into this folder' : 'Copy your files into this folder'}</p>
            <div class="path">
              <code id="folder-path" class="mono" title={folder}>{folder || '…'}</code>
              <Button size="sm" variant="outline" disabled={!folder} onclick={copyPath} aria-label="Copy the folder path">
                <Icon name={copied ? 'check' : 'copy'} size={14} />{copied ? 'Copied' : 'Copy path'}
              </Button>
            </div>
            {#if app.caps.open_folder}
              <Button size="sm" variant="ghost" class="self-start -ml-2" onclick={openFolder}><Icon name="folder" size={14} />Open the folder</Button>
            {/if}
            <p class="s">New files appear below as they arrive. Large copies show as copying until they finish.</p>
          </div>
        </div>

        <div class="files">
          <h3>In this project</h3>
          {#if uploads.some((u) => u.state !== 'done')}
            <ul>
              {#each uploads.filter((u) => u.state !== 'done') as u (u.name)}
                <li>
                  <Icon name="upload" size={15} />
                  <span class="nm">{u.name}</span>
                  {#if u.state === 'failed'}<span class="err">{u.error}</span>{:else}<span class="sz num">{fmtBytes(u.sent)} of {fmtBytes(u.size)}</span>{/if}
                  <Progress value={u.size ? (u.sent / u.size) * 100 : 0} max={100} class="h-1 w-32" aria-label="Upload of {u.name}" />
                </li>
              {/each}
            </ul>
          {/if}
          {#if files.length}
            <ul data-testid="take-files">
              {#each files as f (f.name)}
                <li>
                  <Icon name={f.kind === 'audio' ? 'music' : 'file-video'} size={15} />
                  <span class="nm">{f.name}</span>
                  <span class="sz num">{fmtBytes(f.size)}</span>
                  {#if growing.has(f.name)}<span class="st"><span class="spin"><Icon name="loader" size={13} /></span>copying</span>{:else}<span class="st"><Icon name="check" size={13} />ready</span>{/if}
                </li>
              {/each}
            </ul>
          {:else if loadedFiles && !uploads.length}
            <p class="none"><span class="spin"><Icon name="loader" size={14} /></span>Waiting for files…</p>
          {/if}
          {#if other}<p class="s">{other} other file{other === 1 ? '' : 's'} in the folder {other === 1 ? 'is' : 'are'} not video or audio and {other === 1 ? 'is' : 'are'} ignored.</p>{/if}
        </div>

        <div class="nav">
          <Button variant="ghost" href="#/">Later</Button>
          <Button disabled={!ready} onclick={() => (step = 'profile')}>Continue<Icon name="arrow-right" size={15} /></Button>
        </div>
      </section>
    {:else if step === 'profile'}
      <section class="panel step enter" aria-labelledby="h-profile">
        <h2 id="h-profile" tabindex="-1">Pick a profile</h2>
        <p class="help">A profile is the format and the look: how tight the cuts are, captions, the camera layout. You can change any decision while you review.</p>
        {#if !building}
          {#if profiles === null}
            <div class="profiles" aria-busy="true">{#each [0, 1, 2] as i (i)}<div class="skeleton h-[74px]"></div>{/each}</div>
          {:else}
            <!-- bits-ui RadioGroup: arrow keys move the choice, one tab stop for the group. -->
            <RadioGroup.Root bind:value={profile} class="profiles" aria-label="Profile">
              {#each shown as p (p.name)}
                <RadioGroup.Item value={p.name} class="prof">
                  {#snippet children({ checked })}
                    <span class="radio" class:on={checked} aria-hidden="true"></span>
                    <span class="pt">{p.name}</span>
                    <span class="pd">{DESCRIBE[p.name] ?? (p.description || 'Your profile')}</span>
                  {/snippet}
                </RadioGroup.Item>
              {/each}
            </RadioGroup.Root>
            <div class="profiles mt-2.5">
              <button class="prof make" onclick={build}>
                <span class="radio plus" aria-hidden="true"><Icon name="plus" size={13} /></span>
                <span class="pt">Make your own</span>
                <span class="pd">Answer a few questions; saved for every video after this one.</span>
              </button>
            </div>
          {/if}
          <div class="nav">
            <Button variant="ghost" onclick={() => (step = 'footage')}><Icon name="back" size={15} />Footage</Button>
            <Button onclick={() => (step = 'start')}>Continue<Icon name="arrow-right" size={15} /></Button>
          </div>
        {:else}
          <div class="builder" aria-label="Make a profile">
            {#if !questions}
              <div class="skeleton h-40"></div>
            {:else}
              <div class="qs">
                {#each questions.filter((q) => MAIN_Q.includes(q.id)) as q (q.id)}
                  {@render question(q)}
                {/each}
              </div>
              <details class="more">
                <summary>More options</summary>
                <div class="qs">
                  {#each questions.filter((q) => !MAIN_Q.includes(q.id)) as q (q.id)}
                    {@render question(q)}
                  {/each}
                </div>
              </details>
              {#if draft}
                {#if draft.errors.length}<p class="msg bad" role="alert">{draft.errors.join(' ')}</p>{/if}
                {#if draft.toml}<pre class="toml mono" aria-label="Profile preview">{draft.toml}</pre>{/if}
              {/if}
            {/if}
            <div class="nav">
              <Button variant="ghost" onclick={() => ((building = false), (draft = null))}>Cancel</Button>
              <div class="flex gap-2">
                <Button variant="outline" disabled={!questions} onclick={preview}>Preview</Button>
                <Button disabled={!questions || saving} onclick={() => saveProfile()}>Save and use</Button>
              </div>
            </div>
          </div>
        {/if}
      </section>
    {:else}
      <section class="panel step enter" aria-labelledby="h-start">
        <h2 id="h-start" tabindex="-1">Ready to start</h2>
        <dl class="sum">
          <div><dt>Project</dt><dd>{take}</dd></div>
          <div><dt>Footage</dt><dd>{files.length} file{files.length === 1 ? '' : 's'}{#if files.length} · {fmtBytes(files.reduce((a, f) => a + f.size, 0))}{/if}</dd></div>
          <div><dt>Profile</dt><dd>{profile}</dd></div>
        </dl>
        <p class="help">Rushes reads the footage, plans the edit and renders a draft. You can watch each step, and review every decision before the master is made.</p>
        <div class="nav">
          <Button variant="ghost" onclick={() => (step = 'profile')}><Icon name="back" size={15} />Profile</Button>
          <Button size="lg" disabled={startingRun || !files.length} onclick={startRun}><Icon name="play" size={14} />Start run</Button>
        </div>
      </section>
    {/if}
  </div>
</main>

{#snippet question(q: ProfileQuestion)}
  <div class="field">
    <Label for="q-{q.id}">{q.label}</Label>
    {#if q.kind === 'choice' || q.kind === 'boolean'}
      <Select.Root type="single" value={String(answers[q.id])} onValueChange={(v) => (answers[q.id] = q.kind === 'boolean' ? v === 'true' : v)}>
        <Select.Trigger id="q-{q.id}" class="w-full">{q.kind === 'boolean' ? (answers[q.id] ? 'Yes' : 'No') : String(answers[q.id] ?? '')}</Select.Trigger>
        <Select.Content>
          {#each q.choices as c (String(c))}
            <Select.Item value={String(c)} label={q.kind === 'boolean' ? (c ? 'Yes' : 'No') : String(c)} />
          {/each}
        </Select.Content>
      </Select.Root>
    {:else}
      <Input id="q-{q.id}" value={String(answers[q.id] ?? '')} oninput={(e) => (answers[q.id] = (e.currentTarget as HTMLInputElement).value)} placeholder={q.kind === 'colour' ? '#RRGGBB' : ''} />
    {/if}
    <p class="msg">{q.help}</p>
  </div>
{/snippet}

<style>
  .np { flex: 1; overflow: auto; padding: 0 28px 48px; }
  .wrap { max-width: 860px; margin: 0 auto; }
  .top { display: flex; flex-direction: column; gap: 6px; margin: 8px 0 20px; align-items: flex-start; }
  h1 { font-size: var(--fs-2xl); letter-spacing: -0.02em; display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
  .tk { font-size: var(--fs-lg); color: var(--c-muted); font-weight: 500; }
  .stepper { list-style: none; margin: 0 0 20px; padding: 0; display: flex; gap: 8px; flex-wrap: wrap; }
  .stepper li { display: flex; align-items: center; gap: 8px; color: var(--c-faint); font-weight: 500; }
  .stepper li + li::before { content: ''; width: 28px; height: 1px; background: var(--c-line); margin-right: 0; }
  .stepper .dot { width: 24px; height: 24px; border-radius: 50%; display: grid; place-items: center; border: 1px solid var(--c-line); font-size: var(--fs-sm); }
  .stepper .now { color: var(--c-text); font-weight: 600; }
  .stepper .now .dot { background: var(--c-accent); color: var(--c-accent-text); border-color: transparent; }
  .stepper .done { color: var(--c-muted); }
  .stepper .done .dot { color: var(--c-text); border-color: var(--c-muted); }
  .step { padding: 28px; display: flex; flex-direction: column; gap: 12px; }
  .step h2 { font-size: var(--fs-xl); letter-spacing: -0.01em; }
  .step h2:focus:not(:focus-visible) { outline: none; }
  .help { color: var(--c-muted); max-width: 62ch; }
  .row { display: flex; gap: 12px; align-items: flex-start; flex-wrap: wrap; margin-top: 8px; }
  .field { display: flex; flex-direction: column; gap: 6px; flex: 1; min-width: 220px; }
  .field :global(input) { height: 40px; font-size: var(--fs-lg); }
  .msg { font-size: var(--fs-sm); color: var(--c-faint); }
  .msg.bad { color: var(--c-bad); }
  .exists { display: flex; align-items: center; gap: 10px; padding: 10px 12px; border: 1px solid var(--c-line); border-radius: var(--r-md); background: var(--c-raised); }
  .exists p { flex: 1; }
  .two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 8px; }
  .two.single { grid-template-columns: 1fr; }
  .drop { border: 1.5px dashed var(--c-line); border-radius: var(--r-lg); padding: 24px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px; text-align: center; min-height: 200px; transition: border-color var(--m-fast) var(--m-ease), background-color var(--m-fast) var(--m-ease); }
  .drop.over { border-color: var(--c-text); background: var(--c-accent-soft); }
  .drop .ic { width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center; border: 1px solid var(--c-line); background: var(--c-raised); margin-bottom: 4px; }
  .t { font-weight: 600; }
  .s { color: var(--c-faint); font-size: var(--fs-sm); }
  .copy { border: 1px solid var(--c-line); border-radius: var(--r-lg); padding: 20px; display: flex; flex-direction: column; gap: 10px; background: var(--c-surface); min-width: 0; }
  .path { display: flex; align-items: center; gap: 8px; min-width: 0; }
  .path code { flex: 1; min-width: 0; padding: 8px 10px; border-radius: var(--r-sm); background: var(--c-bg); border: 1px solid var(--c-line); font-size: var(--fs-sm); overflow-x: auto; white-space: nowrap; cursor: text; }
  .files { margin-top: 10px; display: flex; flex-direction: column; gap: 8px; }
  .files h3 { font-size: var(--fs-sm); color: var(--c-muted); font-weight: 600; }
  .files ul { list-style: none; margin: 0; padding: 0; border: 1px solid var(--c-line); border-radius: var(--r-md); overflow: hidden; }
  .files li { display: flex; align-items: center; gap: 10px; padding: 10px 12px; }
  .files li + li { border-top: 1px solid var(--c-line); }
  .files .nm { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; }
  .files .sz { color: var(--c-muted); font-size: var(--fs-sm); }
  .files .st { display: inline-flex; gap: 4px; align-items: center; color: var(--c-muted); font-size: var(--fs-sm); min-width: 76px; }
  .files .err { color: var(--c-bad); font-size: var(--fs-sm); }
  .none { display: flex; align-items: center; gap: 8px; color: var(--c-faint); padding: 10px 0; }
  .spin { display: inline-flex; animation: spin 1.2s linear infinite; }
  .nav { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-top: 12px; padding-top: 16px; border-top: 1px solid var(--c-line); }
  :global(.profiles) { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 10px; margin-top: 6px; }
  :global(.prof) { text-align: left; display: grid; grid-template-columns: 20px 1fr; column-gap: 10px; row-gap: 2px; padding: 14px; border-radius: var(--r-lg); border: 1px solid var(--c-line); background: var(--c-surface); font: inherit; color: inherit; transition: border-color var(--m-fast) var(--m-ease), background-color var(--m-fast) var(--m-ease); }
  :global(.prof:hover) { border-color: color-mix(in srgb, var(--c-text) 30%, var(--c-line)); }
  :global(.prof[data-state='checked']) { border-color: var(--c-text); background: var(--c-raised); }
  .radio { grid-row: span 2; width: 16px; height: 16px; margin-top: 2px; border-radius: 50%; border: 1.5px solid var(--c-muted); }
  .radio.on { border: 5px solid var(--c-text); }
  .radio.plus { border: 1px dashed var(--c-muted); display: grid; place-items: center; width: 18px; height: 18px; }
  .prof.make { border-style: dashed; }
  .pt { font-weight: 600; }
  .pd { color: var(--c-muted); font-size: var(--fs-sm); text-wrap: pretty; }
  .builder { display: flex; flex-direction: column; gap: 14px; }
  .qs { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px 16px; }
  .more summary { color: var(--c-muted); padding: 6px 0; font-weight: 500; }
  .more[open] summary { margin-bottom: 10px; }
  .toml { margin: 0; padding: 12px; max-height: 260px; overflow: auto; background: var(--c-bg); border: 1px solid var(--c-line); border-radius: var(--r-md); font-size: var(--fs-sm); white-space: pre; }
  .sum { margin: 6px 0; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
  .sum div { padding: 14px; border: 1px solid var(--c-line); border-radius: var(--r-md); background: var(--c-surface); min-width: 0; }
  .sum dt { font-size: var(--fs-xs); text-transform: uppercase; letter-spacing: 0.06em; color: var(--c-faint); font-weight: 600; }
  .sum dd { margin: 4px 0 0; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  @media (max-width: 760px) {
    .np { padding: 0 max(12px, env(safe-area-inset-right)) max(32px, env(safe-area-inset-bottom)) max(12px, env(safe-area-inset-left)); }
    .top { margin-bottom: 14px; }
    .step { padding: 16px 14px; }
    .two, .sum { grid-template-columns: 1fr; }
    .stepper { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 4px; margin-bottom: 12px; }
    .stepper li { position: relative; min-width: 0; flex-direction: column; gap: 4px; text-align: center; font-size: var(--fs-xs); }
    .stepper li + li::before { position: absolute; width: calc(25vw - 34px); transform: translate(calc(-50% - 12px), 12px); }
    .stepper .lab { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 100%; }
    .row { display: grid; grid-template-columns: 1fr; }
    .row :global([data-slot='button']) { margin-top: 0; width: 100%; }
    .field { min-width: 0; }
    .drop { min-height: 156px; padding: 18px; }
    .copy { padding: 14px; }
    .path { align-items: stretch; }
    .path code { min-height: 44px; }
    .files li { flex-wrap: wrap; }
    .files .nm { flex-basis: calc(100% - 30px); }
    .files :global([role='progressbar']) { order: 5; width: 100%; }
    .files .st { min-width: 0; }
    .nav { flex-wrap: wrap; }
    .nav > :global([data-slot='button']) { min-width: 112px; }
    :global(.profiles), .qs { grid-template-columns: 1fr; }
  }
  @media (prefers-reduced-motion: reduce) { .spin { animation: none; } }
</style>
