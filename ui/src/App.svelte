<script lang="ts">
  import { onMount } from 'svelte';
  import { app } from './lib/app.svelte';
  import { bindKeys, dispatchKey } from './lib/keys';
  import Takes from './views/Takes.svelte';
  // The take views and the new-project flow load on first use: the home page stays small.
  const loadShell = () => import('./views/TakeShell.svelte');
  const loadNew = () => import('./views/NewProject.svelte');
  import ShortcutSheet from './components/ShortcutSheet.svelte';
  import { Toaster } from '$lib/components/ui/sonner';
  import * as Tooltip from '$lib/components/ui/tooltip';

  onMount(() => {
    void app.init();
    return bindKeys([
      { keys: '?', what: 'Show or hide this sheet', group: 'General', run: () => (app.sheet = !app.sheet) },
      { keys: 'Escape', what: 'Close the sheet or a dialog', group: 'General', run: () => (app.sheet = false) },
      { keys: 'G', what: 'Go to the projects', group: 'General', run: () => app.go({ view: 'takes', take: null }) },
      { keys: 'N', what: 'New project', group: 'General', run: () => app.go({ view: 'new', take: null }) },
    ]);
  });
</script>

<svelte:window onkeydown={(e) => dispatchKey(e)} />

<Tooltip.Provider delayDuration={300}>
<div class="shell">
  {#if app.route.view === 'new'}
    {#await loadNew() then { default: NewProject }}
      {#key app.route.take ?? ''}<NewProject take={app.route.take} />{/key}
    {/await}
  {:else if app.route.view === 'takes' || !app.route.take}
    <Takes />
  {:else}
    {#await loadShell() then { default: TakeShell }}
      {#key `${app.route.take}/${app.route.profile}`}
        <TakeShell take={app.route.take} profile={app.route.profile} />
      {/key}
    {/await}
  {/if}
</div>

</Tooltip.Provider>

{#if app.sheet}
  <ShortcutSheet onclose={() => (app.sheet = false)} />
{/if}
<Toaster position="bottom-right" closeButton />

<style>
  .shell {
    height: 100%;
    display: flex;
    flex-direction: column;
  }
</style>
