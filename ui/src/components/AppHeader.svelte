<script lang="ts">
  import { app } from '../lib/app.svelte';
  import { DOCS_URL } from '../lib/home';
  import { Button } from '$lib/components/ui/button';
  import * as Tooltip from '$lib/components/ui/tooltip';
  import Icon from './Icon.svelte';
  import Logo from './Logo.svelte';

  let { current = 'projects' }: { current?: 'projects' | 'new' } = $props();
  const next = $derived(app.theme === 'dark' ? 'light' : 'dark');
</script>

<header class="app-header flex items-center gap-2 px-4 py-3 sm:gap-4 sm:px-7 sm:py-4">
  <a href="#/" class="mr-2 flex min-h-9 items-center gap-2.5 rounded-md px-1 text-[15px] font-semibold tracking-tight text-foreground no-underline" aria-label="Rushes, all projects">
    <Logo size={26} /><span>Rushes</span>
  </a>
  <nav aria-label="Main" class="flex items-center gap-2">
    <Button variant="ghost" size="sm" href="#/" aria-current={current === 'projects' ? 'page' : undefined} class={current === 'projects' ? 'text-foreground' : 'text-muted-foreground'}>Projects</Button>
    <Button variant="ghost" size="sm" href="#/new" aria-current={current === 'new' ? 'page' : undefined} class={current === 'new' ? 'text-foreground' : 'text-muted-foreground'}>New project</Button>
  </nav>
  <div class="flex-1"></div>
  <Button variant="ghost" size="sm" href={DOCS_URL} target="_blank" rel="noopener noreferrer" aria-label="Docs" class="text-muted-foreground">
    <Icon name="book" size={15} /><span class="hidden sm:inline">Docs</span>
  </Button>
  <Tooltip.Root>
    <Tooltip.Trigger>
      {#snippet child({ props })}
        <Button {...props} variant="ghost" size="icon-sm" aria-label="Switch to the {next} theme" onclick={() => app.setTheme(next)}>
          <Icon name={app.theme === 'dark' ? 'sun' : 'moon'} size={16} />
        </Button>
      {/snippet}
    </Tooltip.Trigger>
    <Tooltip.Content>{next === 'light' ? 'Light' : 'Dark'} theme</Tooltip.Content>
  </Tooltip.Root>
  <Tooltip.Root>
    <Tooltip.Trigger>
      {#snippet child({ props })}
        <Button {...props} class="shortcuts" variant="ghost" size="icon-sm" aria-label="Keyboard shortcuts" onclick={() => (app.sheet = true)}><Icon name="keyboard" size={16} /></Button>
      {/snippet}
    </Tooltip.Trigger>
    <Tooltip.Content>Shortcuts <span class="kbd">?</span></Tooltip.Content>
  </Tooltip.Root>
</header>

<style>
  @media (max-width: 1099px) {
    .app-header { position: sticky; top: 0; z-index: 25; padding-top: max(12px, env(safe-area-inset-top)); background: var(--c-bg); border-bottom: 1px solid var(--c-line); }
    :global(.app-header a[aria-label^='Rushes'] span) { display: none; }
    :global(.app-header a[aria-label^='Rushes']) { margin-right: 0; min-width: 44px; min-height: 44px; justify-content: center; }
    .app-header nav :global([data-slot='button']) { padding-inline: 8px; }
  }
  @media (max-width: 600px) {
    .app-header { min-width: 0; padding-inline: max(10px, env(safe-area-inset-left)) max(10px, env(safe-area-inset-right)); }
    .app-header :global(.shortcuts) { display: none; }
  }
</style>
