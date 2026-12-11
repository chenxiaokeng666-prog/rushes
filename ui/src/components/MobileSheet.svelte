<script lang="ts">
  import type { Snippet } from 'svelte';
  import * as Dialog from '$lib/components/ui/dialog';

  let {
    open = $bindable(false),
    title,
    description,
    children,
  }: { open?: boolean; title: string; description?: string; children: Snippet } = $props();
</script>

<Dialog.Root bind:open>
  <Dialog.Content class="!fixed !inset-x-0 !bottom-0 !top-auto !left-0 !z-50 !w-full !max-w-none !translate-x-0 !translate-y-0 !gap-0 !rounded-b-none !rounded-t-2xl !p-0 pb-[env(safe-area-inset-bottom)]" aria-label={title}>
    <div class="grab" aria-hidden="true"><i></i></div>
    <Dialog.Header class="sheet-head">
      <Dialog.Title>{title}</Dialog.Title>
      {#if description}<Dialog.Description>{description}</Dialog.Description>{/if}
    </Dialog.Header>
    <div class="sheet-body">{@render children()}</div>
  </Dialog.Content>
</Dialog.Root>

<style>
  .grab { height: 20px; display: grid; place-items: center; }
  .grab i { width: 42px; height: 4px; border-radius: 2px; background: var(--c-line); }
  :global(.sheet-head) { padding: 0 18px 12px; border-bottom: 1px solid var(--c-line); }
  .sheet-body { max-height: min(76dvh, 720px); overflow: auto; overscroll-behavior: contain; padding: 12px; }
  .sheet-body :global(.agent), .sheet-body :global(.dl) { height: min(68dvh, 640px); box-shadow: none; }
</style>
