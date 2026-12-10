<script lang="ts">
  import type { Snippet } from 'svelte';
  import Icon from './Icon.svelte';
  let { icon = 'film', title, children }: { icon?: string; title: string; children?: Snippet } = $props();
</script>

<div class="empty enter">
  <span class="ic"><Icon name={icon} size={22} /></span>
  <h3>{title}</h3>
  {#if children}<div class="body">{@render children()}</div>{/if}
</div>

<style>
  .empty { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; text-align: center; padding: 32px; color: var(--c-muted); height: 100%; }
  .ic { width: 48px; height: 48px; border-radius: 14px; display: grid; place-items: center; background: var(--c-raised); border: 1px solid var(--c-line); color: var(--c-accent); }
  h3 { color: var(--c-text); font-size: var(--fs-lg); }
  .body { max-width: 420px; }
</style>
