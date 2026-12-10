<script lang="ts">
  import { app } from '../lib/app.svelte';
</script>

<div class="toasts" aria-live="polite">
  {#each app.toasts as t (t.id)}
    <div class="toast enter {t.kind}" role={t.kind === 'error' ? 'alert' : 'status'}>
      <div>
        <p>{t.text}</p>
        {#if t.fix}<p class="fix">Fix: <span class="mono">{t.fix}</span></p>{/if}
      </div>
      <button class="btn ghost icon sm" aria-label="Dismiss" onclick={() => app.dismiss(t.id)}>&#x2715;</button>
    </div>
  {/each}
</div>

<style>
  .toasts { position: fixed; right: 20px; bottom: 20px; display: flex; flex-direction: column; gap: 10px; z-index: 60; max-width: 440px; }
  .toast { display: flex; gap: 10px; align-items: flex-start; padding: 12px 12px 12px 16px; border-radius: var(--r-lg); background: var(--c-raised); border: 1px solid var(--c-line); box-shadow: var(--e-3); }
  .toast.ok { border-color: color-mix(in srgb, var(--c-ok) 50%, var(--c-line)); }
  .toast.error { border-color: color-mix(in srgb, var(--c-bad) 55%, var(--c-line)); }
  .fix { color: var(--c-muted); font-size: var(--fs-sm); margin-top: 4px; }
</style>
