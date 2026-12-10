<script lang="ts">
  import { activeShortcuts } from '../lib/keys';
  let { onclose }: { onclose: () => void } = $props();
  const groups = $derived.by(() => {
    const m = new Map<string, { keys: string; what: string }[]>();
    for (const s of activeShortcuts()) m.set(s.group, [...(m.get(s.group) ?? []), { keys: s.keys, what: s.what }]);
    return [...m.entries()];
  });
</script>

<div class="scrim" role="presentation" onclick={onclose}></div>
<div class="sheet panel enter" role="dialog" aria-modal="true" aria-label="Keyboard shortcuts">
  <header>
    <h2>Keyboard shortcuts</h2>
    <button class="btn ghost icon sm" aria-label="Close" onclick={onclose}>&#x2715;</button>
  </header>
  <div class="cols">
    {#each groups as [group, list] (group)}
      <section>
        <h3 class="label">{group}</h3>
        {#each list as s (s.keys + s.what)}
          <div class="row">
            <span>{s.what}</span>
            <span class="keys">{#each s.keys.split(' / ') as k, i (k)}{#if i}<span class="or">or</span>{/if}<kbd class="kbd">{k}</kbd>{/each}</span>
          </div>
        {/each}
      </section>
    {/each}
  </div>
</div>

<style>
  .scrim { position: fixed; inset: 0; background: rgba(4, 5, 12, 0.6); backdrop-filter: blur(3px); z-index: 50; }
  .sheet { position: fixed; z-index: 51; left: 50%; top: 50%; transform: translate(-50%, -50%); width: min(860px, 92vw); max-height: 80vh; overflow: auto; padding: 22px 26px; box-shadow: var(--e-3); }
  header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
  h2 { font-size: var(--fs-xl); }
  .cols { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 18px 32px; }
  h3 { margin-bottom: 6px; }
  .row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 6px 0; border-bottom: 1px solid var(--c-line); color: var(--c-muted); }
  .keys { display: inline-flex; gap: 4px; align-items: center; }
  .or { color: var(--c-faint); font-size: var(--fs-xs); }
</style>
