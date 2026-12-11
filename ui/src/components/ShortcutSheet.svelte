<script lang="ts">
  import * as Dialog from '$lib/components/ui/dialog';
  import { activeShortcuts } from '../lib/keys';
  let { onclose }: { onclose: () => void } = $props();
  const groups = $derived.by(() => {
    const m = new Map<string, { keys: string; what: string }[]>();
    for (const s of activeShortcuts()) m.set(s.group, [...(m.get(s.group) ?? []), { keys: s.keys, what: s.what }]);
    return [...m.entries()];
  });
</script>

<!-- bits-ui Dialog: focus trap, Escape, focus return and the modal semantics come from the library. -->
<Dialog.Root open={true} onOpenChange={(o) => { if (!o) onclose(); }}>
  <Dialog.Content class="sheet sm:max-w-[860px] max-h-[80vh] overflow-auto p-6" aria-label="Keyboard shortcuts">
    <Dialog.Header>
      <Dialog.Title class="text-lg font-semibold">Keyboard shortcuts</Dialog.Title>
    </Dialog.Header>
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
  </Dialog.Content>
</Dialog.Root>

<style>
  .cols { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 18px 32px; }
  h3 { margin-bottom: 6px; }
  .row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 6px 0; border-bottom: 1px solid var(--c-line); color: var(--c-muted); }
  .keys { display: inline-flex; gap: 4px; align-items: center; }
  .or { color: var(--c-faint); font-size: var(--fs-xs); }
</style>
