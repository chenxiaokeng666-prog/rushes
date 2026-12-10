<script lang="ts">
  import type { Source } from '../lib/types';
  import { pictureDelay, ROLE_LABEL, resolution } from '../lib/sources';
  import { fmtTime } from '../lib/runModel';

  // Each file of a take with its role (camera, screen, program...), resolution and length.
  let { sources, compact = false }: { sources: Source[]; compact?: boolean } = $props();
</script>

<ul class="src" class:compact aria-label="Sources">
  {#each sources as s (s.file)}
    <li data-role={s.role}>
      <span class="role {s.role}" title={s.from === 'name' ? 'Guessed from the file name; confirmed after ingest' : ''}>{ROLE_LABEL[s.role]}{s.from === 'name' ? '?' : ''}</span>
      <span class="file" title={s.file}>{s.file.split('/').pop()}</span>
      {#if resolution(s)}<span class="meta num">{resolution(s)}</span>{/if}
      {#if s.offset}<span class="meta mono num" title="Synced to the main recording">{s.offset > 0 ? '+' : ''}{s.offset.toFixed(2)} s</span>{/if}
      {#if pictureDelay(s)}<span class="meta mono num" title="Picture-only lip-sync correction; audio is unchanged">{pictureDelay(s)}</span>{/if}
      {#if s.duration}<span class="meta mono num">{fmtTime(s.duration)}</span>{/if}
    </li>
  {/each}
</ul>

<style>
  .src { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 4px; }
  li { display: flex; align-items: center; gap: 8px; min-width: 0; font-size: var(--fs-sm); }
  .compact li { font-size: var(--fs-xs); gap: 6px; }
  .role { flex: none; font-size: var(--fs-xs); font-weight: 600; padding: 1px 7px; border-radius: var(--r-pill); color: var(--c-picture); background: color-mix(in srgb, var(--c-picture) 14%, transparent); }
  .role.cam { color: var(--c-words); background: color-mix(in srgb, var(--c-words) 14%, transparent); }
  .role.screen { color: var(--c-source); background: color-mix(in srgb, var(--c-source) 14%, transparent); }
  .role.program { color: var(--c-derived); background: color-mix(in srgb, var(--c-derived) 14%, transparent); }
  .role.audio { color: var(--c-ok); background: color-mix(in srgb, var(--c-ok) 14%, transparent); }
  .file { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--c-text); }
  .meta { flex: none; color: var(--c-faint); }
</style>
