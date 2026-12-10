<script lang="ts">
  let { size = 30 }: { size?: number } = $props();
</script>

<!-- A neutral mark: a stepped ring of the pipeline's layer colours around a frame. -->
<svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
  <circle cx="16" cy="16" r="13" fill="none" stroke="var(--c-source)" stroke-width="4" stroke-dasharray="13 69" transform="rotate(-90 16 16)" />
  <circle cx="16" cy="16" r="13" fill="none" stroke="var(--c-words)" stroke-width="4" stroke-dasharray="13 69" stroke-dashoffset="-16.4" transform="rotate(-90 16 16)" />
  <circle cx="16" cy="16" r="13" fill="none" stroke="var(--c-picture)" stroke-width="4" stroke-dasharray="13 69" stroke-dashoffset="-32.8" transform="rotate(-90 16 16)" />
  <circle cx="16" cy="16" r="13" fill="none" stroke="var(--c-gate)" stroke-width="4" stroke-dasharray="13 69" stroke-dashoffset="-49.2" transform="rotate(-90 16 16)" />
  <circle cx="16" cy="16" r="13" fill="none" stroke="var(--c-derived)" stroke-width="4" stroke-dasharray="13 69" stroke-dashoffset="-65.6" transform="rotate(-90 16 16)" />
  <rect x="11" y="12" width="10" height="8" rx="2" fill="var(--c-text)" />
</svg>
