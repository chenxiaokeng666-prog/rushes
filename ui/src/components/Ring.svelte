<script lang="ts">
  let { value, size = 92, label }: { value: number | null; size?: number; label?: string } = $props();
  const r = 40;
  const c = 2 * Math.PI * r;
  const v = $derived(value === null ? 0.25 : Math.min(1, Math.max(0, value)));
</script>

<svg width={size} height={size} viewBox="0 0 92 92" role="img" aria-label={label ?? (value === null ? 'working' : `${Math.round(v * 100)} percent`)}>
  <circle cx="46" cy="46" r={r} stroke="var(--c-hover)" stroke-width="8" fill="none" />
  <circle
    class:indet={value === null}
    cx="46" cy="46" r={r} stroke="var(--c-accent)" stroke-width="8" fill="none" stroke-linecap="round"
    stroke-dasharray="{v * c} {c}" transform="rotate(-90 46 46)"
  />
  <text x="46" y="52" text-anchor="middle" fill="var(--c-text)" font-weight="650" font-size="18" class="num">{value === null ? '' : `${Math.round(v * 100)}%`}</text>
</svg>

<style>
  circle { transition: stroke-dasharray var(--m-slow) var(--m-ease); }
  .indet { transform-origin: 46px 46px; animation: spin 1.2s linear infinite; }
  text { font-family: 'Inter Variable', sans-serif; }
</style>
