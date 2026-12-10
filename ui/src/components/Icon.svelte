<script lang="ts" module>
  // 16 px stroke icons, drawn for this UI (no icon library).
  export const PATHS: Record<string, string> = {
    play: 'M5.5 3.2v9.6a.7.7 0 0 0 1.07.6l7.4-4.8a.7.7 0 0 0 0-1.2l-7.4-4.8a.7.7 0 0 0-1.07.6z',
    pause: 'M5 3v10M11 3v10',
    stop: 'M4 4h8v8H4z',
    check: 'M3.5 8.5l3 3 6-7',
    x: 'M4 4l8 8M12 4l-8 8',
    folder: 'M2 4.5A1.5 1.5 0 0 1 3.5 3h3L8 4.5h4.5A1.5 1.5 0 0 1 14 6v5.5a1.5 1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 2 11.5z',
    note: 'M3 3h10v7l-3 3H3zM10 13v-3h3',
    rerun: 'M13 8a5 5 0 1 1-1.5-3.6M13 2.5v3h-3',
    chip: 'M4.5 4.5h7v7h-7zM6.5 2v2.5M9.5 2v2.5M6.5 11.5V14M9.5 11.5V14M2 6.5h2.5M2 9.5h2.5M11.5 6.5H14M11.5 9.5H14',
    cloud: 'M4.5 12.5h7a3 3 0 0 0 .4-6 4 4 0 0 0-7.6 1A2.5 2.5 0 0 0 4.5 12.5z',
    back: 'M10 3.5L5.5 8l4.5 4.5',
    next: 'M6 3.5L10.5 8 6 12.5',
    up: 'M3.5 10L8 5.5l4.5 4.5',
    down: 'M3.5 6L8 10.5 12.5 6',
    updown: 'M5 5.5L8 2.5l3 3M5 10.5l3 3 3-3M8 3v10',
    undo: 'M5.5 4L3 6.5 5.5 9M3 6.5h6.5a3.5 3.5 0 0 1 0 7H7',
    redo: 'M10.5 4L13 6.5 10.5 9M13 6.5H6.5a3.5 3.5 0 0 0 0 7H9',
    spark: 'M8 2v3M8 11v3M2 8h3M11 8h3M4 4l2 2M10 10l2 2M12 4l-2 2M6 10l-2 2',
    keyboard: 'M2 4.5h12v7H2zM4.5 7h1M7.5 7h1M10.5 7h1M5 9.5h6',
    film: 'M2.5 3h11v10h-11zM2.5 6h11M2.5 10h11M5.5 3v10M10.5 3v10',
    split: 'M8 2v12M3 4h10v8H3z',
    bot: 'M4 5.5h8v6.5H4zM8 3v2.5M6 8.5h.01M10 8.5h.01M2.5 8v2M13.5 8v2',
    send: 'M2.5 8L13.5 3l-3.5 10.5-2-4.5z',
    dot: 'M8 8h.01',
    warn: 'M8 2.5l6 10.5H2zM8 6.5v3M8 11.5h.01',
    eye: 'M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8zM8 10a2 2 0 1 0 0-4 2 2 0 0 0 0 4z',
    copy: 'M5.5 5.5h7v8h-7zM3.5 10.5v-8h7',
    sliders: 'M3 4.5h10M3 11.5h10M6 3v3M10 10v3',
    gauge: 'M2.5 11a5.5 5.5 0 1 1 11 0M8 11l2.5-3.5',
    question: 'M6 6a2 2 0 1 1 2.8 1.8c-.5.3-.8.7-.8 1.2v.5M8 12h.01',
  };
</script>

<script lang="ts">
  let { name, size = 16, label }: { name: keyof typeof PATHS | string; size?: number; label?: string } = $props();
  const filled = $derived(name === 'play' || name === 'stop');
</script>

<svg
  width={size}
  height={size}
  viewBox="0 0 16 16"
  fill={filled ? 'currentColor' : 'none'}
  stroke={filled ? 'none' : 'currentColor'}
  stroke-width="1.5"
  stroke-linecap="round"
  stroke-linejoin="round"
  role={label ? 'img' : undefined}
  aria-label={label}
  aria-hidden={label ? undefined : true}
  style="flex:none"
>
  <path d={PATHS[name] ?? ''} />
</svg>
