<script lang="ts" module>
  // Icons from Lucide (the `lucide` package, ISC): only the drawing data, imported by name so the build keeps just
  // these, rendered by this one component. The views use the short names below.
  import { ArrowRight, ArrowUpDown, BookOpen, Bot, Check, ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Circle, CircleAlert, CircleCheck, CircleDashed, CircleQuestionMark, Clapperboard, Clock, Cloud, Columns2, Copy, Cpu, Dot, Ellipsis, ExternalLink, Eye, FileVideo, Film, Folder, FolderPlus, Gauge, Keyboard, LoaderCircle, Minus, Moon, Music, Pause, Play, Plus, Redo2, RotateCw, Send, SlidersHorizontal, Sparkles, Square, StickyNote, Sun, TriangleAlert, Undo2, Upload, X, type IconNode } from 'lucide';

  export const ICONS: Record<string, IconNode> = {
    play: Play,
    pause: Pause,
    stop: Square,
    check: Check,
    x: X,
    folder: Folder,
    note: StickyNote,
    rerun: RotateCw,
    chip: Cpu,
    cloud: Cloud,
    back: ChevronLeft,
    next: ChevronRight,
    up: ChevronUp,
    down: ChevronDown,
    updown: ArrowUpDown,
    undo: Undo2,
    redo: Redo2,
    spark: Sparkles,
    keyboard: Keyboard,
    film: Film,
    split: Columns2,
    bot: Bot,
    send: Send,
    dot: Dot,
    warn: TriangleAlert,
    eye: Eye,
    copy: Copy,
    sliders: SlidersHorizontal,
    gauge: Gauge,
    question: CircleQuestionMark,
    plus: Plus,
    upload: Upload,
    'folder-plus': FolderPlus,
    sun: Sun,
    moon: Moon,
    book: BookOpen,
    'arrow-right': ArrowRight,
    loader: LoaderCircle,
    clock: Clock,
    circle: Circle,
    'circle-check': CircleCheck,
    'circle-dashed': CircleDashed,
    external: ExternalLink,
    'file-video': FileVideo,
    music: Music,
    sample: Clapperboard,
    alert: CircleAlert,
    dots: Ellipsis,
    minus: Minus,
  };
</script>

<script lang="ts">
  let { name, size = 16, label }: { name: string; size?: number; label?: string } = $props();
  const node = $derived(ICONS[name] ?? ICONS.dot);
  const filled = $derived(name === 'play' || name === 'stop');
</script>

<svg
  width={size}
  height={size}
  viewBox="0 0 24 24"
  fill={filled ? 'currentColor' : 'none'}
  stroke="currentColor"
  stroke-width="1.75"
  stroke-linecap="round"
  stroke-linejoin="round"
  role={label ? 'img' : undefined}
  aria-label={label}
  aria-hidden={label ? undefined : true}
  style="flex:none"
>
  {#each node as [tag, attrs], i (i)}
    <svelte:element this={tag} {...attrs} />
  {/each}
</svg>
