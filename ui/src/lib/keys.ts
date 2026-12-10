// Keyboard shortcuts: each view binds its own set; `?` shows the sheet of whatever is bound now.
export interface Shortcut {
  keys: string; // as shown, e.g. "Space", "Shift+?" -> "?"
  what: string;
  group: string;
  run: (e: KeyboardEvent) => void;
}

const bound = new Map<symbol, Shortcut[]>();

export function bindKeys(list: Shortcut[]): () => void {
  const id = Symbol('keys');
  bound.set(id, list);
  return () => bound.delete(id);
}

export function activeShortcuts(): Shortcut[] {
  return [...bound.values()].flat();
}

function keyName(e: KeyboardEvent): string {
  if (e.key === ' ') return 'Space';
  if (e.key.length === 1) return e.key.toUpperCase() === e.key.toLowerCase() ? e.key : e.key.toUpperCase();
  return e.key;
}

/** True when the event is typed into a field, where single-key shortcuts must not fire. */
export function typing(e: KeyboardEvent): boolean {
  const t = e.target as HTMLElement | null;
  if (!t) return false;
  return t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName);
}

export function dispatchKey(e: KeyboardEvent): boolean {
  if (e.metaKey || e.altKey || typing(e)) return false;
  const name = (e.ctrlKey ? 'Ctrl+' : '') + (e.shiftKey && name1(e).length > 1 ? 'Shift+' : '') + keyName(e);
  for (const s of activeShortcuts().reverse()) {
    if (s.keys.split(' / ').includes(name)) {
      e.preventDefault();
      s.run(e);
      return true;
    }
  }
  return false;
}
function name1(e: KeyboardEvent): string {
  return keyName(e);
}
