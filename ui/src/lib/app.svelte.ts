// App-wide state: the API client, capabilities, the route (hash based, so serve only needs to serve "/"), toasts.
import { toast as sonner } from 'svelte-sonner';
import { ApiError, Client } from './api';
import { applyTheme, savedTheme, type ThemeName } from './tokens';
import type { Capabilities } from './types';

export type View = 'takes' | 'new' | 'run' | 'review' | 'outputs';
export interface Route {
  view: View;
  take: string | null;
  profile: string;
}

export function parseHash(hash: string): Route {
  let parts: string[];
  try {
    parts = hash.replace(/^#\/?/, '').split('/').filter(Boolean).map(decodeURIComponent);
  } catch {
    return { view: 'takes', take: null, profile: 'talking-head' };
  }
  if (parts[0] === 'new') return { view: 'new', take: parts[1] || null, profile: 'talking-head' };
  if (parts[0] === 'take' && parts[1]) {
    const view = parts[3] === 'review' ? 'review' : parts[3] === 'outputs' ? 'outputs' : 'run';
    return { view, take: parts[1], profile: parts[2] || 'talking-head' };
  }
  return { view: 'takes', take: null, profile: 'talking-head' };
}

export function hashFor(r: Partial<Route>): string {
  if (r.view === 'new') return r.take ? `#/new/${encodeURIComponent(r.take)}` : '#/new';
  if (!r.take || r.view === 'takes') return '#/';
  return `#/take/${encodeURIComponent(r.take)}/${encodeURIComponent(r.profile ?? 'talking-head')}/${r.view ?? 'run'}`;
}

export interface Toast {
  id: number;
  kind: 'info' | 'ok' | 'error';
  text: string;
  fix?: string;
}

class AppState {
  client = new Client({ base: typeof location === 'undefined' ? 'http://127.0.0.1/' : location.href });
  caps = $state<Capabilities>({ feedback: false, draft: false, open_folder: false, signoff: false });
  capsLoaded = $state(false);
  route = $state<Route>(parseHash(typeof location === 'undefined' ? '' : location.hash));
  theme = $state<ThemeName>(typeof localStorage === 'undefined' ? 'dark' : savedTheme());
  sheet = $state(false);
  // Open beside the view on wide screens; on narrower ones (an iPad) it opens as a drawer over the view, closed at first.
  agentOpen = $state(typeof innerWidth !== 'number' || innerWidth >= 1400);

  async init(): Promise<void> {
    if (typeof window !== 'undefined') {
      window.addEventListener('hashchange', () => (this.route = parseHash(location.hash)));
      // Keep the token out of the address bar once read (the cookie and the client carry it).
      if (this.client.token && history.replaceState) {
        const u = new URL(location.href);
        u.searchParams.delete('t');
        history.replaceState(null, '', u.toString());
      }
    }
    try {
      this.caps = await this.client.capabilities();
    } catch (e) {
      this.error(e, 'Could not reach Rushes');
    } finally {
      this.capsLoaded = true;
    }
  }

  go(r: Partial<Route>): void {
    location.hash = hashFor({ ...this.route, ...r });
  }

  toast(kind: Toast['kind'], text: string, fix?: string): void {
    const opts = { description: fix ? `Fix: ${fix}` : undefined, duration: kind === 'error' ? 8000 : 3500 };
    if (kind === 'error') sonner.error(text, opts);
    else if (kind === 'ok') sonner.success(text, opts);
    else sonner(text, opts);
  }
  setTheme(name: ThemeName): void {
    this.theme = name;
    applyTheme(name);
    try {
      localStorage.setItem('rushes.theme', name);
    } catch {
      /* storage blocked: the choice lasts for this page */
    }
  }
  error(e: unknown, what: string): void {
    if (e instanceof ApiError) this.toast('error', `${what}: ${e.status === 0 ? 'Rushes is not reachable' : e.message}`, e.fix);
    else this.toast('error', `${what}: ${String(e)}`);
  }
}

export const app = new AppState();
