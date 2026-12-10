// App-wide state: the API client, capabilities, the route (hash based, so serve only needs to serve "/"), toasts.
import { ApiError, Client } from './api';
import type { Capabilities } from './types';

export type View = 'takes' | 'run' | 'review' | 'outputs';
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
  if (parts[0] === 'take' && parts[1]) {
    const view = parts[3] === 'review' ? 'review' : parts[3] === 'outputs' ? 'outputs' : 'run';
    return { view, take: parts[1], profile: parts[2] || 'talking-head' };
  }
  return { view: 'takes', take: null, profile: 'talking-head' };
}

export function hashFor(r: Partial<Route>): string {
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
  toasts = $state<Toast[]>([]);
  sheet = $state(false);
  // Open beside the view on wide screens; on narrower ones (an iPad) it opens as a drawer over the view, closed at first.
  agentOpen = $state(typeof innerWidth !== 'number' || innerWidth >= 1400);
  private n = 0;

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
    const id = ++this.n;
    this.toasts = [...this.toasts, { id, kind, text, fix }];
    setTimeout(() => this.dismiss(id), kind === 'error' ? 8000 : 3500);
  }
  dismiss(id: number): void {
    this.toasts = this.toasts.filter((t) => t.id !== id);
  }
  error(e: unknown, what: string): void {
    if (e instanceof ApiError) this.toast('error', `${what}: ${e.status === 0 ? 'Rushes is not reachable' : e.message}`, e.fix);
    else this.toast('error', `${what}: ${String(e)}`);
  }
}

export const app = new AppState();
