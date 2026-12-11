import { defineConfig } from 'vitest/config';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import tailwindcss from '@tailwindcss/vite';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import type { Plugin } from 'vite';

// The studio is black and white. svelte-sonner ships green / blue / yellow / red "rich colors" in its component CSS;
// we never turn them on, so they are mapped to the neutral toast colours here and no hue reaches the built CSS.
function neutralSonner(): Plugin {
  return {
    name: 'rushes-neutral-sonner',
    enforce: 'pre',
    transform(code, id) {
      if (!/svelte-sonner[\\/]dist[\\/]Toaster\.svelte$/.test(id)) return null;
      return code.replace(/--(success|info|warning|error)-(bg|border|text):[^;]+;/g, (_m, _k, part) => `--${_k}-${part}: var(--normal-${part});`);
    },
  };
}

// The project's source home for the docs links, read from the checkout's origin remote at build time (so no account
// name lives in the source). RUSHES_REPO_URL overrides it; without either, links go to the package index page.
function repoUrl(): string {
  const set = process.env.RUSHES_REPO_URL;
  if (set) return set.replace(/\/+$/, '');
  try {
    const raw = execFileSync('git', ['config', '--get', 'remote.origin.url'], { encoding: 'utf8' }).trim();
    const m = raw.match(/github\.com[:/]([^/]+\/[^/.]+?)(?:\.git)?$/);
    return m ? `https://github.com/${m[1]}` : '';
  } catch {
    return '';
  }
}

// Relative base: the built UI is served by `rushes serve` at its root, and works from any host it is reached on.
export default defineConfig({
  base: './',
  define: { __RUSHES_REPO_URL__: JSON.stringify(repoUrl()) },
  plugins: [neutralSonner(), tailwindcss(), svelte()],
  build: { outDir: 'dist', assetsInlineLimit: 0, sourcemap: false, target: 'es2022' },
  server: {
    host: '127.0.0.1',
    // `npm run dev` talks to the mock (or a real serve) through the dev server, keeping every URL relative.
    proxy: {
      '/api': { target: process.env.RUSHES_API ?? 'http://127.0.0.1:8765', ws: true },
      '/media': { target: process.env.RUSHES_API ?? 'http://127.0.0.1:8765' },
    },
  },
  test: {
    environment: 'jsdom',
    include: ['tests/unit/**/*.test.ts'],
    setupFiles: ['tests/unit/setup.ts'],
  },
  resolve: {
    alias: { $lib: fileURLToPath(new URL('./src/lib', import.meta.url)) },
    ...(process.env.VITEST ? { conditions: ['browser'] } : {}),
  },
});
