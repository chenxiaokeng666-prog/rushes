import { defineConfig } from 'vitest/config';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import tailwindcss from '@tailwindcss/vite';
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

// Relative base: the built UI is served by `rushes serve` at its root, and works from any host it is reached on.
export default defineConfig({
  base: './',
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
