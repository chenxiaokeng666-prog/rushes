import { defineConfig } from 'vitest/config';
import { svelte } from '@sveltejs/vite-plugin-svelte';

// Relative base: the built UI is served by `rushes serve` at its root, and works from any host it is reached on.
export default defineConfig({
  base: './',
  plugins: [svelte()],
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
  resolve: process.env.VITEST ? { conditions: ['browser'] } : undefined,
});
