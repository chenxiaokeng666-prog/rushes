# Rushes web UI

The browser UI for `rushes serve` (ADR 0019): Svelte 5, Vite and TypeScript, with shadcn-svelte components
(`src/lib/components/ui`, added with `npx shadcn-svelte@1.8.2 add <name>`, then focus styles set to the 2 px text-colour
ring) on bits-ui, Tailwind CSS v4, Lucide icons and svelte-sonner. Colours come only from `src/lib/tokens.ts`. It talks to the serve API only through
relative URLs, with the session token from the page URL, so the same build works on loopback and from another
machine on the LAN. Phone and tablet layouts use the same app: safe-area insets, 44 px controls, a vertical pipeline
graph, and bottom sheets for the agent and decisions. `public/manifest.webmanifest` enables Add to Home Screen; there
is deliberately no service worker or offline media cache because takes are private and the server is LAN/tailnet-only.

## Develop

Use Node 22 LTS. Install from the lockfile without install scripts:

```sh
cd ui
npm ci --ignore-scripts
npm run mock          # mock serve API on 127.0.0.1:8765 with the fixture take; prints the tokenised URL
npm run dev           # Vite on 5173, proxying /api and /media to RUSHES_API (default 127.0.0.1:8765)
```

Against a real server: `npm run build`, then `rushes serve --root <takes> --ui ui/dist --open`.

## Test

```sh
npm run check                 # svelte-check
npx vitest run                # unit and component tests (models, tokens/contrast, licence check, components)
npx playwright test           # desktop plus iPhone 15 Pro, Pixel 8 and iPad layout checks against the mock API
RUSHES_E2E_URL='<url serve printed>' RUSHES_E2E_TAKE=<take> RUSHES_E2E_PROFILE=<profile> npx playwright test
                              # the same browser checks against a real rushes serve
node ../scripts/licence_check_js.mjs --lock package-lock.json   # production licences must be permissive
```

## Layout

- `src/lib/`: the typed API client (`api.ts`), the event reducers (`runModel.ts`, `agentModel.ts`), dependency-derived
  pipeline layout (`pipelineGraph.ts`), review model (`reviewModel.ts`), design tokens, sources, keys and autonomy.
- `src/views/`: take list, take shell, run view, review view. `src/components/`: everything they are built from.
- `mock/`: a mock of the serve API (`server.mjs`) and the fixture builder (`make-fixture.mjs`); fixtures are derived
  from the CC0 sample take (see `mock/fixtures/MANIFEST.md`).
