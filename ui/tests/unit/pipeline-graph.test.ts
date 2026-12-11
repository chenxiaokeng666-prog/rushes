import { describe, expect, it } from 'vitest';
import { pipelineLayout } from '../../src/lib/pipelineGraph';

describe('pipeline graph layout', () => {
  it('puts parallel stages on the same branch level and joins their dependant later', () => {
    const layout = pipelineLayout({
      order: ['ingest', 'analyze', 'transcribe', 'plan', 'cut'],
      deps: {
        ingest: [],
        analyze: ['ingest'],
        transcribe: ['ingest'],
        plan: ['analyze', 'transcribe'],
        cut: ['plan'],
      },
    });
    expect(layout.levels.map((x) => x.stages)).toEqual([
      ['ingest'],
      ['analyze', 'transcribe'],
      ['plan'],
      ['cut'],
    ]);
    expect(layout.edges).toContainEqual({ from: 'transcribe', to: 'plan' });
  });

  it('falls back to a sequential line when an older serve has no dependency graph', () => {
    const layout = pipelineLayout({ order: ['a', 'b', 'c'], deps: null });
    expect(layout.levels.map((x) => x.stages)).toEqual([['a'], ['b'], ['c']]);
  });

  it('does not recurse forever on malformed cyclic metadata', () => {
    const layout = pipelineLayout({ order: ['a', 'b'], deps: { a: ['b'], b: ['a'] } });
    expect(layout.levels.flatMap((x) => x.stages).sort()).toEqual(['a', 'b']);
  });
});
