import { render, screen } from '@testing-library/svelte';
import { describe, expect, it } from 'vitest';
import SignoffBar from '../../../src/components/SignoffBar.svelte';
import type { SignoffStatus } from '../../../src/lib/types';

const status = {
  groups: [
    { group: 'cut', stages: ['cut'], state: 'signed', can_sign: true, missing: [], changed: [], note: null },
    { group: 'look', stages: ['skin', 'bokeh'], state: 'stale', can_sign: true, missing: [], changed: ['bokeh'], note: null },
    { group: 'package', stages: ['render'], state: 'unsigned', can_sign: false, missing: ['render'], changed: [], note: null },
  ],
} as unknown as SignoffStatus;

describe('SignoffBar', () => {
  it('maps unsigned/signed/stale to missing/signed/stale pills', () => {
    render(SignoffBar, { take: 't', profile: 'p', status, onchange: () => {} });
    const pills = screen.getAllByRole('button');
    expect(pills.map((b) => b.dataset.state)).toEqual(['signed', 'stale', 'missing']);
    expect(pills[1].textContent).toContain('bokeh');
    expect(pills[2].textContent).toContain('run render');
  });
  it('shows skeletons while loading', () => {
    const { container } = render(SignoffBar, { take: 't', profile: 'p', status: null, onchange: () => {} });
    expect(container.querySelectorAll('.skeleton')).toHaveLength(3);
  });
});
