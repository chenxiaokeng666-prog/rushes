import { describe, expect, it } from 'vitest';
import { describeAutonomy } from '../../src/lib/autonomy-text';
import { runRequestFor } from '../../src/lib/autonomy.svelte';

describe('autonomy dial: what each level does', () => {
  it('guided resolves against the profile', () => {
    expect(describeAutonomy('guided', false)).toEqual({ stops: [], text: "Your profile doesn't pause, so this runs straight through." });
    expect(describeAutonomy('guided', true)).toEqual({ stops: ['cut', 'look', 'package'], text: 'Your profile pauses for cut, look and package.' });
    expect(describeAutonomy('guided', null).stops).toEqual([]);
  });
  it('hands-off never stops, hands-on stops at all three whatever the profile', () => {
    expect(describeAutonomy('hands-off', true).stops).toEqual([]);
    expect(describeAutonomy('hands-on', false).stops).toEqual(['cut', 'look', 'package']);
  });
  it('the CLI mapping is unchanged', () => {
    expect(runRequestFor('p', 'hands-off')).toEqual({ profile: 'p', no_signoff: true });
    expect(runRequestFor('p', 'guided')).toEqual({ profile: 'p' });
    expect(runRequestFor('p', 'hands-on')).toEqual({ profile: 'p', signoff: true });
  });
});
