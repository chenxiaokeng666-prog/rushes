import { fireEvent, render, screen } from '@testing-library/svelte';
import { describe, expect, it, vi } from 'vitest';
import DecisionList from '../../../src/components/DecisionList.svelte';
import { emptyFeedback, type Decision } from '../../../src/lib/reviewModel';

const list = [
  { id: 'cut:1', rev: 'a', kind: 'cut', label: 'Piece 1', text: 'Hello there', t0: 0, t1: 2, stale: false, votable: true },
  { id: 'cap:1', rev: 'b', kind: 'caption', label: 'Caption', text: 'Hello', t0: 0, t1: 1, stale: true, votable: true },
] as unknown as Decision[];

describe('DecisionList', () => {
  it('votes, seeks and flags stale decisions', async () => {
    const onvote = vi.fn();
    const onseek = vi.fn();
    render(DecisionList, { list, current: 1, fb: emptyFeedback(), onseek, onvote });
    await fireEvent.click(screen.getByRole('button', { name: 'Approve Piece 1' }));
    expect(onvote).toHaveBeenCalledWith(list[0], 'approve');
    await fireEvent.click(screen.getByText('Hello there'));
    expect(onseek).toHaveBeenCalledWith(list[0]);
    expect(screen.getByText('stale')).toBeTruthy();
    expect(document.querySelector('[aria-current="true"]')?.getAttribute('data-id')).toBe('cap:1');
  });
});
