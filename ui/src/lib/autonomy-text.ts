// Plain words for the autonomy dial: which sign-off stops a run will make and why (docs/how-to/sign-off.md).
import type { Autonomy } from './autonomy.svelte';

export const STOPS = ['cut', 'look', 'package'] as const;
export type Stop = (typeof STOPS)[number];

/** `profilePauses`: the current profile's review.signoff (null while unknown). */
export function describeAutonomy(level: Autonomy, profilePauses: boolean | null): { stops: Stop[]; text: string } {
  if (level === 'hands-off') return { stops: [], text: 'Never pauses: runs straight through to the render.' };
  if (level === 'hands-on') return { stops: [...STOPS], text: 'Pauses for you to sign off cut, look and package before the render.' };
  if (profilePauses === true) return { stops: [...STOPS], text: 'Your profile pauses for cut, look and package.' };
  if (profilePauses === false) return { stops: [], text: "Your profile doesn't pause, so this runs straight through." };
  return { stops: [], text: 'Your profile decides where it pauses.' };
}
