# 0013: Publishing is a separate command, private by default, read back, and idempotent

## Status
Accepted (v0.1), extended with an upload ledger.

## Date
2026-12-09

## Context
An accidental public upload cannot be undone. The YouTube Data API changed in November 2026: `privacyStatus` now
defaults to **public** when omitted, and unverified API projects are no longer forced private. Uploads also fail
mid-way and get retried; a naive retry uploads twice.

## Decision
- `rushes publish` is never part of `rushes run`. It refuses a **Run** whose master did not pass (ADR 0007).
- Privacy is always sent explicitly; the default is `private`; `public` needs both the profile value and
  `--confirm-public` on the command line. After upload the **Publisher** reads the stored privacy back and fails loudly
  (exit 4) on any mismatch. Declarations (made for kids, synthetic media, paid placement) are sent explicitly.
- **Idempotency:** each publish intent has a key derived from the intent, not the attempt:
  `sha256(master hash, platform, channel id, deliverable kind)`. A local ledger (`<run folder>/publish.json`) records
  the intent *before* the upload starts and the platform id after; a retry with an existing completed key re-reads
  instead of re-uploading; an intent whose outcome is unknown (crash mid-upload) is resolved by listing recent uploads
  and matching the title and duration before anything is re-sent.
- Credentials come from files or environment variables named in the profile, never from the profile itself, and are
  never printed.
- New platforms implement the same **Publisher** interface with draft or private as the default.

## Alternatives considered
- **Publish at the end of `run` behind a flag**: one command, but one typo from a public upload. Rejected.
- **Retry blindly on error**: duplicates. Rejected.

## Consequences
- Tests cover: privacy omitted never happens, read-back mismatch fails, public without the flag is refused, a retried
  intent does not upload twice.
