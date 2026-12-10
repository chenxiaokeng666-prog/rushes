# Source record: `<example slug>`

Use this template before adding an example manifest. Example media stays outside git; only this record, `media.toml`,
the profile and small expected JSON artifacts belong in the repository.

## Source and licence

- Source page: `<public source URL>`
- Licence: `<SPDX identifier>`
- Licence page: `<licence URL>`
- Attribution line: `<exact line to show beside every published example>`
- Redistribution: `<whether the licence permits a release-asset mirror>`

Record any source-page statements needed to establish the licence. Do not put credentials, signed URLs, tracking
parameters or personal contact details here.

## Files

| File | Bytes | SHA-256 | Official URL | Mirror |
|---|---:|---|---|---|
| `<file>` | `<size>` | `<64 lowercase hex characters>` | `<https URL>` | `<https URL or none>` |

The corresponding `media.toml` is:

```toml
licence = "<SPDX identifier>"
attribution = "<exact attribution line>"

[[files]]
name = "<plain file name>"
url = "<official public https URL>"
# mirror = "<optional public https URL>"
size = 0 # exact bytes; replace this placeholder
sha256 = "<64 lowercase hex characters>"
```

Review the downloaded bytes and licence before changing either `size` or `sha256`.
