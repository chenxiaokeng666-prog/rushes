# scan

**Layer:** safety

## What it does

Looks for secrets and personal data in what the edit keeps, before any picture work is done. It checks the kept transcript for API keys, tokens, private keys, spoken passwords, e-mail addresses, phone numbers and card numbers, plus any words you add. It can also OCR kept frames to catch a key or address shown on screen. What happens on a hit is a profile choice: fail, warn, or cut the sentence.

## v0.1 status

**Simple.** Built-in regular expressions, gitleaks when it is installed, and optional RapidOCR on kept frames. Microsoft Presidio for named-entity personal data (names, addresses) is on the roadmap. OCR looks at one frame every 3 seconds of kept footage, so a secret shown for less than that can be missed.

## Why this tool

- **Built-in patterns** cover common token formats and are always available. Card numbers are Luhn-checked to avoid false hits.
- **gitleaks** (MIT) adds a large maintained rule set, run on the text through standard input.
- **RapidOCR** (Apache-2.0, ONNX) reads on-screen text without a cloud service.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| Presidio analyzer | MIT | Roadmap: PII entities in transcript and OCR text. |
| Tesseract | Apache-2.0 | OCR fallback. |
| TruffleHog | AGPL-3.0 | Not used: AGPL, and it verifies secrets over the network. |

## Profile keys it reads

The whole `[scan]` section.

| Key | Default | Meaning |
|---|---|---|
| `scan.enabled` | `true` | Scan the kept transcript before any picture work. |
| `scan.secrets` | `true` | API keys, tokens, private keys, passwords (built-in patterns, plus gitleaks when installed). |
| `scan.pii` | `true` | E-mail addresses, phone numbers, card numbers. |
| `scan.words` | `[]` | Extra words or phrases that must not be published (regexes, case-insensitive). |
| `scan.ocr` | `false` | Also OCR kept frames (needs `pip install "rushes[ocr]"`). |
| `scan.on_hit` | `"fail"` | `fail` stops the run before render. `warn` reports and continues. `cut` drops the sentence, rebuilds the EDL and continues. |

## Inputs and outputs

- Input: `work/edl.json`, `work/sentences.json`.
- `work/scan.json`: `{enabled, policy, hits, review}`. Each hit has a kind (`secret`, `pii`, `word`), the rule name, the matched text, and the sentence id or source time.
- With `on_hit = "cut"` the stage rewrites `work/edl.json` without the hit sentences.
- `work/scan_frames/` holds the frames used for OCR.

`qa` fails the `scan_clean` gate when `review` is not empty. Matched secrets are written to `work/scan.json`, so treat the work folder as sensitive.

## GPU and hardware

CPU in v0.1. OCR runs on the default ONNX Runtime provider. The hardware table lists ONNX backends for this stage (cuda, rocm, directml, metal, openvino, cpu), but the stage does not select among them yet.

## How to drive it

```
rushes run <take> --profile talking-head --only scan
rushes run <take> --profile talking-head --set scan.on_hit=cut --only cut scan
rushes run <take> --profile screen-tutorial --set scan.ocr=true --only scan
rushes run <take> --profile talking-head --set 'scan.words=["project falcon"]' --only scan
```

When the stage fails, it names the hit and the sentence id. Add the id to `edits.json` in the take folder, then re-run:

```json
{"cut": [27]}
```

`cut` runs again because its cache key includes `edits.json`, then `scan` checks the new edit.

## How to update the tool

Registry ids: `gitleaks`, `rapidocr`, `microsoft-presidio` (roadmap).

```
rushes deps check gitleaks rapidocr
rushes deps bump gitleaks
```
