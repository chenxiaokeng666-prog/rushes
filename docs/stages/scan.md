# scan

**Layer:** safety

## What it does

Looks for secrets and personal data in what the edit keeps, before any picture work is done. It checks the kept transcript for API keys, tokens, private keys, spoken passwords, e-mail addresses, phone numbers and card numbers, plus any words you add. It can also OCR kept frames to catch a key or address shown on screen. What happens on a transcript hit is a profile choice: fail, warn, or cut the sentence. A hit found on screen is blurred in the render instead of failing the run (`scan.redact`), and you can add your own blur boxes in `edits.json`.

## v0.1 status

**Simple.** Built-in regular expressions, gitleaks when it is installed, and optional RapidOCR on kept frames. Microsoft Presidio for named-entity personal data (names, addresses) is on the roadmap. OCR looks at one frame every 3 seconds of kept footage, so a secret shown for less than that can be missed. A hit is blurred from the sample before it to the sample after it (3 s either side), so text that appears or goes away between two samples is still covered; the cost is some extra blur around it.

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
| `scan.redact` | `true` | An on-screen hit (OCR) is blurred in the render and listed in `qa.json` (masked) instead of failing the run. With `false` an OCR hit fails the run like a transcript hit. |
| `scan.redact_pad` | `0.01` | Margin added around a blurred OCR hit, as a share of the frame. |
| `scan.on_hit` | `"fail"` | `fail` stops the run before render. `warn` reports and continues. `cut` drops the sentence, rebuilds the EDL and continues. |

## Inputs and outputs

- Input: `work/edl.json`, `work/sentences.json`.
- `work/scan.json`: `{enabled, policy, hits, review}`. Each hit has a kind (`secret`, `pii`, `word`), the rule name, the matched text, and the sentence id or source time.
- With `on_hit = "cut"` the stage rewrites `work/edl.json` without the hit sentences.
- `work/redact.json`: `{boxes: [{rush, t0, t1, x, y, w, h, origin}]}`. Boxes are normalised to the source frame; `t0`/`t1` are **output** seconds (source time mapped through the EDL, so a hit that spans a cut becomes one box per kept piece). `origin` is `ocr` or `edits`. OCR boxes are padded by `scan.redact_pad`; boxes from `edits.json` are used as given.
- `work/scan.json` also has `redacted`: the blurred hits with their rule and a masked match (the fixed placeholder `[masked]`: neither text nor length); the secret text is not written for them. `qa` lists them under `info.redactions`.
- `work/scan_frames/` holds the frames used for OCR.

`qa` fails the `scan_clean` gate when `review` is not empty. Matched secrets are written to `work/scan.json`, so treat the work folder as sensitive.

## Manual redaction boxes

Add `redact` to `edits.json` (source seconds, normalised box). They are blurred even when OCR is off, and are used as given (no pad):

```json
{"redact": [{"rush": "main", "t0": 12.0, "t1": 15.5, "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.05}]}
```

Only the main rush is blurred (`rush` is `main`, `primary` or the file name); boxes for other rushes are skipped with a note. v1 and v2 edits files both load.

The render blurs each box per window (see [render](render.md)): the region is shrunk 24 times, scaled back up and Gaussian-blurred, on the source picture before the picture plan and the fit (so pad, crop and the blurred-fill background all carry it), and so before graphics and captions: captions stay the last burned layer. Shorts apply the same boxes on their own frames, before their captions. Redaction boxes are not entries in the overlay manifest: captions may sit over a blurred region.

Limits: on-screen redaction needs `scan.ocr = true`; a secret spoken in the transcript is not blurrable and still follows `scan.on_hit`. A secret split over two OCR lines has no box and still fails. The blur box is the text's place on the sampled frame: text that moves or scrolls (a terminal scrolling, a window being dragged) can leave the box between samples and stay sharp, so check such takes by eye or add manual boxes.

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
