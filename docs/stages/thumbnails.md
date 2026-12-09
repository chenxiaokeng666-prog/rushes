# thumbnails

**Layer:** derived

## What it does

Picks the sharpest, best-exposed real frames from the kept footage, crops them to thumbnail size, adds short text if there is any, and scores each candidate against fixed legibility rules. Thumbnails always come from real frames of the video. No faces are generated.

## v0.1 status

**Simple.** Frame picker, text layout and scorecard. On the roadmap: a subject cut-out (BiRefNet through rembg with an explicit model) so text can sit behind the person, and HTML templates rendered headless with Playwright for richer layouts.

## Why this tool

- Candidate frames are sampled across kept pieces. Each is scored by sharpness (variance of a Laplacian) and exposure (distance of the mean brightness from mid-grey). The top frames win, at least 5 seconds apart.
- **Pillow** (HPND) draws the text: uppercase, white with a dark outline, plus a short accent bar.
- The scorecard checks that the word count is within `max_words`, that the text contrast against the frame is at least 3:1 (WCAG formula), and that the text would still be at least 9 pixels tall at 168 x 94 (feed size).
- Text comes from `thumbnails.text`. With `auto`, it uses the model's thumbnail text from `package`, or the title itself if it is short enough.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| BiRefNet via rembg | MIT | Roadmap: cut-out. Use an explicit model, never the rembg default. |
| Playwright | Apache-2.0 | Roadmap: HTML and CSS templates. |
| MediaPipe | Apache-2.0 | Roadmap: pick frames by facial expression. |
| Real-ESRGAN (ncnn) | MIT | Optional upscale for backgrounds and screenshots only; never faces. |
| DeepGaze IIE | No licence found | Plugin only (saliency scoring). |

## Profile keys it reads

`[thumbnails]` and `brand_values`.

| Key | Default | Meaning |
|---|---|---|
| `thumbnails.count` | `3` | Number of candidates. 0 writes an empty list. |
| `thumbnails.width` | `1280` | Thumbnail width. |
| `thumbnails.height` | `720` | Thumbnail height. |
| `thumbnails.text` | `"auto"` | A fixed string, `auto`, or `""` for no text. |
| `thumbnails.max_words` | `4` | Maximum words of text. |
| `brand_values.font`, `font_dir`, `accent_color` | from the brand file | Font and accent colour for the text. |

## Inputs and outputs

- Input: `work/edl.json`, `work/ingest.json`, `out/meta.json`, and `work/thumb_text.json` when present.
- `out/thumbnail_1.jpg`, `out/thumbnail_2.jpg`, ...: the candidates.
- `out/thumbnails.json`: `{schema, items: [...]}`, one card per file with source time, sharpness, exposure, word count, contrast, text height at feed size, and `pass`.

`package` points `meta.json` at `out/thumbnail_1.jpg`, and `rushes publish` uploads it. Look at the other candidates and the scorecard before publishing, and copy your pick over `thumbnail_1.jpg` if you prefer another.

## GPU and hardware

CPU in v0.1. The hardware table lists ONNX backends for this stage (cuda, rocm, directml, metal, openvino, cpu) for the planned cut-out model, but nothing uses them yet.

## How to drive it

```
rushes run <take> --profile talking-head --only thumbnails
rushes run <take> --profile talking-head --set thumbnails.count=6 --only thumbnails
rushes run <take> --profile talking-head --set thumbnails.text='Home server tour' --only thumbnails
rushes run <take> --profile talking-head --set thumbnails.text= --only thumbnails
```

## How to update the tool

Registry ids: `thumbnail-scorecard` (built into Rushes), `birefnet`, `playwright`, `mediapipe`, `real-esrgan-ncnn-vulkan`, `deepgaze-iie` (plugin).

```
rushes deps check birefnet playwright
rushes deps bump playwright
```
