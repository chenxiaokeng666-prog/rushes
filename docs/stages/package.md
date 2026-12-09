# package

**Layer:** derived

## What it does

Builds the upload metadata from the passed master: a title (chosen from scored variants), a description with chapters and links, tags, and the status block with privacy set explicitly. It also writes the short text options the thumbnail stage can use. Every string is checked against platform rules and your banned-word list before the stage succeeds.

## v0.1 status

**Simple.** Deterministic title fallback, scoring, chapters, tags and validation are complete. The optional language model writes title variants, a description lead, tags and thumbnail text, and its output is validated by code. Keyword research and a richer packaging planner are on the roadmap.

## Why this tool

- Code builds everything that has a rule: chapters (the model never supplies timestamps), field limits, the privacy field, proper-name spelling.
- Titles are scored by code: length (40 to 70 characters is best), a transcript keyword in the first 40 characters, no question-mark ending, no shouting caps, no weak patterns such as "tutorial", "update", "part 2" or a year. The highest score wins.
- The model, if enabled, must return JSON that fits a schema, with titles within `title_max`, no banned text, and no `<` or `>`. If it fails, deterministic copy is used.
- YouTube field rules enforced: title 1 to 100 characters, description at most 5,000, tags at most 500 characters in total, no `<` or `>`. The stage fails when a rule or a banned word is hit.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| Local LLM through llama.cpp server | MIT runtime; weights per model | Optional, any OpenAI-compatible endpoint. |
| YouTube search-suggest endpoint | unofficial | Possible keyword hint on the roadmap; use only as a hint. |
| Paid keyword tools | commercial | Not used. |

## Profile keys it reads

`[package]`, `[llm]`, `brand_values`, `publish`, `lint`, `platforms`. It also uses `thumbnails.max_words`.

| Key | Default | Meaning |
|---|---|---|
| `package.llm` | `false` | Ask the LLM for title variants, a description lead and tags (all validated). |
| `package.title` | `""` | Fixed title; overrides generated titles. `{topic}` and `{take}` are substituted. |
| `package.description` | `"{lead}\n\n{chapters}\n\n{links}\n\n{credits}\n\n{hashtags}"` | Description template. |
| `package.tags` | `[]` | Tags always added. |
| `package.hashtags` | `[]` | Hashtags always added (at most 3 are used). |
| `package.category` | `"22"` | Platform category id (22 People and Blogs, 27 Education, 28 Science and Technology, 20 Gaming). |
| `package.language` | `"en"` | Default language of the metadata. |
| `package.title_max` | `100` | Maximum title length. |
| `publish.privacy` | `"private"` | Written to the status block. |
| `publish.made_for_kids`, `publish.synthetic_media`, `publish.paid_placement` | `false` | Declarations written to the metadata. |
| `publish.publish_at` | `""` | ISO 8601 time for a scheduled publish. |
| `publish.playlist` | `""` | Playlist id. |
| `brand_values.links`, `brand_values.credits` | from the brand file | Fill `{links}` and `{credits}`. |
| `lint.banned`, `lint.proper` | `[]`, `{}` | Banned text fails the stage; `proper` fixes spelling in title and description. |

## Inputs and outputs

- Input: `work/edl.json`, `work/words_out.json`, `work/plan.json`, `out/qa.json`.
- `out/meta.json`: the upload body (snippet, status, paid placement declaration, playlist, chapters, file paths).
- `out/description.txt`: title and description as plain text for review.
- `work/titles.json` (`{schema, items: [...]}`): every title candidate with its score and reasons.
- `work/thumb_text.json` (`{schema, items: [...]}`): thumbnail text options (from the model, filtered for length and overlap with the title).
- `work/copy.json`: the raw model answer, when one was used.

## GPU and hardware

CPU only. The optional LLM runs wherever you host it.

## How to drive it

```
rushes run <take> --profile talking-head --only package
rushes run <take> --profile talking-head --set package.title='How I set up {topic}' --only package
rushes run <take> --profile talking-head --set package.llm=true --set llm.provider=openai-compatible --only package
rushes run <take> --profile talking-head --set 'package.tags=["home server","self hosted"]' --only package
```

Review `out/description.txt` before you publish. `package` never uploads anything.

## How to update the tool

Registry ids: `local-llm-via-llama-cpp-server`, `chapter-copy-generator` (built into Rushes), `youtube-search-suggest-keyword-probe` (roadmap).

```
rushes deps check local-llm-via-llama-cpp-server
```
