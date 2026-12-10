# package

**Layer:** derived

## What it does

Builds the upload metadata from the passed master: a title (chosen from scored variants), a description with chapters and links, tags, and the status block with privacy set explicitly. It also writes the short text options the thumbnail stage can use. Every string is checked against platform rules and your banned-word list before the stage succeeds.

## v0.1 status

**Simple.** Deterministic title fallback, scoring, chapters, tags and validation are complete. The model tier (a local server first, then a hosted provider only when configured; see [models](../models.md#text-model-tier)) writes title variants, a description lead, tags and thumbnail text, and its output is validated by code.

### Title without a model

The deterministic title, in order:

1. `package.title`, when set.
2. The plan topic, when it is a phrase (see [plan](plan.md#rules-titles-are-real-phrases)), keeping the tier that
   produced it, else the best transcript phrase.
3. Only when the transcript gives no phrase: the take folder name, when it reads like a title a person chose (spaces
   and some capitals, two or more words, no label word such as test, take, untitled, draft, raw, final, clip, copy or
   export, no date or version number). `take_03` or `Project test` never becomes a title.
4. `Untitled video`.

Model titles are scored together with it; `Untitled video` is only a candidate when there is nothing else. Keyword research and a richer packaging planner are on the roadmap.

## Why this tool

- Code builds everything that has a rule: chapters (the model never supplies timestamps), field limits, the privacy field, proper-name spelling.
- Titles are scored by code: length (40 to 70 characters is best), a transcript keyword in the first 40 characters, no question-mark ending, no shouting caps, no weak patterns such as "tutorial", "update", "part 2" or a year. The highest score wins.
- The model, if a tier answers, must return JSON that fits a schema with at least one usable title and no banned text. Each title must be 3 to 14 words within `title_max`, end on a content word, and hold no `<`, `>` or URL; each thumbnail text 1 to `thumbnails.max_words` words with the same checks. Bad items are dropped and listed in `copy.json` `dropped_titles`. A reply with no usable title is repaired once, then the next tier, or deterministic copy, is used.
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
| `package.llm` | `true` | Let the model tier propose title variants, a description lead, tags and thumbnail text (all validated). With nothing detected or configured, deterministic copy is used. |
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
- `work/titles.json` (`{schema, items: [...]}`): every title candidate with its score, reasons and `tier` (`local`, `hosted`, `rules`, `folder`, `profile` or `neutral`).
- `work/thumb_text.json` (`{schema, items: [...]}`): thumbnail text options: the model's (filtered for phrase, length and overlap with the title), else the title when it fits in `thumbnails.max_words`, else a short transcript phrase, else none.
- `work/copy.json`: always written. The validated model answer when one was used, plus `text_tier` (`{tier, why, attempts}`), `title_source` and `thumb_source` (`{tier, why}`): which tier produced the text and why.
- Events: a `decided` event for the title (with every candidate and score) and one for the thumbnail text.
- Log: which server and model wrote the copy, or why the rules title was used.

The stage key holds the resolved local endpoint when `package.llm` is on, so starting a local server re-runs `package`.

## GPU and hardware

CPU only. The optional LLM runs wherever you host it.

## How to drive it

```
rushes run <take> --profile talking-head --only package
rushes run <take> --profile talking-head --set package.title='How I set up {topic}' --only package
rushes run <take> --profile talking-head --set llm.provider=openai-compatible --set llm.base_url=http://127.0.0.1:8080/v1 --only package
rushes run <take> --profile talking-head --set 'package.tags=["home server","self hosted"]' --only package
```

Review `out/description.txt` before you publish. `package` never uploads anything.

## How to update the tool

Registry ids: `local-llm-via-llama-cpp-server`, `chapter-copy-generator` (built into Rushes), `youtube-search-suggest-keyword-probe` (roadmap).

```
rushes deps check local-llm-via-llama-cpp-server
```
