# plan

**Layer:** words

## What it does

Decides the chapters of the video and a short topic line. Rules always run first: a chapter starts about every `chapter_every` seconds of kept speech, snapped to a sentence start, and is titled with a short phrase from its first sentences. The topic is the best phrase of the whole transcript. Then the model tier may propose chapters and a topic instead (see [models](../models.md#text-model-tier)): a local server first, a hosted provider only when you configured one. The model only picks sentence ids and wording. Code supplies every timestamp, checks every proposal, and keeps the rules result when no tier gives a valid one.

### Rules titles are real phrases

A rules topic or chapter title is always a contiguous span of the transcript, never a list of frequent words:

- Sentences are split into clauses at punctuation and at joining words (and, but, so, when, how, what ...). A span never crosses a filler such as "um".
- A topic is 3 to 8 words (a chapter title 2 to 6), with a content word at both ends: no dangling "the", "of", "what" or "have". At least half the words are content words, and no word repeats twice in a row.
- Spans are scored by how often their content words recur in the transcript, with a bonus for a span that opens a clause or follows "the", "of", "about" and similar words (likely a noun phrase).
- When nothing qualifies, the topic is empty and a chapter is titled `Part <n>`. The package stage then shows a neutral title, never nonsense.

English function words only: other languages still get transcript spans, with weaker edge trimming.

## v0.1 status

**Simple.** Rule-based chapters and phrase titles, plus model proposals from the text tier, validated by code. Hook and structure planning (which opening to lead with, which sections to reorder or trim) is on the roadmap. The planner never reorders footage in v0.1.

## Why this tool

Deterministic code first, because a model that sets timestamps will sometimes get them wrong. A model answer must match a JSON schema, use only kept sentence ids, each once and in order, and every chapter title (1 to 6 words) and the topic (3 to 8 words) must end on a content word, or it is rejected after one repair round and the next tier, or the rules result, is used. The `cut` stage then maps chapters to output time and checks them against the platform's rules (first chapter at 0:00, at least 3 chapters, each at least 10 seconds).

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| Local LLM through llama.cpp server | MIT runtime; weights per model | Optional, any OpenAI-compatible endpoint. |
| A hosted model (OpenAI or Anthropic API) | service terms | Optional through `llm.provider`. |
| Hard-coded model planning (no validation) | n/a | Not used; code-side validation is a design rule. |

## Profile keys it reads

`[plan]`, `[llm]` and `retakes.enabled`.

| Key | Default | Meaning |
|---|---|---|
| `plan.chapters` | `true` | Build chapters. |
| `plan.chapter_every` | `120.0` | Rule-based chapters: target spacing in seconds. |
| `plan.chapter_min_gap` | `10.0` | Minimum seconds between chapters (YouTube needs 10). Also read by `cut`. |
| `plan.min_chapters` | `3` | Fewer chapters than this means none are published (YouTube needs 3). Also read by `cut`. |
| `plan.llm` | `true` | Let the model tier propose 3 to 8 chapters and a topic. With nothing detected or configured, the rules result is used. |
| `llm.*` | see [models](../models.md#text-model-tier) | Tier settings: `provider` (`auto` by default), `base_url`, `detect`, `local_urls`, `local_model`, `detect_timeout`. |

## Inputs and outputs

- Input: `work/sentences.json`, `work/flags.json` (flagged sentences are left out of the chapter choice).
- `work/plan.json`: `{chapters: [{id, title}], source, topic, topic_source, topic_why, text_tier, keywords}`. `source` is `edits.json`, `rules`, `llm` or `disabled`. `topic_source` is `rules`, `local`, `hosted` or `none`. `text_tier` is `{tier, why, attempts}`: which tier produced the chapters, why, and one record per model tier asked (`tier`, `why`, `ok`, `error`, never a key).
- `work/plan_llm.json`: the validated model answer and its `tier`, when one was used.
- Events: a `decided` event for the chapter titles and one for the topic line, each naming the tier and the reason.

The stage key holds the resolved local endpoint when `plan.llm` is on, so starting a local server re-runs `plan`.

## GPU and hardware

CPU only. The optional LLM runs wherever you host it.

## How to drive it

```
rushes run <take> --profile talking-head --only plan
rushes run <take> --profile talking-head --set plan.chapter_every=90 --only plan cut
rushes run <take> --profile talking-head --set llm.provider=openai-compatible --set llm.base_url=http://127.0.0.1:8080/v1 --only plan
rushes run <take> --profile talking-head --set llm.provider=none --only plan     # rules only
```

To set chapters by hand, write them in `edits.json` in the take folder. Ids are sentence ids from `work/transcript.txt`:

```json
{"chapters": [{"id": 0, "title": "Intro"}, {"id": 18, "title": "The setup"}, {"id": 40, "title": "Results"}]}
```

When `chapters` is present in `edits.json` it wins over rules and the model.

## How to update the tool

Registry ids: `local-llm-via-llama-cpp-server`, `opentimelineio` (timeline export is done by `cut`).

```
rushes deps check local-llm-via-llama-cpp-server
```
