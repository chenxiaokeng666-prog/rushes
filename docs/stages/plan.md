# plan

**Layer:** words

## What it does

Decides the chapters of the video and a short topic line. By default chapters come from rules: a chapter starts about every `chapter_every` seconds of kept speech, snapped to a sentence start, with a plain title taken from that sentence. An optional language model can choose the chapter sentences and titles instead. The model only picks sentence ids and wording. Code supplies every timestamp and enforces the rules.

## v0.1 status

**Simple.** Rule-based chapters plus optional LLM titles, validated by code. Hook and structure planning (which opening to lead with, which sections to reorder or trim) is on the roadmap. The planner never reorders footage in v0.1.

## Why this tool

Deterministic code first, because a model that sets timestamps will sometimes get them wrong. The LLM answer must match a JSON schema, use only kept sentence ids, and be in order, or it is rejected and the rule-based chapters are used. The `cut` stage then maps chapters to output time and checks them against the platform's rules (first chapter at 0:00, at least 3 chapters, each at least 10 seconds).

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
| `plan.llm` | `false` | Ask the configured LLM for 3 to 8 chapters and a topic. |
| `llm.*` | see [retakes](retakes.md) | Provider settings. |

## Inputs and outputs

- Input: `work/sentences.json`, `work/flags.json` (flagged sentences are left out of the chapter choice).
- `work/plan.json`: `{chapters: [{id, title}], source, topic, keywords}`. `source` is `edits.json`, `rules`, `llm` or `disabled`.
- `work/plan_llm.json`: the raw model answer, when one was used.

## GPU and hardware

CPU only. The optional LLM runs wherever you host it.

## How to drive it

```
rushes run <take> --profile talking-head --only plan
rushes run <take> --profile talking-head --set plan.chapter_every=90 --only plan cut
rushes run <take> --profile talking-head --set plan.llm=true --set llm.provider=openai-compatible --only plan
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
