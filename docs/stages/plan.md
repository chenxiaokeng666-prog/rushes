# plan

**Layer:** words

## What it does

Decides the chapters of the video and a short topic line. Rules always run first: chapters start where the topic changes, about one per `chapter_every` seconds of kept speech, at sentence starts, and each is titled with a short phrase of its own. The topic is the best phrase of the whole transcript. Then the model tier may propose chapters and a topic instead (see [models](../models.md#text-model-tier)): a local server first, a hosted provider only when you configured one. The model only picks sentence ids and wording. Code supplies every timestamp, checks every proposal, and keeps the rules result when no tier gives a valid one.

### Rules chapters start at topic changes

At every kept sentence start, `plan` compares the content words of the speech before it with the speech after it
(a window of `chapter_every / 3` seconds, 15 to 60 s; one minus their cosine similarity, TextTiling style) and adds a
bonus for a long pause before the sentence (an interviewer's question, a cut card). It asks for about
`kept speech / chapter_every` chapters and takes the sentence starts with the biggest changes, nearest the even split
on ties, keeping every chapter at least `max(chapter_min_gap, chapter_every / 3)` long (the first and the last too).
The first chapter is the first kept sentence, titled "Intro". `cut` then applies YouTube's rules: first at 0:00, at
least 3 chapters, each at least `chapter_min_gap` long, or none are published. A chapter title is the best phrase of
the chapter itself, scored by the words that chapter keeps coming back to.

A model, when one answers, is asked for chapters at topic changes as well; its chapter starts must be at least
`chapter_min_gap` apart.

### Sentence salience

`plan` also writes `work/salience.json` (`rushes.salience/1`): for every kept sentence a `score` (0-1), one `reason`
and the `cues` behind it, so later stages (camera moves) act only on what is said.

| Reason | Rules cue |
|---|---|
| `number` | a figure, year, percentage or quantity word |
| `turn` | "but", "however", "turns out", "actually", "instead" ... |
| `emphasis` | a superlative or intensifier ("most", "biggest", "never", "really important"), an exclamation |
| `punchline` | the sentence that ends a topic (the last before a chapter, or the last of the video) |
| `key_point` | a signposted point ("the point is", "that's why") or a sentence dense in the transcript's keywords |
| `none` | score under 0.15 |

With a model, its picks (id, score 0-1, reason) replace the rules entry for those sentences; every other sentence
keeps its rules score capped at 0.4, so the picks stand out. A pick for an unknown or cut sentence, a score outside
0-1 or an unknown reason is dropped and listed in `dropped`. `source` is `rules`, `local` or `hosted` for the file
and for each sentence. Fragments and fillers ("um, okay") score near zero.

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
- `work/salience.json` (`rushes.salience/1`): `{source, why, dropped, sentences: [{id, score, reason, cues, source}]}`,
  ids are take sentence ids; cut sentences are left out.
- Log: which server and model produced the chapters (`plan: chapters and topic from the local tier at <url> (model
  <m>)`), or why the rules result was used.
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
