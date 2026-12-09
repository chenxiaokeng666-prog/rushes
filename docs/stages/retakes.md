# retakes

**Layer:** words

## What it does

Flags sentences that should not reach the edit: dropped takes (the speaker said it again, so the last take wins), pure-filler sentences, talk aimed at the editor ("let me say that again"), and optionally short fragments. Flags are deterministic. An optional language model can add more flags, but it can only add: it never removes a flag the code set.

## v0.1 status

**Full.** The deterministic detector and the optional LLM pass are both in. On the roadmap: CrisperWhisper as an opt-in plugin, so that spoken fillers ("um", "uh") appear in the transcript verbatim. Its weights are non-commercial, so it is never a default.

## Why this tool

Plain code, no external model needed. A sentence counts as a dropped take when one of the next two sentences opens with at least `min_shared_words` identical words and the restart is at least as long (or the shared run covers half of the first sentence). Filler sentences are those made only of filler words. Editor talk is matched by regexes.

This is deliberate: the model is only a helper, and every LLM answer is checked against a JSON schema and against the known sentence ids before it is used. If the model fails, the deterministic flags stay.

Alternatives:

| Tool | Licence | Note |
|---|---|---|
| A local LLM (llama.cpp server with an Apache-licensed model) | MIT runtime; weights per model | Used as the optional helper through any OpenAI-compatible endpoint. |
| CrisperWhisper | Weights CC-BY-NC-4.0 | Plugin only. Roadmap. |
| Other open retake removers | various | Used as reference only. |

## Profile keys it reads

`[retakes]` and `[llm]`.

| Key | Default | Meaning |
|---|---|---|
| `retakes.enabled` | `true` | Detect and cut retakes, false starts, filler and editor talk. When false, nothing is flagged. |
| `retakes.min_shared_words` | `3` | A sentence restarted by one of the next two with at least this many identical opening words is a dropped take. |
| `retakes.filler_words` | um, uh, erm, ah, hmm, so, yeah, okay, ok, like, you, know, right, well, and | Words that make a sentence pure filler when it has nothing else. |
| `retakes.editor_phrases` | regexes such as `\bscratch that\b`, `\btake two\b` | Talk aimed at the editor; matching sentences are cut. |
| `retakes.cut_fragments` | `false` | Also cut 1 to 3 word fragments that do not end a sentence. |
| `retakes.llm` | `false` | Ask the configured LLM to flag false starts, tangents, asides and filler too. |
| `llm.provider` | `"none"` | `none`, `openai-compatible`, `openai` or `anthropic`. |
| `llm.base_url`, `llm.model`, `llm.api_key_env`, `llm.timeout`, `llm.max_tokens` | see [profile reference](../profile-reference.md) | Provider settings. Keys are read from the named environment variable, never from the profile. |

## Inputs and outputs

- Input: `work/sentences.json`.
- `work/flags.json`: `{schema, flags: {"<sentence id>": ["retake", "filler", "editor", "fragment", "false_start", "tangent", "aside_to_editor"]}}`, only for flagged sentences.

The `cut` stage drops every flagged sentence unless `edits.json` lists it under `keep`.

## GPU and hardware

CPU only. The optional LLM runs wherever you host it.

## How to drive it

```
rushes run <take> --profile talking-head --only retakes
rushes run <take> --profile talking-head --set retakes.enabled=false
rushes run <take> --profile talking-head --set retakes.min_shared_words=4 --only retakes
rushes run <take> --profile talking-head --set llm.provider=openai-compatible --set retakes.llm=true --only retakes
```

To rescue a sentence that was flagged wrongly, put its id in `edits.json` under `keep`. To remove one the detector missed, put it under `cut`.

## How to update the tool

Registry ids: `retake-false-start-detector` (built into Rushes, nothing to update separately), `local-llm-via-llama-cpp-server`, `crisperwhisper` (plugin, roadmap).

```
rushes deps check local-llm-via-llama-cpp-server
```
