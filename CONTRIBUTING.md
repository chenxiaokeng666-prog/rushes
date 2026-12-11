# Contributing to Rushes

Thanks for helping. Rushes is glue and judgement on top of mature open-source tools, so the most valuable
contributions are usually small and concrete.

## Where to start

- Browse issues labelled **good first issue**; each
  one names the files and says how to test it. Comment on the issue to claim it.
- Questions, ideas and "is this a bug?" go to the repository's **Discussions** tab
  first. Open an issue with a template once it is a concrete bug or request.
- Other welcome contributions: **a profile** for a video type you make (`src/rushes/data/profiles/`, with a line in its
  `changelog`), **a tool adapter** behind an existing stage (a new `engine` value, with a registry entry and a test),
  **a QA gate** that turns a review comment into code, and **docs** for a stage you know well.
- Please read the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately, see
  [SECURITY.md](SECURITY.md).

## Ground rules

- **Deterministic first.** If code can decide it, code decides it. LLM calls go through `rushes.llm.ask_json` with a
  schema and a code check, and every stage must work with `[llm] provider = "none"`.
- **Licences.** Core dependencies are MIT, BSD, Apache-2.0, ISC or similar. GPL tools are called as separate programs,
  never imported. GPL/AGPL libraries, source-available code and non-commercial weights are opt-in plugins only, never
  vendored, never a default, and flagged in `components/registry.yaml`.
- **Media.** Only CC0 or public-domain media in the repository, with a MANIFEST.md recording source and licence. No
  footage of identifiable people without a written release.
- **No secrets, personal paths or hostnames** in code, docs, tests or fixtures. `scripts/scrub_check.sh` runs in CI.
- **Publishing stays safe.** Anything that uploads defaults to private and reads the privacy back.

## Development setup (about 10 minutes)

You need Git, Python 3.11 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/) and `ffmpeg` (with
`ffprobe`) on your `PATH`. Install ffmpeg with `sudo apt install ffmpeg` (Debian/Ubuntu), `brew install ffmpeg-full`
(macOS; it is keg-only, so add `$(brew --prefix ffmpeg-full)/bin` to your `PATH`, see the README's Install section) or
`winget install Gyan.FFmpeg` (Windows).

```bash
git clone <this repository or your fork> && cd rushes
uv sync --group dev --extra asr    # dev tools live in a dependency group, not an extra; asr is optional
uv run rushes --version            # prints "rushes <version>"
uv run rushes doctor               # what ffmpeg, GPUs and optional tools were found
```

`rushes doctor` reporting some optional tools as missing is normal; the tests do not need them.

Run the checks CI runs (the same commands, in the order CI runs them):

```bash
uv run ruff check src tests
uv run ruff format --check src tests     # `uv run ruff format src tests` to fix
uv run ty check src                      # type check; non-blocking in CI for now
uv run pytest -q -n auto                 # parallel; one end-to-end run on the CC0 sample take per session (needs ffmpeg)
scripts/scrub_check.sh
uvx prek install                         # optional: run ruff and the scrub check on every commit (prek.toml)
```

While you work, run only what you touched, for example `uv run pytest -q tests/test_profiles.py` or
`uv run pytest -q -k captions`. The full suite takes several minutes on a laptop.

To see the tool work end to end, run the 51-second CC0 sample take (renders a video, about a minute on a laptop CPU;
use `rushes run ... --profile talking-head`, the result lands in `examples/sample-take/_rushes/talking-head/`, see
[the tutorial](docs/tutorials/first-video.md)).

After changing `src/rushes/schema.py`, regenerate the schema and reference:

```bash
uv run rushes profile schema > src/rushes/data/schema/profile.schema.json
uv run rushes profile schema --markdown > docs/profile-reference.md
```

After changing `components/registry.yaml`: `uv run rushes deps docs`.

## Commits and pull requests

Commit subjects and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/): `type(scope): subject`,
for example `fix(captions): keep cards clear of the chapter strip` or `docs(contributing): add the dev setup`. Common
types are `feat`, `fix`, `docs`, `test`, `refactor`, `perf` and `chore`; the scope is a stage, component or area
(`cut`, `captions`, `ui`, `profiles`, `worker`). Use the imperative mood, lower case, no trailing full stop.

One topic per PR, tests for behaviour changes, docs updated, a line in `CHANGELOG.md` under `[Unreleased]` for anything a
user would notice, CI green. Describe what you verified. By contributing you agree your work is licensed under
Apache-2.0.
