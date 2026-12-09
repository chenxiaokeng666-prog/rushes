# skills

Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), **plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).

## auto-editor official skills

- **Tier:** core
- **Licence:** Unlicense
- **Pinned:** `9974393`  **Update source:** `github-commits:WyattBlue/auto-editor`
- **Repo:** https://github.com/WyattBlue/auto-editor  **Home:** https://auto-editor.com
- **Install:** `vendored in skills/auto-editor (commit 9974393)`
- **Used by:** cut  **Formats:** all  **Hardware:** cpu
- **Fallback:** n/a

Accurate CLI procedure from the tool's author. Best vendorable skill found.

## HyperFrames skills (hyperframes, hyperframes-cli, hyperframes-registry; .agents motion-doctrine, captions-overlay)

- **Tier:** core (flags: telemetry, cloud-key)
- **Licence:** Apache-2.0
- **Pinned:** `ac281ee`  **Update source:** `github-commits:heygen-com/hyperframes`
- **Repo:** https://github.com/heygen-com/hyperframes  **Home:** https://hyperframes.heygen.com
- **Install:** `vendored in skills/hyperframes without media-use, reverse-any-video, cloud/feedback references (commit ac281ee)`
- **Used by:** motion, captions  **Formats:** all  **Hardware:** cpu
- **Fallback:** Remotion skills (reference)

Deep (87 files in hyperframes) with scripts and tests.

## Remotion official skills

- **Tier:** reference (flags: no-licence, source-available)
- **Licence:** no LICENSE in the skills repo; Remotion engine source-available
- **Pinned:** `95b307d (2026-12-07; mirrors @remotion/skills 4.0.549)`  **Update source:** `npm:@remotion/skills`
- **Repo:** https://github.com/remotion-dev/skills  **Home:** https://www.remotion.dev/skills
- **Install:** `user installs (`npx skills add remotion-dev/skills`) when using the Remotion plugin backend`
- **Used by:** motion  **Formats:** all  **Hardware:** cpu
- **Fallback:** HyperFrames skills

14 skills, best-practices router with 129 rule files. High quality; cannot be vendored.

## video-use rules + timeline_view

- **Tier:** core (flags: cloud-key)
- **Licence:** MIT
- **Pinned:** `43cfc56`  **Update source:** `github-commits:browser-use/video-use`
- **Repo:** https://github.com/browser-use/video-use  **Home:** https://github.com/browser-use/video-use
- **Install:** `vendored in skills/video-use (RULES.md + helpers/timeline_view.py) and src/rushes/vendor/video_use (timeline_view.py for rushes review), commit 43cfc56`
- **Used by:** plan, qa  **Formats:** all  **Hardware:** cpu
- **Fallback:** n/a

30 ms fades, subtitles last, word-boundary snapping, captions on output-time offsets.

## Scarlet editing-intent skills (talking-head, frame-screen, music-under-speech, dialogue-pass, punch-in, hook, b-roll...)

- **Tier:** core (flags: telemetry)
- **Licence:** MIT
- **Pinned:** `v0.1.1237`  **Update source:** `github:Forward-Future/scarlet`
- **Repo:** https://github.com/Forward-Future/scarlet  **Home:** https://github.com/Forward-Future/scarlet
- **Install:** `vendor as editorial doctrine text with attribution (rewrite tool calls for Rushes)`
- **Used by:** plan, audio, screen  **Formats:** talking-head, screen-tutorial, podcast, vlog  **Hardware:** cpu
- **Fallback:** n/a

19-71 lines each, tied to Scarlet's tools; useful numbers (duck ~-18 dB, 0.3 s down, 0.8 s up). Scarlet itself is 25 days old: watch as a whole-framework candidate.

## YouTube strategy skills (thecraighewitt/skills -> installed yt-*)

- **Tier:** core
- **Licence:** MIT
- **Pinned:** `fdbf39b`  **Update source:** `github-commits:thecraighewitt/skills`
- **Repo:** https://github.com/thecraighewitt/skills  **Home:** https://github.com/thecraighewitt/skills
- **Install:** `vendored in skills/packaging (8 skills, commit fdbf39b)`
- **Used by:** package, plan, analytics  **Formats:** all  **Hardware:** cpu
- **Fallback:** coreyhaines31/marketingskills (MIT, v2.14.53, general marketing)

Advice frameworks (150-240 lines), not procedures; good as the prompt doctrine behind package.py.

## kenneth-liao ai-launchpad skills (installed kl-*, yt-title/thumbnail-kenneth-liao)

- **Tier:** reference (flags: no-licence, cloud-key)
- **Licence:** none found
- **Pinned:** `2eff8db`  **Update source:** `github-commits:kenneth-liao/ai-launchpad-marketplace`
- **Repo:** https://github.com/kenneth-liao/ai-launchpad-marketplace
- **Install:** `do not vendor`
- **Used by:** package, repurpose  **Formats:** all  **Hardware:** cpu
- **Fallback:** thecraighewitt skills

kl-hook and yt-title-kenneth-liao duplicate yt-*; yt-thumbnail-kenneth-liao generates the creator's face via Gemini (conflicts with real-photo rule). Keep kl-repurpose-video locally only.

## charlie947 social-media-skills (installed yt-thumbnail-charlie947)

- **Tier:** exclude (flags: cloud-key)
- **Licence:** MIT
- **Pinned:** `10ca79c`  **Update source:** `github-commits:charlie947/social-media-skills`
- **Repo:** https://github.com/charlie947/social-media-skills
- **Install:** `do not install`
- **Used by:** thumbnail  **Formats:** all  **Hardware:** cpu
- **Fallback:** yt-thumbnail-design + the HTML compositor

Only builds a Gemini prompt from the creator's photo, i.e. a generated likeness.

## Animation / SFX skills (claude-animation-skills reels, game-sfx, ui-sound-design, audio-design, game-feel, blender)

- **Tier:** core
- **Licence:** MIT (animation skills, game-sfx, ui-sound-design); audio-design/game-feel reported Apache-2.0; blender major-ai-skills
- **Pinned:** `86f7010 (animation); game-sfx GhazaGG/Game-Sound-Effect-for-Claude; ui-sound-design dannyjpwilliams`  **Update source:** `github-commits:artemnovitckii/claude-animation-skills`
- **Repo:** https://github.com/artemnovitckii/claude-animation-skills
- **Install:** `keep installed; optional "explainer inserts" pack`
- **Used by:** motion, sfx  **Formats:** explainer, vertical  **Hardware:** cpu
- **Fallback:** n/a

Deterministic code-generated reels and offline SFX synth. zach-3d-films is a duplicate alias of zach-d-films.

