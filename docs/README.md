# Rushes documentation

| Page | What |
|---|---|
| [architecture.md](architecture.md) | Layers, the stage contract, caching, the files every stage writes |
| [profiles.md](profiles.md) | The profile concept: one file per video type, `extends`, brand, platform and hardware layers |
| [profile-reference.md](profile-reference.md) | Every profile key (generated from the schema) |
| [stages/](stages/README.md) | One page per stage: why this tool, alternatives, keys, inputs/outputs, GPU backends, how to update |
| [hardware.md](hardware.md) | CPU baseline, GPU acceleration per stage, extras to install |
| [explanation/matting-benchmark.md](explanation/matting-benchmark.md) | A real `rushes bench matte` run: speed, memory, stability and halo per engine |
| [remote-workers.md](remote-workers.md) | Run heavy engines on another machine's GPU over the LAN (`rushes.worker`) |
| [agents.md](agents.md) | How an AI agent drives Rushes |
| [review.md](review.md) | `rushes review`: the review pack (a filmstrip + waveform at each cut, gate table) |
| [components/](components/README.md) | Every third-party component (generated from `components/registry.yaml`) |
| [../ROADMAP.md](../ROADMAP.md) | What is simple in v0.1 and what comes next |
| [design/DESIGN.md](design/DESIGN.md) | The design for v0.2 to v1.0: principles, architecture, every stage, budgets, risks |
| [design/PLAN.md](design/PLAN.md) | The phased implementation plan with tasks and acceptance tests |
| [design/GLOSSARY.md](design/GLOSSARY.md) | The project's vocabulary |
| [design/adr/](design/adr/README.md) | Architecture decision records |
