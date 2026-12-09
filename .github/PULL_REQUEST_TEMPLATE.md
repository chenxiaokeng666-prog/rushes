## What and why

## How I verified it

- [ ] `ruff check src tests`
- [ ] `pytest -q` (including e2e)
- [ ] `scripts/scrub_check.sh`
- [ ] Docs updated (stage page, profile reference regenerated if the schema changed, registry entry for a new tool)
- [ ] New dependencies are permissively licensed, or an opt-in plugin flagged in `components/registry.yaml`
