#!/usr/bin/env bash
# Fails if the repository contains personal data, private hostnames/paths, tracking links or secrets.
# Runs in CI and before every commit; `--history` also scans all past commits (blobs, messages, emails). Extra private patterns (one regex per line) can be supplied in a file named by
# $RUSHES_SCRUB_EXTRA that is never committed.
set -euo pipefail
cd "$(dirname "$0")/.."

# Built from fragments so this file does not match itself.
P=(
  'jor''dan'                   # a maintainer's name must never appear in content (commit metadata is not content)
  '/ho''me/'                   # absolute home paths
  '\bax''1\b'                  # private hostnames
  'trin''ity'
  '\bhq''-'
  'utm''_'                     # tracking parameters
  'JAL ''Display'              # private fonts
  'Schib''sted'
  'BEGIN [A-Z ]*PRIVATE ''KEY'
  'gh[pousr]_[A-Za-z0-9]{3''0,}'
  'github_pat_[A-Za-z0-9_]{2''0,}'
  'sk-ant-[A-Za-z0-9_-]{2''0,}'
  'AKIA[0-9A-Z]{1''6}'
)
if [[ -n "${RUSHES_SCRUB_EXTRA:-}" && -f "$RUSHES_SCRUB_EXTRA" ]]; then
  while IFS= read -r l; do [[ -n "$l" && "$l" != \#* ]] && P+=("$l"); done < "$RUSHES_SCRUB_EXTRA"
fi
pat=$(IFS='|'; echo "${P[*]}")
# The project's own public addresses (repository, raw files, container image) carry the account name; they are the only
# allowed form of it. Exact-match only: any other use of the name still fails.
OWN='(github\.com|raw\.githubusercontent\.com|ghcr\.io)/''jor''danallenlewis/rushes(\.git)?([/#:@"'"'"'`)>[:space:]]|$)'
own() { sed -E "s,${OWN},<repo>\\3,Ig"; }

# Test fixtures that exist to exercise the secret scanner are allowed their fake keys only.
mapfile -t files < <(git ls-files --cached --others --exclude-standard 2>/dev/null || find . -type f -not -path './.git/*')
fail=0
for f in "${files[@]}"; do
  [[ -f "$f" ]] || continue
  case "$f" in *.mp4|*.wav|*.jpg|*.png|*.webp|*.gif|*.onnx|*.bin) continue;; esac
  hits=$(grep -nIiE "$pat" "$f" | own | grep -iE "$pat" || true)
  if [[ "$f" == tests/test_lint_scan.py || "$f" == src/rushes/stages/scan.py ]]; then
    hits=$(grep -viE 'AKIA|BEGIN|gh\[|sk-ant|github_pat' <<<"$hits" || true)
  fi
  if [[ -n "$hits" ]]; then echo "$f:"; sed 's/^/  /' <<<"$hits"; fail=1; fi
done

# Media metadata must not carry personal tags.
if command -v ffprobe >/dev/null; then
  for f in $(printf '%s\n' "${files[@]}" | grep -E '\.(mp4|mov|wav|m4a)$' || true); do
    tags=$(ffprobe -v error -show_entries format_tags -of default=nw=1 "$f" | grep -viE 'major_brand|minor_version|compatible_brands|encoder|creation_time' || true)
    [[ -z "$tags" ]] || { echo "$f metadata: $tags"; fail=1; }
  done
fi

# --history: also scan every blob in every commit and every commit message (run before making the repository public).
if [[ "${1:-}" == "--history" ]]; then
  revs=$(git rev-list --all)
  hist=$(git grep -nIiE "$pat" $revs -- . ':!*.mp4' ':!*.wav' ':!*.jpg' ':!*.png' ':!*.webp' ':!*.gif' 2>/dev/null \
    | grep -vE '^[0-9a-f]{40}:(tests/test_lint_scan\.py|src/rushes/stages/scan\.py):.*(AKIA|BEGIN|gh\[|sk-ant|github_pat)' \
    | cut -d: -f2- | own | grep -iE "$pat" | sort -u || true)
  if [[ -n "$hist" ]]; then echo "history:"; sed 's/^/  /' <<<"$hist"; fail=1; fi
  msgs=$(git log --all --format='%H %B' | grep -nIiE "$pat|co-authored-by|generated with|claude-session" || true)
  if [[ -n "$msgs" ]]; then echo "commit messages:"; sed 's/^/  /' <<<"$msgs"; fail=1; fi
  emails=$(git log --all --format='%ae%n%ce' | sort -u | grep -v '@users.noreply.github.com$' || true)
  if [[ -n "$emails" ]]; then echo "non-noreply commit emails:"; sed 's/^/  /' <<<"$emails"; fail=1; fi
fi

if command -v gitleaks >/dev/null; then
  gitleaks detect --no-banner --redact -s . || fail=1
else
  echo "note: gitleaks not installed locally; CI runs it"
fi

if [[ $fail -ne 0 ]]; then echo "scrub check FAILED"; exit 1; fi
echo "scrub check passed (${#files[@]} files)"
