# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately with GitHub's private vulnerability reporting:
the repository's **Security** tab, then "Report a vulnerability". Do not open a public issue, discussion or pull request for a suspected
vulnerability.

Please include the Rushes version (`rushes --version`), your OS, what you did, what you expected and what happened, and
a minimal way to reproduce it. You can expect an acknowledgement within a few days, and a fix or a plan as soon as
possible. We will credit you in the advisory if you want that.

## Supported versions

Rushes is pre-alpha software. Security fixes go to the latest release (and the `main` branch); older releases are not
patched.

## Scope

In scope: the Rushes package, its CLI, the publishers (upload privacy handling in particular), the scan stage, the
remote worker (`python -m rushes.worker`), `rushes serve` and the CI workflows. Out of scope: vulnerabilities in
third-party tools Rushes calls (report those upstream; we will update the pin in `components/registry.yaml`).

## Design notes

- Credentials are never stored in profiles: API keys come from environment variables named in the profile
  (`[llm] api_key_env`), YouTube OAuth tokens live in the user's config directory with mode 0600.
- Uploads are private by default; privacy is always sent explicitly and read back after the upload.
- The scan stage looks for secrets and personal data in what an edit keeps before anything is rendered.
- `rushes run` makes no network call except an LLM endpoint the profile names and, only when `RUSHES_REMOTE_URL` is
  set in the environment, a remote worker (`hardware.remote = "off"` in a profile overrides the variable). A remote
  worker receives the engine's inputs, **whole rush files** included, and the shared token is sent as a bearer header
  over **plain HTTP** unless you put a TLS proxy in front of the worker. Run it only on your own machine on a trusted
  local network: bind a LAN address, restrict `--allow-ip`, scope a firewall rule to the client, never forward the
  port. See docs/remote-workers.md.
