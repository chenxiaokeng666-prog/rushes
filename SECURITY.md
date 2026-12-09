# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through this repository's **Security** tab ("Report a vulnerability").
Do not open a public issue. You will get an acknowledgement within a few days and a fix or a plan as soon as possible.

## Scope

In scope: the Rushes package, its CLI, the publishers (upload privacy handling in particular), the scan stage, and the
CI workflows. Out of scope: vulnerabilities in third-party tools Rushes calls (report those upstream; we will update
the pin in `components/registry.yaml`).

## Design notes

- Credentials are never stored in profiles: API keys come from environment variables named in the profile
  (`[llm] api_key_env`), YouTube OAuth tokens live in the user's config directory with mode 0600.
- Uploads are private by default; privacy is always sent explicitly and read back after the upload.
- The scan stage looks for secrets and personal data in what an edit keeps before anything is rendered.
