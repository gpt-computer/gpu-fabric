# Security

## Trust boundaries

- **Manifests and source are untrusted.** Validation is strict (`extra="forbid"`), source paths are contained, symlink escapes are rejected, and archive members are checked for absolute paths, `..`, and symlinks.
- **Provider CLIs are trusted executables.** They are invoked as argv arrays with `shell=False`; no manifest string is evaluated by a shell.
- **Credentials are external.** Kaggle uses its own credential store; the worker reads Hugging Face tokens from Kaggle Secrets or the environment. Tokens are never written to manifests, staging metadata, or logs.
- **Local execution is opt-in.** `--confirm-local` is required because a manifest contains executable code.

## Cost policy

Default: maximum `$0.00`, no automatic paid fallback, unknown provider cost rejected. This is an application-level guard; it cannot prevent provider charges caused by account terms, storage, or changes outside this tool. Set provider billing controls as well.

## Secrets

- Never commit `.env`, Kaggle credentials, Hugging Face tokens, or keys.
- Prefer provider secret stores (for example a Kaggle Secret named `HF_TOKEN`).
- Redaction helpers cover common token/header patterns, but do not rely on redaction instead of keeping secrets out of logs.
- Rotate any exposed credential immediately.

## Archive and path safety

- ZIP extraction rejects absolute paths, `..` traversal, and symlink entries.
- Artifact/checkpoint manifests record sizes and SHA-256 digests; `verify` detects tampering/corruption.
- A checksum is an integrity signal, not a backup or a signature.

## Network and providers

- No account rotation, quota bypass, hidden SSH, or keep-alive against restricted runtimes.
- No automatic cross-provider or paid failover.
- Provider calls are mocked in tests; CI never consumes personal quotas.

## Reporting

See the repository-level [`SECURITY.md`](../SECURITY.md). Do not open public issues for vulnerabilities. Include affected version, reproduction, impact, and sanitized logs.
