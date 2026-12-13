# Security Policy

## Reporting a vulnerability

Please do not report security vulnerabilities in public issues or discussions.
Use the repository host's private vulnerability-reporting feature (GitHub Security Advisories) when it is enabled. Include the affected version, reproduction steps, impact, and any relevant logs with secrets removed.

## Sensitive data and credentials

Never commit Kaggle credentials, Hugging Face tokens, private keys, or `.env` files. Rotate any credential that may have been exposed. See [`docs/SECURITY.md`](docs/SECURITY.md) for the trust boundaries, source-bundle rules, and execution model.

## Runtime safety

Job manifests contain executable commands. Review manifests and source code before submitting them to a provider or running them locally. The zero-cost policy is an application-level guard and does not replace provider billing controls.
