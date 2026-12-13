# Production readiness

This assessment is intentionally conservative. `gpu-fabric` is ready for local/CI orchestration and controlled provider trials; unattended multi-tenant production depends on external provider validation and operational controls outside this repository.

## Verified gates (local, this revision)

| Gate | Result |
| --- | --- |
| Unit/CLI tests | 83 passed |
| Coverage | 86.9% overall (branch coverage, gate 80%) |
| Ruff lint | pass |
| Ruff format check | pass (131 files) |
| Mypy | pass (74 source files) |
| Bandit | pass (argv-only subprocess and fixed SQL identifiers justified in config) |
| pip-audit | no known vulnerabilities (editable project skipped) |
| Build | wheel + sdist built; `twine check` pass |
| Wheel smoke | clean venv install; `gpu-fabric version` and `--help` pass |
| Notebook validation | 2 notebooks valid |
| Workflows | YAML validated; actions pinned to commit SHAs |

The wheel smoke test caught and fixed a real packaging defect: `.gitignore`'s broad `build/` rule excluded `src/gpu_fabric/build` from distributions. It is now `/build/` (root only), and the wheel/sdist contain the build package.

## Ready

- Strict manifest/jobset validation and zero-cost policy.
- Local execution with explicit confirmation, bounded timeout, logs, artifacts.
- SQLite registry durability (WAL, leases, attempts, events, idempotency, backup).
- Checkpoint/artifact integrity and restore.
- Kaggle staging/submission/status/output code paths (unit-tested with mocked CLI/subprocess).
- Colab export; GitHub Actions export/dispatch; manual handoffs for HF/Lightning/Paperspace.
- Rust/CMake/LLVM build command construction and dry-run.
- CLI ergonomics, JSON output, doctor/hardware/resources diagnostics.
- Packaging, docs, pre-commit, CI, security scanning.

## Requires external validation before unattended production

| Area | Why | Required action |
| --- | --- | --- |
| Kaggle live submit/status/output | Account quota, accelerator availability, API/CLI behavior, kernel timeout | Run a small real job with a dedicated account; verify logs/output/quota; document results |
| Colab GPU runtime | Interactive-only; browser/runtime variability | Manual run of exported notebook on target runtime |
| HF ZeroGPU | Space/ZeroGPU availability and terms | Manual Space test; pin revision; verify token scope |
| Lightning AI / Paperspace | Manual and `UNKNOWN` cost | Verify terms/credits; keep automatic paid paths disabled |
| GitHub Actions | Hosted CPU only; billing/visibility-dependent | Run CI in the target repo; verify artifact retention |
| Real NVIDIA hardware | Driver/CUDA variance | `gpu-fabric hardware` and a tiny CUDA job on each target image |
| Provider terms | Free-tier rules change | Re-review before rollout; no quota bypass/rotation is implemented |
| Multi-node training | Networking/lifetime/permission not guaranteed | Do not promise; design explicitly outside this tool if required |

CI intentionally mocks provider calls and never consumes personal quotas. Passing unit tests therefore validates logic, not live provider behavior.

## Risk register

| Risk | Severity | Mitigation |
| --- | --- | --- |
| Provider quota/capacity changes | High | Capability planning, fail closed, no paid fallback, documented manual paths |
| Ephemeral runtime loses state | High | Checkpoints to durable store; verify/restore; `required` flag |
| Credential leakage | High | Provider secrets/env only; redaction; no manifest credentials |
| Untrusted manifest/source/archive | High | Strict schema, path containment, ZIP traversal/symlink rejection, argv execution |
| SQL identifier construction | Medium | Fixed internal allow-lists; values bound as parameters |
| Dependency vulnerabilities | Medium | pip-audit, dependency review, Dependabot-friendly pinning |
| Live provider API drift | Medium | Adapter tests with fakes; health checks; fail closed |
| Free-tier terms change | Medium | Docs disclaimers; no bypass features; re-review cadence |

## Operational checklist

1. Pin Python 3.11–3.13 for the runtime; install `.[kaggle]` only where needed.
2. Run `gpu-fabric doctor` and `gpu-fabric hardware` on each host/image.
3. Configure state on durable storage; schedule registry backups.
4. Keep provider credentials in provider secret stores; rotate on exposure.
5. Enable provider billing/quota controls independently of the `$0` policy.
6. Validate one small job per provider before broader rollout.
7. Review staged source bundles and manifests; never run untrusted code locally without confirmation.
8. Monitor artifacts/checkpoint verification and provider status; retain sanitized logs.

## Release checklist

- [x] Version `0.2.0` in package metadata.
- [x] Tests, coverage, lint, format, types pass.
- [x] Security scans pass locally.
- [x] Wheel/sdist build and clean-install smoke pass.
- [x] Documentation covers install, CLI, config, providers, builds, security, ops.
- [ ] Live provider validation with dedicated credentials/hardware (operator-owned).
- [ ] Final legal/terms review for each provider and free-tier assumption.
- [ ] Tag and publish release through `.github/workflows/release.yml`.

## Verdict

**Conditionally production-ready.** The control plane, packaging, tests, and local/CI paths are production-grade. Claims of unattended provider orchestration should remain gated on the external validations above; the project correctly fails closed and never silently spends money or invents provider APIs.
