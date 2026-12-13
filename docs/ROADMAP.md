# Roadmap

## Shipped in 0.2.0

- Durable registry with WAL, migrations, leases, attempts, events, idempotency.
- Scheduler engine and lifecycle validation.
- Checkpoint generations and artifact integrity.
- Provider capability model and manual handoffs.
- Build runners for Rust/CMake/LLVM with dry-run.
- Doctor/hardware/resources observability.
- Hardened packaging and CI across Python 3.11–3.13.

## Next

- More provider status mappings where documented APIs exist (no invented endpoints).
- Pluggable remote checkpoint/artifact backends behind explicit capability flags.
- Durable jobset queue with explicit, user-configured provider ordering.
- Richer resource admission (disk, VRAM, time) with preflight checks.
- Optional signed manifests/attestations for reproducible runs.

## Explicitly out of scope

- Free-tier quota bypass, account rotation, SSH/keep-alive on restricted runtimes.
- Automatic paid fallback or spend above the configured policy.
- Claiming live GPU availability that a provider does not expose.
- Multi-node distributed training without confirmed networking/lifetime/permission.

Roadmap items are intentions, not commitments. Provider features are added only after their documented interfaces and terms are verified.
