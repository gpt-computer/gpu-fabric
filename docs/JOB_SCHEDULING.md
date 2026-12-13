# Job scheduling

## Planning

`job plan` combines manifest requirements with adapter capabilities:

- `eligible`: requirements fit; local runs still require `--confirm-local`.
- `conditional`: submission is possible, but live capacity/quota is provider-controlled.
- `manual`: user action required in a provider UI.
- `incompatible`: adapter cannot express the requirements.

Planning never reserves compute, and it cannot observe queue depth or account quota.

## Lifecycle

`pending -> queued -> submitted -> running -> completed|failed|interrupted|cancelled`

Invalid transitions are rejected by `constants.py`. The registry records state, provider, external ID, manifest snapshot, attempts, and events.

## Retry and backoff

`scheduler/retry.py` applies bounded retries with backoff for retryable failures. The Kaggle worker also performs in-runtime attempts up to `execution.retries`, restoring/publishing checkpoints between attempts. `job retry <run-id>` creates a new run and links it to the original.

## Concurrency and leases

- Registry leases/claims prevent two dispatchers from owning the same run.
- Jobset dispatch bounds simultaneous submissions (`--max-parallel`, 1–64).
- Local execution can be cancelled; provider cancellation is attempted only where supported.

## Idempotency

`job run --idempotency-key <key>` returns the existing run for a repeated key instead of double-submitting. This protects against client retries, not provider-side duplication after an ambiguous network failure.

## Queue semantics

This is not a durable, always-on scheduler. Commands run when invoked. There is no daemon, cron, or automatic cross-provider failover. A failed provider submission is recorded and surfaced; it is never silently re-routed to a paid or different provider.

## Policies

`config/policy.yaml` bounds cost, timeout, retries, memory, concurrency, artifact size, and optional provider allow-lists. `allowed_providers: []` means unrestricted by name. Unknown/paid provider cost is rejected by default.
