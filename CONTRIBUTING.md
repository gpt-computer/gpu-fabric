# Contributing

## Development setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## Checks

```bash
make check
make format  # optional formatter
```

## Provider integrations

Provider adapters must use documented provider interfaces, declare execution capabilities, and fail closed when required credentials or resource conditions are unavailable. Do not add account rotation, quota circumvention, hidden remote-control services, automatic paid fallback, or credential collection.

## Tests

Add tests for manifest validation, provider planning, state transitions, artifact safety, and failure/recovery behavior. Network calls and provider execution must be mocked in unit tests; CI must not consume personal provider quotas.
