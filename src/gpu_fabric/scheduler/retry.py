"""Bounded exponential backoff with jitter."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class RetryPolicy:
    base_delay_seconds: float = 30.0
    max_delay_seconds: float = 3600.0
    jitter_ratio: float = 0.2
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be non-negative")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds must be >= base_delay_seconds")
        if not 0 <= self.jitter_ratio <= 1:
            raise ValueError("jitter_ratio must be between 0 and 1")
        if self.max_attempts < 0:
            raise ValueError("max_attempts must be non-negative")

    def delay_for_attempt(
        self,
        attempt: int,
        *,
        jitter: float | None = None,
        random_source: random.Random | None = None,
    ) -> float:
        """Return the retry delay for a 1-based attempt number."""
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        raw = self.base_delay_seconds * (2 ** (attempt - 1))
        capped = min(raw, self.max_delay_seconds)
        if jitter is not None:
            factor = 1.0 + max(-1.0, min(1.0, jitter))
        else:
            generator = random_source or random.Random()  # nosec B311
            factor = 1.0 + generator.uniform(-self.jitter_ratio, self.jitter_ratio)
        return max(0.0, capped * factor)

    def should_retry(self, attempt: int, *, retryable: bool) -> bool:
        return retryable and attempt <= self.max_attempts
