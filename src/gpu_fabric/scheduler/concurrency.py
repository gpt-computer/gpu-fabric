"""Bounded concurrent execution helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def run_bounded(
    function: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: int = 4,
) -> list[R]:
    """Run ``function`` over ``items`` with bounded concurrency, preserving order."""
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    materialized = list(items)
    if not materialized:
        return []
    results: list[R | None] = [None] * len(materialized)
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="gpu-fabric") as pool:
        futures: dict[int, Future[R]] = {
            index: pool.submit(function, item) for index, item in enumerate(materialized)
        }
        for index, future in futures.items():
            results[index] = future.result()
    return [result for result in results if result is not None]  # type: ignore[misc]
