"""Validated lifecycle transitions."""

from __future__ import annotations

from gpu_fabric.constants import TERMINAL_STATES, VALID_TRANSITIONS, JobState
from gpu_fabric.exceptions import SchedulerError


def can_transition(current: JobState, target: JobState) -> bool:
    """Return whether ``current -> target`` is a legal lifecycle transition."""
    if current == target:
        return True
    return target in VALID_TRANSITIONS[current]


def ensure_transition(current: JobState, target: JobState) -> None:
    """Raise :class:`SchedulerError` if the transition is illegal."""
    if not can_transition(current, target):
        raise SchedulerError(f"Illegal job transition: {current.value} -> {target.value}")


def is_terminal(state: JobState) -> bool:
    return state in TERMINAL_STATES


def is_active(state: JobState) -> bool:
    return state in {
        JobState.CREATED,
        JobState.VALIDATED,
        JobState.QUEUED,
        JobState.SUBMITTING,
        JobState.RUNNING,
        JobState.CHECKPOINTING,
        JobState.RETRY_PENDING,
        JobState.INTERRUPTED,
    }
