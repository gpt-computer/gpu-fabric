"""Core domain types: models, capabilities, lifecycle, events, schemas."""

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode, ProviderHealth
from gpu_fabric.core.events import Classification, Event, EventType, FailureKind
from gpu_fabric.core.lifecycle import can_transition, ensure_transition, is_active, is_terminal
from gpu_fabric.core.schemas import BuildTarget, TrainingProfile, WorkloadProfile

__all__ = [
    "Capabilities",
    "CostModel",
    "ExecutionMode",
    "ProviderHealth",
    "Classification",
    "Event",
    "EventType",
    "FailureKind",
    "can_transition",
    "ensure_transition",
    "is_active",
    "is_terminal",
    "BuildTarget",
    "TrainingProfile",
    "WorkloadProfile",
]
