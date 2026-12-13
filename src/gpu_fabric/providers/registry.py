"""Provider registry: the single source of adapter instances and capabilities."""

from __future__ import annotations

from collections.abc import Mapping

from gpu_fabric.core.capabilities import Capabilities
from gpu_fabric.exceptions import SchedulerError
from gpu_fabric.providers.base import BaseProvider
from gpu_fabric.providers.colab import ColabManualAdapter
from gpu_fabric.providers.github_actions import GitHubActionsAdapter
from gpu_fabric.providers.huggingface import HuggingFaceAdapter
from gpu_fabric.providers.kaggle import KaggleAdapter
from gpu_fabric.providers.lightning import LightningAdapter
from gpu_fabric.providers.local import LocalAdapter
from gpu_fabric.providers.paperspace import PaperspaceAdapter

_DEFAULT_PROVIDERS: dict[str, BaseProvider] = {
    "local": LocalAdapter(),
    "kaggle": KaggleAdapter(),
    "colab": ColabManualAdapter(),
    "huggingface": HuggingFaceAdapter(),
    "github-actions": GitHubActionsAdapter(),
    "lightning": LightningAdapter(),
    "paperspace": PaperspaceAdapter(),
}


def all_providers() -> dict[str, BaseProvider]:
    return dict(_DEFAULT_PROVIDERS)


def get_provider(name: str) -> BaseProvider:
    try:
        return _DEFAULT_PROVIDERS[name]
    except KeyError as exc:
        raise SchedulerError(f"Unknown provider: {name}") from exc


def provider_capabilities() -> Mapping[str, Capabilities]:
    return {name: provider.capabilities() for name, provider in _DEFAULT_PROVIDERS.items()}
