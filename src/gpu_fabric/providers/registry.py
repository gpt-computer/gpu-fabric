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

# Providers enabled by config. All are enabled by default until
# configure_providers() is called with a filtered set.
_ENABLED_PROVIDERS: set[str] = set(_DEFAULT_PROVIDERS.keys())


def configure_providers(enabled_names: set[str]) -> None:
    """Restrict which providers can be selected.

    Called at startup from ``config/providers.yaml``. Unknown names are
    ignored silently so partial configs remain safe.
    """
    global _ENABLED_PROVIDERS
    _ENABLED_PROVIDERS = {n for n in enabled_names if n in _DEFAULT_PROVIDERS}


def all_providers() -> dict[str, BaseProvider]:
    return {
        name: provider
        for name, provider in _DEFAULT_PROVIDERS.items()
        if name in _ENABLED_PROVIDERS
    }


def get_provider(name: str) -> BaseProvider:
    try:
        provider = _DEFAULT_PROVIDERS[name]
    except KeyError as exc:
        raise SchedulerError(f"Unknown provider: {name}") from exc
    if name not in _ENABLED_PROVIDERS:
        raise SchedulerError(f"Provider {name!r} is disabled in config/providers.yaml") from None
    return provider


def provider_capabilities() -> Mapping[str, Capabilities]:
    return {name: provider.capabilities() for name, provider in all_providers().items()}
