"""Global registry for models, datasets, transforms, and metrics.

The registry enables discovery and lookup by name, domain, and task.
New components are registered via decorators:

    @register_model(name="inception_time", domains=["general"], tasks=["classification"])
    class InceptionTime(BaseSignalClassifier):
        ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Type


@dataclass
class RegistryEntry:
    name: str
    cls: Type
    domains: list[str] = field(default_factory=lambda: ["general"])
    tasks: list[str] = field(default_factory=lambda: ["classification"])
    paper: Optional[str] = None
    description: Optional[str] = None
    tags: dict[str, Any] = field(default_factory=dict)


class Registry:
    """A typed registry for looking up components by name/domain/task."""

    def __init__(self, registry_type: str):
        self._type = registry_type
        self._entries: dict[str, RegistryEntry] = {}

    def register(
        self,
        name: str,
        domains: Optional[list[str]] = None,
        tasks: Optional[list[str]] = None,
        paper: Optional[str] = None,
        description: Optional[str] = None,
        **tags,
    ) -> Callable:
        """Decorator to register a class."""

        def decorator(cls: Type) -> Type:
            entry = RegistryEntry(
                name=name,
                cls=cls,
                domains=domains or ["general"],
                tasks=tasks or ["classification"],
                paper=paper,
                description=description,
                tags=tags,
            )
            if name in self._entries:
                raise ValueError(
                    f"{self._type} '{name}' is already registered "
                    f"by {self._entries[name].cls.__name__}"
                )
            self._entries[name] = entry
            # Attach registry metadata to the class itself
            cls._registry_entry = entry
            return cls

        return decorator

    def get(self, name: str) -> Type:
        """Get a registered class by name."""
        if name not in self._entries:
            available = ", ".join(sorted(self._entries.keys()))
            raise KeyError(f"{self._type} '{name}' not found. Available: [{available}]")
        return self._entries[name].cls

    def get_entry(self, name: str) -> RegistryEntry:
        return self._entries[name]

    def list(
        self,
        domain: Optional[str] = None,
        task: Optional[str] = None,
    ) -> list[str]:
        """List registered names, optionally filtered by domain/task."""
        results = []
        for name, entry in self._entries.items():
            if domain and domain not in entry.domains and "all" not in entry.domains:
                continue
            if task and task not in entry.tasks and "all" not in entry.tasks:
                continue
            results.append(name)
        return sorted(results)

    def list_entries(
        self,
        domain: Optional[str] = None,
        task: Optional[str] = None,
    ) -> list[RegistryEntry]:
        names = self.list(domain=domain, task=task)
        return [self._entries[n] for n in names]

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __len__(self) -> int:
        return len(self._entries)


# --- Global registries ---
MODEL_REGISTRY = Registry("model")
DATASET_REGISTRY = Registry("dataset")
METRIC_REGISTRY = Registry("metric")
TRANSFORM_REGISTRY = Registry("transform")


# --- Convenience decorators ---
def register_model(
    name: str,
    domains: Optional[list[str]] = None,
    tasks: Optional[list[str]] = None,
    paper: Optional[str] = None,
    **tags,
):
    return MODEL_REGISTRY.register(name=name, domains=domains, tasks=tasks, paper=paper, **tags)


def register_dataset(
    name: str,
    domains: Optional[list[str]] = None,
    tasks: Optional[list[str]] = None,
    **tags,
):
    return DATASET_REGISTRY.register(name=name, domains=domains, tasks=tasks, **tags)


def register_metric(
    name: str,
    domains: Optional[list[str]] = None,
    tasks: Optional[list[str]] = None,
):
    return METRIC_REGISTRY.register(name=name, domains=domains, tasks=tasks)
