from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from .config import ModelEndpoint


class DecisionEngine(Protocol):
    ready: bool
    loaded_checkpoints: list[str]

    def load(self) -> None: ...

    def close(self) -> None: ...

    def predict(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]: ...


class ModelNotFoundError(KeyError):
    def __init__(self, model: str):
        super().__init__(model)
        self.model = model


@dataclass(frozen=True)
class RegisteredModel:
    key: str
    model: str
    base_url: str
    protocol: str
    aliases: tuple[str, ...]
    remote: bool
    engine: DecisionEngine
    description: str = "Self-hosted System One decision model."
    release_date: str = ""

    @property
    def ready(self) -> bool:
        return bool(getattr(self.engine, "ready", False))

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.model,
            "object": "model",
            "owned_by": "typesafe" if self.remote else "local",
            "aliases": list(self.aliases),
            "protocol": self.protocol,
            "base_url": self.base_url,
            "ready": self.ready,
            "remote": self.remote,
        }

    def as_model_metadata(self) -> dict[str, str]:
        """TypeSafe ``GET /v1/models`` entry."""

        return {
            "name": self.model,
            "description": self.description,
            "release_date": self.release_date,
        }


class ModelRegistry:
    """Maps client-supplied model names and aliases to decision engines."""

    def __init__(self, *, require_all: bool = True):
        self.require_all = require_all
        self._models: dict[str, RegisteredModel] = {}
        self._aliases: dict[str, str] = {}
        self._default_model: str | None = None

    def register(
        self,
        endpoint: ModelEndpoint,
        engine: DecisionEngine,
        *,
        remote: bool | None = None,
    ) -> RegisteredModel:
        entry = RegisteredModel(
            key=endpoint.key,
            model=endpoint.model,
            base_url=endpoint.base_url,
            protocol=endpoint.protocol,
            aliases=endpoint.aliases,
            remote=endpoint.remote if remote is None else remote,
            engine=engine,
            description=endpoint.description,
            release_date=endpoint.release_date,
        )
        self._models[entry.model] = entry
        for alias in (entry.model, *entry.aliases):
            self._aliases[str(alias).lower()] = entry.model
        return entry

    def register_remote(
        self, model: str, aliases: tuple[str, ...], engine: DecisionEngine
    ) -> RegisteredModel:
        endpoint = ModelEndpoint(
            key="TYPESAFE",
            model=model,
            base_url="",
            protocol="systemone",
            enabled=True,
            aliases=aliases,
            remote=True,
        )
        return self.register(endpoint, engine, remote=True)

    def lookup(self, model: str) -> RegisteredModel:
        canonical = self._aliases.get(model.strip().lower())
        if canonical is None:
            raise ModelNotFoundError(model)
        return self._models[canonical]

    def resolve(self, model: str | None = None) -> RegisteredModel:
        """Return the single active model; ``model`` is accepted but ignored."""

        return self.default

    @property
    def default(self) -> RegisteredModel:
        if self._default_model is not None:
            canonical = self._aliases.get(self._default_model.lower())
            if canonical is not None:
                return self._models[canonical]
        for entry in self._models.values():
            if not entry.remote and entry.ready:
                return entry
        for entry in self._models.values():
            if not entry.remote:
                return entry
        for entry in self._models.values():
            if entry.ready:
                return entry
        if self._models:
            return next(iter(self._models.values()))
        raise ModelNotFoundError("<default>")

    def set_default(self, model: str) -> None:
        self._default_model = self.lookup(model).model

    @property
    def entries(self) -> list[RegisteredModel]:
        return list(self._models.values())

    @property
    def local_entries(self) -> list[RegisteredModel]:
        return [entry for entry in self._models.values() if not entry.remote]

    @property
    def ready(self) -> bool:
        local = self.local_entries
        if not local:
            remote = [entry for entry in self._models.values() if entry.remote]
            return any(entry.ready for entry in remote)
        if self.require_all:
            return all(entry.ready for entry in local)
        return any(entry.ready for entry in local)

    @property
    def loaded_checkpoints(self) -> list[str]:
        checkpoints: list[str] = []
        for entry in self.local_entries:
            checkpoints.extend(getattr(entry.engine, "loaded_checkpoints", []))
        return checkpoints

    def load_all(self) -> dict[str, str]:
        """Load every local engine concurrently; return ``model -> error``."""

        local = [entry for entry in self.local_entries if entry.ready is False]
        if not local:
            return {}
        failures: dict[str, str] = {}
        with ThreadPoolExecutor(
            max_workers=max(1, len(local)), thread_name_prefix="model-load"
        ) as pool:
            futures = {
                entry.model: pool.submit(entry.engine.load) for entry in local
            }
            for model, future in futures.items():
                try:
                    future.result()
                except Exception as exc:  # surfaced by the caller
                    failures[model] = str(exc)
        return failures

    def close_all(self) -> None:
        for entry in self.local_entries:
            try:
                entry.engine.close()
            except Exception:
                pass

    def status(self) -> list[dict[str, Any]]:
        return [entry.as_dict() for entry in self._models.values()]
