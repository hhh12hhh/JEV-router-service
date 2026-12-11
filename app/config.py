from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_tuple(name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    value = os.getenv(name)
    if value is None:
        return default
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    return items or default


def _default_policy_path() -> Path:
    value = os.getenv("POLICY_PATH", "").strip()
    if value:
        return Path(value)
    container = Path("/app/config/policy.yaml")
    if container.is_file():
        return container
    return Path(__file__).resolve().parents[1] / "config" / "policy.yaml"


Protocol = Literal["decide", "systemone"]


@dataclass(frozen=True)
class ModelEndpoint:
    """One locally served decision model, addressed through the gateway.

    ``protocol`` selects how the gateway talks to the model server:

    * ``systemone`` - the server already implements TypeSafe's
      ``POST /v1/systemone`` contract (KnowLine, OpenJev, GLiDE, remote Jev).
    * ``decide`` - the server implements the bare ``POST /v1/decide``
      contract used by autotrust/JEV-27B; the gateway fans a System One
      request out into one ``/v1/decide`` call per question.
    """

    key: str
    model: str
    base_url: str
    protocol: Protocol = "decide"
    enabled: bool = True
    aliases: tuple[str, ...] = ()
    timeout_seconds: float = 60.0
    startup_timeout_seconds: float = 900.0
    max_workers: int = 8
    health_path: str = "/health"
    remote: bool = False
    description: str = "Self-hosted System One decision model."
    release_date: str = ""
    api_key: str | None = None


@dataclass(frozen=True)
class _ModelDefaults:
    key: str
    model: str
    base_url: str
    protocol: Protocol
    aliases: tuple[str, ...]
    enabled: bool = False
    health_path: str = "/health"
    description: str = "Self-hosted System One decision model."
    release_date: str = ""


# Environment-driven local model catalogue.  Every entry can be enabled,
# disabled and pointed at another host without touching the code.
MODEL_CATALOGUE: tuple[_ModelDefaults, ...] = (
    _ModelDefaults(
        key="JEV27",
        model="autotrust/JEV-27B",
        base_url="http://127.0.0.1:8000",
        protocol="decide",
        aliases=("jev-27b", "jev-local"),
        health_path="/health",
        description="autotrust JEV-27B dual-mode decision model (System 1).",
        release_date="",
    ),
    _ModelDefaults(
        key="KNOWLINE_26B",
        model="PelaAI/KnowLine-26B-A4B-Gen2.5",
        base_url="http://127.0.0.1:8080",
        protocol="systemone",
        aliases=("knowline-26b", "knowline-26b-a4b"),
        health_path="/health",
        description="PelaAI KnowLine 26B-A4B Gen2.5 System One decision model.",
        release_date="2026-10-22",
    ),
    _ModelDefaults(
        key="OPENJEV_11",
        model="openjev/OpenJev-1.1",
        base_url="http://127.0.0.1:8081",
        protocol="systemone",
        aliases=("openjev", "openjev-1.1", "openjev-27b", "open-jev"),
        health_path="/v1/version",
        description="OpenJev 1.1 27B open-weights System One decision model.",
        release_date="2026-11-23",
    ),
    _ModelDefaults(
        key="GLIDE_27B",
        model="fastino/GLiDE-27B",
        base_url="http://127.0.0.1:8082",
        protocol="systemone",
        aliases=("glide", "glide-27b", "fastino/glide"),
        health_path="/health",
        description="Fastino GLiDE 27B thinking decision model.",
        release_date="",
    ),
)


def _model_endpoints_from_env(
    *,
    enable_local_model: bool,
    vllm_base_url: str,
    vllm_model: str,
    vllm_timeout_seconds: float,
    vllm_startup_timeout_seconds: float,
    vllm_max_workers: int,
) -> tuple[ModelEndpoint, ...]:
    endpoints: list[ModelEndpoint] = []
    for item in MODEL_CATALOGUE:
        if item.key == "JEV27":
            default_enabled = enable_local_model
            default_model = vllm_model
            default_url = vllm_base_url
            default_timeout = vllm_timeout_seconds
            default_startup = vllm_startup_timeout_seconds
            default_workers = vllm_max_workers
        else:
            default_enabled = True
            default_model = item.model
            default_url = item.base_url
            default_timeout = 60.0
            default_startup = 900.0
            default_workers = 8

        enabled = _env_bool(f"{item.key}_ENABLED", default_enabled)
        model = os.getenv(f"{item.key}_MODEL", default_model).strip() or default_model
        base_url = (
            os.getenv(f"{item.key}_BASE_URL", default_url).strip().rstrip("/")
            or default_url
        )
        protocol = os.getenv(f"{item.key}_PROTOCOL", item.protocol).strip().lower()
        if protocol not in {"decide", "systemone"}:
            raise ValueError(
                f"{item.key}_PROTOCOL must be 'decide' or 'systemone', got {protocol!r}"
            )
        aliases = _env_tuple(f"{item.key}_ALIASES", item.aliases)
        timeout = float(os.getenv(f"{item.key}_TIMEOUT_SECONDS", str(default_timeout)))
        startup = float(
            os.getenv(
                f"{item.key}_STARTUP_TIMEOUT_SECONDS", str(default_startup)
            )
        )
        workers = int(os.getenv(f"{item.key}_MAX_WORKERS", str(default_workers)))
        health_path = os.getenv(f"{item.key}_HEALTH_PATH", item.health_path).strip()
        description = os.getenv(f"{item.key}_DESCRIPTION", item.description).strip()
        release_date = os.getenv(
            f"{item.key}_RELEASE_DATE", item.release_date
        ).strip()
        api_key = os.getenv(f"{item.key}_API_KEY", "").strip() or None
        endpoints.append(
            ModelEndpoint(
                key=item.key,
                model=model,
                base_url=base_url,
                protocol=protocol,  # type: ignore[arg-type]
                enabled=enabled,
                aliases=aliases,
                timeout_seconds=timeout,
                startup_timeout_seconds=startup,
                max_workers=workers,
                health_path=health_path,
                description=description,
                release_date=release_date,
                api_key=api_key,
            )
        )
    return tuple(endpoints)


@dataclass(frozen=True)
class Settings:
    service_version: str
    host: str
    port: int
    log_level: str
    api_key: str | None
    policy_path: Path
    vllm_base_url: str
    vllm_model: str
    vllm_timeout_seconds: float
    vllm_startup_timeout_seconds: float
    vllm_max_workers: int
    jev_api_url: str
    jev_api_key: str | None
    jev_model: str
    jev_timeout_seconds: float
    max_state_chars: int
    enable_rule_checks: bool
    enable_local_model: bool = True
    model_endpoints: tuple[ModelEndpoint, ...] = ()
    default_model: str = "autotrust/JEV-27B"
    active_model: str = "JEV27"
    require_all_models: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        api_key = os.getenv("SERVICE_API_KEY", "").strip() or None
        jev_api_key = os.getenv("JEV_API_KEY", "").strip() or None
        enable_local_model = _env_bool("ENABLE_LOCAL_MODEL", True)
        vllm_base_url = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000").strip()
        vllm_model = os.getenv("VLLM_MODEL", "autotrust/JEV-27B").strip()
        vllm_timeout_seconds = float(os.getenv("VLLM_TIMEOUT_SECONDS", "60"))
        vllm_startup_timeout_seconds = float(
            os.getenv("VLLM_STARTUP_TIMEOUT_SECONDS", "900")
        )
        vllm_max_workers = int(os.getenv("VLLM_MAX_WORKERS", "8"))
        model_endpoints = _model_endpoints_from_env(
            enable_local_model=enable_local_model,
            vllm_base_url=vllm_base_url,
            vllm_model=vllm_model,
            vllm_timeout_seconds=vllm_timeout_seconds,
            vllm_startup_timeout_seconds=vllm_startup_timeout_seconds,
            vllm_max_workers=vllm_max_workers,
        )
        default_model = os.getenv("DEFAULT_JEV_MODEL", "").strip()
        if not default_model:
            default_model = (
                "autotrust/JEV-27B" if enable_local_model else "jev-latest"
            )
        active_model = os.getenv("ACTIVE_MODEL", "").strip() or default_model
        return cls(
            service_version=os.getenv("SERVICE_VERSION", "1.0.0"),
            host=os.getenv("HOST", "0.0.0.0"),
            port=int(os.getenv("PORT", "8100")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            api_key=api_key,
            policy_path=_default_policy_path(),
            vllm_base_url=vllm_base_url,
            vllm_model=vllm_model,
            vllm_timeout_seconds=vllm_timeout_seconds,
            vllm_startup_timeout_seconds=vllm_startup_timeout_seconds,
            vllm_max_workers=vllm_max_workers,
            jev_api_url=os.getenv(
                "JEV_API_URL", "https://api.typesafe.ai/v1/systemone"
            ).strip(),
            jev_api_key=jev_api_key,
            jev_model=os.getenv("JEV_MODEL", "jev-latest").strip(),
            jev_timeout_seconds=float(os.getenv("JEV_TIMEOUT_SECONDS", "30")),
            max_state_chars=int(os.getenv("MAX_STATE_CHARS", "4000")),
            enable_rule_checks=_env_bool("ENABLE_RULE_CHECKS", True),
            enable_local_model=enable_local_model,
            model_endpoints=model_endpoints,
            default_model=default_model,
            active_model=active_model,
            require_all_models=_env_bool("REQUIRE_ALL_MODELS", True),
        )

    @property
    def default_backend(self) -> Literal["local", "jev"]:
        return "local" if self.enable_local_model else "jev"

    def validate(self) -> None:
        if self.port < 1 or self.port > 65535:
            raise ValueError("PORT must be between 1 and 65535")
        if self.enable_local_model:
            if not self.vllm_base_url.startswith(("http://", "https://")):
                raise ValueError("VLLM_BASE_URL must be an HTTP or HTTPS URL")
            if not self.vllm_model:
                raise ValueError("VLLM_MODEL must not be empty")
            if self.vllm_timeout_seconds <= 0:
                raise ValueError("VLLM_TIMEOUT_SECONDS must be positive")
            if self.vllm_startup_timeout_seconds <= 0:
                raise ValueError("VLLM_STARTUP_TIMEOUT_SECONDS must be positive")
            if self.vllm_max_workers < 1:
                raise ValueError("VLLM_MAX_WORKERS must be at least 1")
        for endpoint in self.model_endpoints:
            if not endpoint.enabled:
                continue
            if not endpoint.model:
                raise ValueError(f"{endpoint.key}_MODEL must not be empty")
            if not endpoint.base_url.startswith(("http://", "https://")):
                raise ValueError(f"{endpoint.key}_BASE_URL must be an HTTP(S) URL")
            if endpoint.timeout_seconds <= 0:
                raise ValueError(f"{endpoint.key}_TIMEOUT_SECONDS must be positive")
            if endpoint.startup_timeout_seconds <= 0:
                raise ValueError(
                    f"{endpoint.key}_STARTUP_TIMEOUT_SECONDS must be positive"
                )
            if endpoint.max_workers < 1:
                raise ValueError(f"{endpoint.key}_MAX_WORKERS must be at least 1")
            if not endpoint.health_path.startswith("/"):
                raise ValueError(f"{endpoint.key}_HEALTH_PATH must start with '/'")
        if not self.default_model:
            raise ValueError("DEFAULT_JEV_MODEL must not be empty")
        if not self.jev_api_url.startswith(("http://", "https://")):
            raise ValueError("JEV_API_URL must be an HTTP or HTTPS URL")
        if not self.jev_model:
            raise ValueError("JEV_MODEL must not be empty")
        if self.jev_timeout_seconds <= 0:
            raise ValueError("JEV_TIMEOUT_SECONDS must be positive")
        if self.max_state_chars < 1:
            raise ValueError("MAX_STATE_CHARS must be positive")


REMOTE_MODEL_SELECTORS = {"typesafe", "jev-latest", "jev"}


def is_remote_model(selector: str) -> bool:
    return selector.strip().lower() in REMOTE_MODEL_SELECTORS


def select_active_endpoint(settings: Settings) -> ModelEndpoint:
    """Resolve the single backend chosen by ``ACTIVE_MODEL`` at startup."""

    selector = settings.active_model.strip()
    lowered = selector.lower()
    for endpoint in settings.model_endpoints:
        names = {
            endpoint.key.lower(),
            endpoint.model.lower(),
            *(alias.lower() for alias in endpoint.aliases),
        }
        if lowered not in names:
            continue
        if not endpoint.enabled:
            raise ValueError(
                f"ACTIVE_MODEL={selector!r} is disabled by "
                f"{endpoint.key}_ENABLED=false"
            )
        return endpoint
    raise ValueError(
        f"ACTIVE_MODEL={selector!r} does not match any configured model; "
        f"choose one of {[endpoint.key for endpoint in settings.model_endpoints]}"
    )
