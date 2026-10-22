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

    @classmethod
    def from_env(cls) -> "Settings":
        api_key = os.getenv("SERVICE_API_KEY", "").strip() or None
        jev_api_key = os.getenv("JEV_API_KEY", "").strip() or None
        return cls(
            service_version=os.getenv("SERVICE_VERSION", "1.0.0"),
            host=os.getenv("HOST", "0.0.0.0"),
            port=int(os.getenv("PORT", "8100")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            api_key=api_key,
            policy_path=Path(os.getenv("POLICY_PATH", "/app/config/policy.yaml")),
            vllm_base_url=os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000").strip(),
            vllm_model=os.getenv("VLLM_MODEL", "autotrust/JEV-27B").strip(),
            vllm_timeout_seconds=float(os.getenv("VLLM_TIMEOUT_SECONDS", "60")),
            vllm_startup_timeout_seconds=float(
                os.getenv("VLLM_STARTUP_TIMEOUT_SECONDS", "900")
            ),
            vllm_max_workers=int(os.getenv("VLLM_MAX_WORKERS", "8")),
            jev_api_url=os.getenv(
                "JEV_API_URL", "https://api.typesafe.ai/v1/systemone"
            ).strip(),
            jev_api_key=jev_api_key,
            jev_model=os.getenv("JEV_MODEL", "jev-latest").strip(),
            jev_timeout_seconds=float(os.getenv("JEV_TIMEOUT_SECONDS", "30")),
            max_state_chars=int(os.getenv("MAX_STATE_CHARS", "4000")),
            enable_rule_checks=_env_bool("ENABLE_RULE_CHECKS", True),
            enable_local_model=_env_bool("ENABLE_LOCAL_MODEL", True),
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
        if not self.jev_api_url.startswith(("http://", "https://")):
            raise ValueError("JEV_API_URL must be an HTTP or HTTPS URL")
        if not self.jev_model:
            raise ValueError("JEV_MODEL must not be empty")
        if self.jev_timeout_seconds <= 0:
            raise ValueError("JEV_TIMEOUT_SECONDS must be positive")
        if self.max_state_chars < 1:
            raise ValueError("MAX_STATE_CHARS must be positive")
