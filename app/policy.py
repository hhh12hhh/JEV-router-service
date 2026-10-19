from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml


ROUTE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass(frozen=True)
class RouteDefinition:
    name: str
    model_uid: str
    description: str


@dataclass(frozen=True)
class SafetySignal:
    name: str
    instruction: str


@dataclass(frozen=True)
class Policy:
    version: str
    routing_instruction: str
    routes: dict[str, RouteDefinition]
    safety_signals: dict[str, SafetySignal]


def load_policy(path: Path) -> Policy:
    if not path.is_file():
        raise FileNotFoundError(f"policy file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError("policy root must be a mapping")

    routing = raw.get("routing") or {}
    raw_routes = routing.get("routes") or {}
    if not isinstance(raw_routes, dict) or len(raw_routes) < 2:
        raise ValueError("policy must define at least two routes")

    routes: dict[str, RouteDefinition] = {}
    for name, item in raw_routes.items():
        if not ROUTE_NAME_RE.fullmatch(str(name)):
            raise ValueError(f"invalid route name: {name!r}")
        if not isinstance(item, dict):
            raise ValueError(f"route {name!r} must be a mapping")
        model_uid = str(item.get("model_uid", "")).strip()
        description = str(item.get("description", "")).strip()
        if not model_uid or not description:
            raise ValueError(f"route {name!r} requires model_uid and description")
        routes[name] = RouteDefinition(str(name), model_uid, description)

    safety = raw.get("safety") or {}
    raw_signals = safety.get("signals") or {}
    if not isinstance(raw_signals, dict) or not raw_signals:
        raise ValueError("policy must define at least one safety signal")

    signals: dict[str, SafetySignal] = {}
    for name, instruction in raw_signals.items():
        if not ROUTE_NAME_RE.fullmatch(str(name)):
            raise ValueError(f"invalid safety signal name: {name!r}")
        instruction = str(instruction).strip()
        if not instruction:
            raise ValueError(f"safety signal {name!r} requires an instruction")
        signals[name] = SafetySignal(str(name), instruction)

    instruction = str(routing.get("instruction", "")).strip()
    if not instruction:
        raise ValueError("routing.instruction is required")

    return Policy(
        version=str(raw.get("version", "1")),
        routing_instruction=instruction,
        routes=routes,
        safety_signals=signals,
    )
