from __future__ import annotations

import json
from typing import Any, Protocol

from .policy import Policy, RouteDefinition
from .schemas import DEFAULT_BACKEND, Backend
from .security_rules import RuleMatch, scan_text


class DecisionEngine(Protocol):
    def predict(self, state: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]: ...


SAFETY_PREFIX = "safety__"
ROUTE_QUESTION_ID = "routing__target_model"


def build_route_question(routes: dict[str, RouteDefinition]) -> dict[str, Any]:
    return {
        "type": "choice",
        "criteria": {name: route.description for name, route in routes.items()},
    }


def build_safety_questions(policy: Policy) -> dict[str, Any]:
    return {
        f"{SAFETY_PREFIX}{name}": {
            "type": "noul",
            "instructions": signal.instruction,
        }
        for name, signal in policy.safety_signals.items()
    }


class DecisionService:
    """Builds questions from policy.yaml and sends them to vLLM JEV-27B or remote Jev."""

    def __init__(
        self,
        engine: DecisionEngine,
        policy: Policy,
        enable_rules: bool = True,
        jev_engine: DecisionEngine | None = None,
    ):
        self.engine = engine
        self.jev_engine = jev_engine
        self.policy = policy
        self.enable_rules = enable_rules

    def _engine(self, backend: str) -> DecisionEngine:
        if backend == "local":
            return self.engine
        if backend == "jev" and self.jev_engine is not None:
            return self.jev_engine
        raise ValueError(f"unsupported inference backend: {backend}")

    def _route_questions(self) -> dict[str, Any]:
        return {
            ROUTE_QUESTION_ID: {
                **build_route_question(self.policy.routes),
                "instructions": self.policy.routing_instruction,
            }
        }

    def route(self, state: dict[str, Any], backend: Backend = DEFAULT_BACKEND) -> dict[str, Any]:
        return self._engine(backend).predict(state, self._route_questions())

    def safety(self, state: dict[str, Any], backend: Backend = DEFAULT_BACKEND) -> dict[str, Any]:
        return self._engine(backend).predict(state, build_safety_questions(self.policy))

    def decide(self, state: dict[str, Any], backend: Backend = DEFAULT_BACKEND) -> dict[str, Any]:
        questions = build_safety_questions(self.policy)
        questions.update(self._route_questions())
        return self._engine(backend).predict(state, questions)

    def rule_matches(self, state: dict[str, Any]) -> list[RuleMatch]:
        if not self.enable_rules:
            return []
        return scan_text(json.dumps(state, ensure_ascii=False, default=str))
