from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Backend = Literal["local", "jev"]
DEFAULT_BACKEND: Backend = "local"


class DecisionRequest(BaseModel):
    """The caller submits the state verbatim; questions come from policy.yaml."""

    request_id: str | None = Field(default=None, max_length=128)
    backend: Backend | None = Field(
        default=None,
        description=(
            "local uses the local JEV-27B; jev uses the remote API. "
            "Defaults to local when it is enabled, otherwise jev."
        ),
    )
    state: dict[str, Any] = Field(min_length=1)


class RuleMatchResponse(BaseModel):
    rule_id: str
    category: str
    severity: str


class AnswersResponse(BaseModel):
    request_id: str
    policy_version: str
    checkpoint: str
    answers: dict[str, Any] | None = None


class DecisionResponse(AnswersResponse):
    rule_matches: list[RuleMatchResponse] = Field(default_factory=list)
