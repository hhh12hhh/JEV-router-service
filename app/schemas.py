from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Backend = Literal["local", "jev"]
DEFAULT_BACKEND: Backend = "local"


class DecisionRequest(BaseModel):
    """The caller submits the state verbatim; questions come from policy.yaml."""

    request_id: str | None = Field(default=None, max_length=128)
    backend: Backend | None = Field(
        default=None,
        description=(
            "Deprecated and ignored. The gateway always uses ACTIVE_MODEL, "
            "which is fixed at startup."
        ),
    )
    state: dict[str, Any] = Field(min_length=1)


class SystemOneRequest(BaseModel):
    """TypeSafe AI ``POST /v1/systemone`` request body.

    ``state`` is deliberately untyped: the official API accepts a string, a
    JSON object, a list of content parts, or chat-style messages.  ``model``
    is optional here (TypeSafe requires it) so callers can rely on the
    gateway's ``DEFAULT_JEV_MODEL``.
    """

    model_config = ConfigDict(extra="allow")

    model: str | None = Field(
        default=None,
        description=(
            "Accepted for JEV client compatibility and ignored; the gateway "
            "always uses ACTIVE_MODEL."
        ),
    )
    state: Any = Field(description="The state to judge: text, object, or content parts.")
    questions: dict[str, Any] = Field(
        min_length=1,
        description="Named questions; each is choice, noul, or score.",
    )


class DecideRequest(BaseModel):
    """Bare ``POST /v1/decide`` request used by JEV-27B-style servers."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    kind: Literal["choice", "noul", "score"]
    state: Any
    question: str = Field(min_length=1)
    options: list[str] | None = None
    criteria: list[str] | None = None
    thinking: str | None = None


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
