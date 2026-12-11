from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse

from .config import ModelEndpoint, Settings, is_remote_model, select_active_endpoint
from .engine import (
    EngineNotReadyError,
    JevConfigurationError,
    JevDecisionEngine,
    JevInferenceError,
    LocalModelDisabledError,
    VLLMDecisionEngine,
    VLLMInferenceError,
)
from .policy import Policy, load_policy
from .registry import ModelNotFoundError, ModelRegistry
from .schemas import (
    AnswersResponse,
    DecideRequest,
    DecisionRequest,
    DecisionResponse,
    SystemOneRequest,
)
from .service import DecisionService
from .validation import QuestionValidationError, serialized_size, validate_questions


logger = logging.getLogger("jev-router")


class ApiError(Exception):
    """TypeSafe-style error with a ``{"detail": ...}`` body."""

    def __init__(self, status_code: int, detail: Any, code: str | None = None):
        self.status_code = status_code
        self.detail = detail
        self.code = code


def _bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def _build_registry(
    settings: Settings,
    engine: VLLMDecisionEngine | None,
    engines: dict[str, Any] | None,
) -> tuple[ModelRegistry, Any | None]:
    registry = ModelRegistry(require_all=settings.require_all_models)
    specs = list(settings.model_endpoints)

    def spec_for(model: str) -> ModelEndpoint:
        for item in specs:
            if item.model == model or model in item.aliases or item.key == model:
                return item
        return ModelEndpoint(
            key="CUSTOM",
            model=model,
            base_url="",
            protocol="decide",
            enabled=True,
        )

    if engines:
        model, item_engine = next(iter(engines.items()))
        registry.register(spec_for(model), item_engine)
        registry.set_default(model)
        return registry, item_engine

    if engine is not None:
        spec = next((item for item in specs if item.key == "JEV27"), None)
        if spec is None:
            spec = ModelEndpoint(
                key="JEV27",
                model=settings.vllm_model,
                base_url=settings.vllm_base_url,
                protocol="decide",
                enabled=True,
                aliases=("jev-27b", "jev-local"),
            )
        registry.register(spec, engine)
        registry.set_default(spec.model)
        return registry, engine

    if is_remote_model(settings.active_model) or not specs:
        if settings.jev_api_key is None:
            if not specs:
                return registry, None
            raise JevConfigurationError(
                f"ACTIVE_MODEL={settings.active_model!r} selects the remote Jev "
                "API, but JEV_API_KEY is not set"
            )
        remote_engine = JevDecisionEngine(settings)
        registry.register_remote(settings.jev_model, ("jev", "typesafe"), remote_engine)
        registry.set_default(settings.jev_model)
        return registry, remote_engine

    spec = select_active_endpoint(settings)
    active_engine = VLLMDecisionEngine.from_endpoint(settings, spec)
    registry.register(spec, active_engine)
    registry.set_default(spec.model)
    return registry, active_engine


def create_app(
    settings: Settings | None = None,
    policy: Policy | None = None,
    engine: VLLMDecisionEngine | None = None,
    engines: dict[str, Any] | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.validate()
    policy = policy or load_policy(settings.policy_path)
    registry, active_engine = _build_registry(settings, engine, engines)
    active_entry = next(iter(registry.entries), None)
    default_backend = (
        "jev" if active_entry is not None and active_entry.remote else "local"
    )
    service = DecisionService(
        active_engine,
        policy,
        settings.enable_rule_checks,
        jev_engine=active_engine,
        default_backend=default_backend,
    )

    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        local = registry.local_entries
        if local:
            logger.info(
                "loading local models: %s",
                ", ".join(f"{entry.model} ({entry.protocol})" for entry in local),
            )
            failures = registry.load_all()
            for model, error in failures.items():
                logger.error("model %s failed to load: %s", model, error)
            if failures and settings.require_all_models:
                raise EngineNotReadyError(
                    "failed to load enabled models: "
                    + "; ".join(f"{model}: {error}" for model, error in failures.items())
                )
            logger.info("loaded checkpoints: %s", registry.loaded_checkpoints)
        else:
            logger.info(
                "no local models enabled; using remote Jev at %s",
                settings.jev_api_url,
            )
        yield
        registry.close_all()

    app = FastAPI(
        title="JEV System One Gateway",
        version=settings.service_version,
        description=(
            "A TypeSafe Jev compatible System One service. It exposes "
            "POST /v1/systemone with choice, noul and score questions and "
            "routes each request to a locally served decision model "
            "(autotrust/JEV-27B, PelaAI KnowLine, Fastino GLiDE) or to the "
            "remote TypeSafe API. Calibrated probabilities are returned "
            "verbatim; the gateway never applies a decision threshold."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(ApiError)
    async def api_error_handler(_: Request, exc: ApiError) -> JSONResponse:
        body: dict[str, Any] = {"detail": exc.detail}
        if exc.code is not None:
            body["code"] = exc.code
        return JSONResponse(status_code=exc.status_code, content=body)

    @app.middleware("http")
    async def request_id_header(request: Request, call_next):
        response = await call_next(request)
        response.headers["x-typesafe-request-id"] = f"jev-{uuid4().hex}"
        return response

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key is None:
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key, settings.api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid API key"
            )

    def require_systemone_api_key(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
    ) -> None:
        """Accept TypeSafe's ``Authorization: Bearer`` or the legacy header."""

        if settings.api_key is None:
            return
        token = x_api_key or _bearer_token(authorization)
        if token is None or not hmac.compare_digest(token, settings.api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid API key"
            )

    def validate_size(state: Any) -> None:
        size = serialized_size(state)
        if size > settings.max_state_chars:
            raise HTTPException(
                status_code=413,
                detail=f"state exceeds MAX_STATE_CHARS={settings.max_state_chars}",
            )

    def request_id(payload: DecisionRequest) -> str:
        return payload.request_id or str(uuid4())

    def inference_error(exc: Exception) -> HTTPException:
        logger.exception("decision inference failed")
        if isinstance(exc, (ValueError, KeyError)):
            return HTTPException(status_code=400, detail=str(exc))
        if isinstance(exc, JevConfigurationError):
            return HTTPException(status_code=503, detail=str(exc))
        if isinstance(exc, LocalModelDisabledError):
            return HTTPException(status_code=503, detail=str(exc))
        if isinstance(exc, EngineNotReadyError):
            return HTTPException(status_code=503, detail="model is not ready")
        if isinstance(exc, (VLLMInferenceError, JevInferenceError)):
            return HTTPException(status_code=502, detail=str(exc))
        return HTTPException(status_code=503, detail="decision engine unavailable")

    def systemone_error(exc: Exception) -> ApiError:
        if isinstance(exc, QuestionValidationError):
            return ApiError(
                422,
                [
                    {
                        "loc": ["body", "questions"],
                        "msg": str(exc),
                        "type": "value_error",
                    }
                ],
            )
        if isinstance(exc, ModelNotFoundError):
            return ApiError(404, f"unknown model: {exc.model}", "model_not_found")
        if isinstance(exc, EngineNotReadyError):
            return ApiError(503, "model is not ready", "model_not_ready")
        if isinstance(exc, JevConfigurationError):
            return ApiError(503, str(exc), "server_misconfigured")
        if isinstance(exc, (VLLMInferenceError, JevInferenceError)):
            message = str(exc)
            if "HTTP 422" in message:
                return ApiError(422, message, "upstream_validation")
            if "HTTP 400" in message:
                return ApiError(400, message, "upstream_rejected")
        if isinstance(exc, (VLLMInferenceError, JevInferenceError)):
            return ApiError(502, str(exc), "upstream_error")
        if isinstance(exc, (ValueError, KeyError)):
            return ApiError(400, str(exc), "invalid_request")
        return ApiError(503, "decision engine unavailable", "engine_unavailable")

    def answers(raw: dict[str, Any]) -> dict[str, Any] | None:
        value = raw.get("answers")
        return value if isinstance(value, dict) else None

    def response_checkpoint(backend: str, raw: dict[str, Any]) -> str:
        if raw.get("model"):
            return str(raw["model"])
        if active_engine is not None and getattr(active_engine, "model", None):
            return str(getattr(active_engine, "model"))
        return settings.vllm_model

    def is_ready() -> bool:
        if not registry.local_entries:
            return settings.jev_api_key is not None
        return registry.ready

    @app.get("/health/live", tags=["health"])
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health", tags=["health"])
    def health() -> JSONResponse:
        if is_ready():
            return JSONResponse(status_code=200, content={"status": "ok"})
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "reason": "models are not ready"},
        )

    @app.get("/health/ready", tags=["health"])
    def ready() -> dict[str, object]:
        if not registry.local_entries:
            if settings.jev_api_key is None:
                raise HTTPException(
                    status_code=503,
                    detail="JEV_API_KEY is required when no local model is enabled",
                )
            return {
                "status": "ready",
                "backend": "jev",
                "model": registry.default.model,
                "jev": settings.jev_api_url,
                "local_model_enabled": False,
                "loaded_checkpoints": [],
                "models": registry.status(),
                "policy_version": policy.version,
            }
        if not registry.ready:
            raise HTTPException(status_code=503, detail="model is not ready")
        return {
            "status": "ready",
            "backend": "local",
            "model": registry.default.model,
            "vllm": settings.vllm_base_url,
            "local_model_enabled": True,
            "loaded_checkpoints": registry.loaded_checkpoints,
            "models": registry.status(),
            "policy_version": policy.version,
        }

    # ------------------------------------------------------------------
    # TypeSafe JEV compatible surface
    # ------------------------------------------------------------------
    systemone_router = APIRouter(
        prefix="/v1", dependencies=[Depends(require_systemone_api_key)]
    )

    @systemone_router.get("/models", tags=["systemone"])
    def list_models() -> dict[str, Any]:
        entries = registry.entries
        return {
            # TypeSafe shape: {"models":[{name, description, release_date}]}
            "models": [entry.as_model_metadata() for entry in entries],
            # OpenAI-ish shape for clients that already list models.
            "object": "list",
            "data": [entry.as_dict() for entry in entries],
        }

    @systemone_router.get("/models/{model:path}", tags=["systemone"])
    def get_model(model: str) -> dict[str, str]:
        try:
            entry = registry.lookup(model)
        except ModelNotFoundError as exc:
            raise systemone_error(exc) from exc
        return entry.as_model_metadata()

    @systemone_router.post("/systemone", tags=["systemone"])
    def systemone(payload: SystemOneRequest) -> dict[str, Any]:
        if payload.state is None:
            raise ApiError(
                422,
                [
                    {
                        "loc": ["body", "state"],
                        "msg": "state must not be null",
                        "type": "value_error",
                    }
                ],
            )
        if not registry.entries:
            raise ApiError(503, "no active model configured", "model_not_configured")
        validate_size(payload.state)
        try:
            questions = validate_questions(payload.questions)
        except QuestionValidationError as exc:
            raise systemone_error(exc) from exc
        try:
            entry = registry.resolve(payload.model)
        except ModelNotFoundError as exc:
            raise systemone_error(exc) from exc
        if not entry.ready:
            raise systemone_error(EngineNotReadyError(entry.model))

        try:
            raw = entry.engine.predict(payload.state, questions)
        except Exception as exc:
            logger.exception("systemone inference failed model=%s", entry.model)
            raise systemone_error(exc) from exc

        result_answers = answers(raw)
        if result_answers is None:
            raise ApiError(
                502,
                "upstream response does not contain an answers object",
                "upstream_error",
            )
        return {
            "model": str(raw.get("model") or entry.model),
            "answers": result_answers,
            "usage": raw.get("usage")
            or {"input_tokens": max(1, serialized_size(payload.state) // 4), "output_tokens": 0},
        }

    @systemone_router.post("/decide", tags=["systemone"])
    def decide(payload: DecideRequest) -> dict[str, Any]:
        if payload.state is None:
            raise ApiError(
                422,
                [
                    {
                        "loc": ["body", "state"],
                        "msg": "state must not be null",
                        "type": "value_error",
                    }
                ],
            )
        if not registry.entries:
            raise ApiError(503, "no active model configured", "model_not_configured")
        validate_size(payload.state)
        try:
            entry = registry.resolve(payload.model)
        except ModelNotFoundError as exc:
            raise systemone_error(exc) from exc
        if not entry.ready:
            raise systemone_error(EngineNotReadyError(entry.model))
        try:
            if hasattr(entry.engine, "decide_one"):
                result = entry.engine.decide_one(
                    payload.state,
                    payload.kind,
                    payload.question,
                    payload.options,
                    payload.criteria,
                )
            else:
                result = _generic_decide(entry.engine, payload)
        except Exception as exc:
            logger.exception("decide inference failed model=%s", entry.model)
            raise systemone_error(exc) from exc
        result.setdefault("model", entry.model)
        return result

    def _generic_decide(item_engine: Any, payload: DecideRequest) -> dict[str, Any]:
        if payload.kind == "choice":
            if not payload.options or len(payload.options) < 2:
                raise ValueError("choice decisions require at least two options")
            questions = {
                "q": {
                    "type": "choice",
                    "instructions": payload.question,
                    "criteria": {option: option for option in payload.options},
                }
            }
        elif payload.kind == "score":
            questions = {
                "q": {
                    "type": "score",
                    "instructions": payload.question,
                    "criteria": payload.criteria
                    or [str(index) for index in range(6)],
                }
            }
        else:
            questions = {
                "q": {"type": payload.kind, "instructions": payload.question}
            }
        answer = item_engine.predict(payload.state, questions)["answers"]["q"]
        if payload.kind == "choice":
            probabilities = answer.get("probabilities") or {}
            options = payload.options or list(probabilities)
            values = [float(probabilities.get(option, 0.0)) for option in options]
            choice = answer.get("choice")
            choice_index = (
                options.index(choice)
                if choice in options
                else max(range(len(values)), key=values.__getitem__)
            )
            return {
                "kind": "choice",
                "options": options,
                "probabilities": values,
                "choice_index": choice_index,
                "choice": options[choice_index],
            }
        if payload.kind == "noul":
            probability = float(answer.get("noul", 0.0))
            return {
                "kind": "noul",
                "options": ["false", "true"],
                "probabilities": [1.0 - probability, probability],
            }
        return {"kind": "score", "score": float(answer.get("score", 0.0))}

    # ------------------------------------------------------------------
    # Policy-driven compatibility surface
    # ------------------------------------------------------------------
    router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])

    @router.get("/policy", tags=["policy"])
    def get_policy() -> dict[str, object]:
        return {
            "version": policy.version,
            "routes": {
                name: {
                    "model_uid": route.model_uid,
                    "description": route.description,
                }
                for name, route in policy.routes.items()
            },
            "safety_signals": list(policy.safety_signals),
        }

    @router.post("/route", response_model=AnswersResponse, tags=["decision"])
    def route(payload: DecisionRequest) -> AnswersResponse:
        validate_size(payload.state)
        rid = request_id(payload)
        backend = service.resolve_backend(payload.backend)
        try:
            raw = service.route(payload.state, backend)
        except Exception as exc:
            raise inference_error(exc) from exc
        logger.info("request_id=%s endpoint=route backend=%s", rid, backend)
        return AnswersResponse(
            request_id=rid,
            policy_version=policy.version,
            checkpoint=response_checkpoint(backend, raw),
            answers=answers(raw),
        )

    @router.post("/safety/check", response_model=DecisionResponse, tags=["decision"])
    def safety_check(payload: DecisionRequest) -> DecisionResponse:
        validate_size(payload.state)
        rid = request_id(payload)
        backend = service.resolve_backend(payload.backend)
        try:
            raw = service.safety(payload.state, backend)
        except Exception as exc:
            raise inference_error(exc) from exc
        matches = service.rule_matches(payload.state)
        logger.info(
            "request_id=%s endpoint=safety backend=%s rule_matches=%d",
            rid,
            backend,
            len(matches),
        )
        return DecisionResponse(
            request_id=rid,
            policy_version=policy.version,
            checkpoint=response_checkpoint(backend, raw),
            answers=answers(raw),
            rule_matches=[match.as_dict() for match in matches],
        )

    @router.post("/decision", response_model=DecisionResponse, tags=["decision"])
    def decision(payload: DecisionRequest) -> DecisionResponse:
        validate_size(payload.state)
        rid = request_id(payload)
        backend = service.resolve_backend(payload.backend)
        try:
            raw = service.decide(payload.state, backend)
        except Exception as exc:
            raise inference_error(exc) from exc
        matches = service.rule_matches(payload.state)
        logger.info(
            "request_id=%s endpoint=decision backend=%s rule_matches=%d",
            rid,
            backend,
            len(matches),
        )
        return DecisionResponse(
            request_id=rid,
            policy_version=policy.version,
            checkpoint=response_checkpoint(backend, raw),
            answers=answers(raw),
            rule_matches=[match.as_dict() for match in matches],
        )

    app.include_router(systemone_router)
    app.include_router(router)
    return app


app = create_app()
