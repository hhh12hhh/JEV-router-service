from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, status

from .config import Settings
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
from .schemas import AnswersResponse, DecisionRequest, DecisionResponse
from .service import DecisionService


logger = logging.getLogger("jev-router")


def create_app(
    settings: Settings | None = None,
    policy: Policy | None = None,
    engine: VLLMDecisionEngine | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.validate()
    policy = policy or load_policy(settings.policy_path)
    if engine is None and settings.enable_local_model:
        engine = VLLMDecisionEngine(settings)
    jev_engine = JevDecisionEngine(settings)
    service = DecisionService(
        engine,
        policy,
        settings.enable_rule_checks,
        jev_engine=jev_engine,
        default_backend=settings.default_backend,
    )

    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if engine is not None:
            logger.info(
                "waiting for vLLM model=%s url=%s",
                settings.vllm_model,
                settings.vllm_base_url,
            )
            engine.load()
            logger.info("vLLM backend ready")
        else:
            logger.info(
                "local model disabled (ENABLE_LOCAL_MODEL=false); using remote Jev at %s",
                settings.jev_api_url,
            )
        yield
        if engine is not None:
            engine.close()

    app = FastAPI(
        title="JEV Router and Safety Service",
        version=settings.service_version,
        description=(
            "Returns calibrated decision probabilities from autotrust/JEV-27B "
            "served by vLLM, or from TypeSafe Jev. It never uses the System 2 "
            "generation path and never applies a decision threshold. Set "
            "ENABLE_LOCAL_MODEL=false to use only the remote Jev API."
        ),
        lifespan=lifespan,
    )

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key is None:
            return
        if x_api_key is None or not hmac.compare_digest(x_api_key, settings.api_key):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid API key")

    def validate_size(payload: DecisionRequest) -> None:
        size = len(json.dumps(payload.state, ensure_ascii=False, default=str))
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

    def answers(raw: dict[str, Any]) -> dict[str, Any] | None:
        return raw.get("answers")

    def response_checkpoint(backend: str, raw: dict[str, Any]) -> str:
        if backend == "jev":
            return str(raw.get("model") or settings.jev_model)
        return settings.vllm_model

    @app.get("/health/live", tags=["health"])
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready", tags=["health"])
    def ready() -> dict[str, object]:
        if not settings.enable_local_model:
            if settings.jev_api_key is None:
                raise HTTPException(
                    status_code=503,
                    detail="JEV_API_KEY is required when ENABLE_LOCAL_MODEL=false",
                )
            return {
                "status": "ready",
                "backend": "jev",
                "model": settings.jev_model,
                "jev": settings.jev_api_url,
                "local_model_enabled": False,
                "loaded_checkpoints": [],
                "policy_version": policy.version,
            }
        if engine is None or not engine.ready:
            raise HTTPException(status_code=503, detail="model is not ready")
        return {
            "status": "ready",
            "backend": "local",
            "model": settings.vllm_model,
            "vllm": settings.vllm_base_url,
            "local_model_enabled": True,
            "loaded_checkpoints": engine.loaded_checkpoints,
            "policy_version": policy.version,
        }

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
        validate_size(payload)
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
        validate_size(payload)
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
        validate_size(payload)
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

    app.include_router(router)
    return app


app = create_app()
