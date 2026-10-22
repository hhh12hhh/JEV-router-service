from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import Settings


class EngineNotReadyError(RuntimeError):
    pass


class LocalModelDisabledError(RuntimeError):
    """Raised when backend=local is requested while the local model is disabled."""


class JevConfigurationError(RuntimeError):
    """Server-side misconfiguration, mapped to 503 rather than a client error."""


class JevInferenceError(RuntimeError):
    pass


class VLLMInferenceError(RuntimeError):
    pass


MAX_UPSTREAM_RESPONSE_BYTES = 10 * 1024 * 1024


def _read_error_body(exc: HTTPError) -> str:
    try:
        return exc.read(2000).decode("utf-8", errors="replace")[:300]
    except OSError:
        return ""
    finally:
        try:
            exc.close()
        except OSError:
            pass


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    headers: dict[str, str],
    error_cls: type[Exception],
    label: str,
) -> dict[str, Any]:
    body = json.dumps(
        payload,
        ensure_ascii=False,
        default=str,
        separators=(",", ":"),
    ).encode("utf-8")
    request = Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            **headers,
        },
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_UPSTREAM_RESPONSE_BYTES + 1)
    except HTTPError as exc:
        detail = _read_error_body(exc)
        raise error_cls(f"{label} returned HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise error_cls(f"{label} request failed: {exc}") from exc

    if len(raw) > MAX_UPSTREAM_RESPONSE_BYTES:
        raise error_cls(f"{label} response exceeds {MAX_UPSTREAM_RESPONSE_BYTES} bytes")

    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise error_cls(f"{label} returned invalid JSON") from exc
    if not isinstance(result, dict):
        raise error_cls(f"{label} returned a non-object JSON response")
    return result


class JevDecisionEngine:
    """Calls TypeSafe AI's official Jev System One HTTP endpoint."""

    def __init__(self, settings: Settings):
        self.api_url = settings.jev_api_url
        self.api_key = settings.jev_api_key
        self.model = settings.jev_model
        self.timeout = settings.jev_timeout_seconds
        self.user_agent = f"jev-router-service/{settings.service_version}"

    def predict(self, state: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]:
        if self.api_key is None:
            raise JevConfigurationError("JEV_API_KEY is required when backend=jev")

        result = _post_json(
            self.api_url,
            {"model": self.model, "state": state, "questions": questions},
            timeout=self.timeout,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": self.user_agent,
            },
            error_cls=JevInferenceError,
            label="Jev",
        )
        if not isinstance(result.get("answers"), dict):
            raise JevInferenceError("Jev response does not contain an answers object")
        return result


class VLLMDecisionEngine:
    """Calls a vLLM server running autotrust/JEV-27B with serve_decide.py.

    Each policy question becomes one POST /v1/decide request. The endpoint returns a
    calibrated probability for every option; the engine maps that back to the answer
    shape the rest of the service already uses (choice / noul / score).
    """

    def __init__(self, settings: Settings):
        self.base_url = settings.vllm_base_url.rstrip("/")
        self.model = settings.vllm_model
        self.timeout = settings.vllm_timeout_seconds
        self.startup_timeout = settings.vllm_startup_timeout_seconds
        self.max_workers = settings.vllm_max_workers
        self.user_agent = f"jev-router-service/{settings.service_version}"
        self._ready = threading.Event()

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    @property
    def loaded_checkpoints(self) -> list[str]:
        return [self.model] if self.ready else []

    def load(self) -> None:
        """Wait until the vLLM server reports healthy, then mark the engine ready."""

        deadline = time.monotonic() + self.startup_timeout
        last_error = "no response yet"
        while time.monotonic() < deadline:
            try:
                request = Request(
                    f"{self.base_url}/health",
                    method="GET",
                    headers={"Accept": "application/json"},
                )
                with urlopen(request, timeout=min(self.timeout, 10.0)) as response:
                    if 200 <= response.status < 300:
                        self._ready.set()
                        return
                    last_error = f"HTTP {response.status}"
            except HTTPError as exc:
                last_error = f"HTTP {exc.code}"
                try:
                    exc.close()
                except OSError:
                    pass
            except (URLError, TimeoutError, OSError) as exc:
                last_error = str(exc)
            time.sleep(2.0)

        raise EngineNotReadyError(
            f"vLLM at {self.base_url} was not ready within "
            f"{self.startup_timeout:g}s: {last_error}"
        )

    def close(self) -> None:
        self._ready.clear()

    def _decide(
        self,
        state: dict[str, Any],
        kind: str,
        question: str,
        options: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": kind,
            "state": state,
            "question": question,
            "thinking": "off",
        }
        if options is not None:
            payload["options"] = options

        result = _post_json(
            f"{self.base_url}/v1/decide",
            payload,
            timeout=self.timeout,
            headers={"User-Agent": self.user_agent},
            error_cls=VLLMInferenceError,
            label="vLLM /v1/decide",
        )

        probabilities = result.get("probabilities")
        if not isinstance(probabilities, list) or not probabilities:
            raise VLLMInferenceError(
                "vLLM /v1/decide response does not contain probabilities"
            )
        try:
            result["probabilities"] = [float(value) for value in probabilities]
        except (TypeError, ValueError) as exc:
            raise VLLMInferenceError(
                "vLLM /v1/decide response contains non-numeric probabilities"
            ) from exc
        return result

    def _answer_for(
        self, state: dict[str, Any], question: dict[str, Any]
    ) -> dict[str, Any]:
        kind = str(question.get("type", "")).strip()
        instructions = str(question.get("instructions", "")).strip()
        if not instructions:
            raise ValueError(f"question type {kind!r} requires instructions")

        if kind == "choice":
            criteria = question.get("criteria") or {}
            if not isinstance(criteria, dict) or len(criteria) < 2:
                raise ValueError("choice questions require at least two criteria")
            names = list(criteria)
            options = [f"{name}: {criteria[name]}" for name in names]
            result = self._decide(state, "choice", instructions, options)
            probabilities = result["probabilities"]
            if len(probabilities) != len(names):
                raise VLLMInferenceError(
                    "vLLM returned a probability vector that does not match the options"
                )
            choice_index = result.get("choice_index")
            if not isinstance(choice_index, int) or not 0 <= choice_index < len(names):
                choice_index = max(
                    range(len(probabilities)), key=probabilities.__getitem__
                )
            return {
                "choice": names[choice_index],
                "confidence": probabilities[choice_index],
                "probabilities": {
                    name: probability
                    for name, probability in zip(names, probabilities)
                },
            }

        if kind == "noul":
            result = self._decide(state, "noul", instructions)
            probabilities = result["probabilities"]
            if len(probabilities) != 2:
                raise VLLMInferenceError(
                    "vLLM noul response must contain [P(false), P(true)]"
                )
            return {"noul": probabilities[1]}

        if kind == "score":
            result = self._decide(state, "score", instructions)
            probabilities = result["probabilities"]
            if len(probabilities) != 6:
                raise VLLMInferenceError(
                    "vLLM score response must contain six probabilities"
                )
            return {
                "score": sum(
                    index * value for index, value in enumerate(probabilities)
                ),
                "probabilities": {
                    str(index): value for index, value in enumerate(probabilities)
                },
            }

        raise ValueError(f"unsupported question type: {kind}")

    def predict(
        self, state: dict[str, Any], questions: dict[str, Any]
    ) -> dict[str, Any]:
        if not self.ready:
            raise EngineNotReadyError("vLLM backend is not ready")
        if not questions:
            raise ValueError("questions must not be empty")

        items = list(questions.items())
        workers = max(1, min(self.max_workers, len(items)))

        if workers == 1:
            answers = {
                qid: self._answer_for(state, question) for qid, question in items
            }
        else:
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="vllm-decide"
            ) as pool:
                futures = [
                    (qid, pool.submit(self._answer_for, state, question))
                    for qid, question in items
                ]
                answers = {qid: future.result() for qid, future in futures}

        return {"answers": answers, "model": self.model}
