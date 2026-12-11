from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import ModelEndpoint, Settings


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


def _estimate_usage(state: Any, questions: dict[str, Any]) -> dict[str, int]:
    """Best-effort token usage when the upstream server does not report it.

    The bare ``/v1/decide`` protocol returns probabilities only, so the gateway
    reports a conservative character-based estimate instead of inventing exact
    tokenizer counts.  System One upstreams that return ``usage`` are passed
    through unchanged.
    """

    serialized = json.dumps(
        {"state": state, "questions": questions},
        ensure_ascii=False,
        default=str,
        separators=(",", ":"),
    )
    return {"input_tokens": max(1, len(serialized) // 4), "output_tokens": 0}


def _normalize_usage(
    usage: Any, state: Any, questions: dict[str, Any]
) -> dict[str, Any]:
    if isinstance(usage, dict):
        normalized = dict(usage)
        if "input_tokens" not in normalized and "prompt_tokens" in normalized:
            normalized["input_tokens"] = normalized["prompt_tokens"]
        normalized.setdefault("output_tokens", 0)
        if isinstance(normalized.get("input_tokens"), int):
            return normalized
    return _estimate_usage(state, questions)


def _coerce_probability(value: Any, label: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise VLLMInferenceError(f"{label} contains a non-numeric probability") from exc


class JevDecisionEngine:
    """Calls TypeSafe AI's official Jev System One HTTP endpoint.

    The official endpoint already speaks the System One contract, so this
    engine is also the reference for the ``systemone`` protocol branch.
    """

    protocol = "systemone"

    def __init__(self, settings: Settings):
        self.api_url = settings.jev_api_url
        self.api_key = settings.jev_api_key
        self.model = settings.jev_model
        self.timeout = settings.jev_timeout_seconds
        self.user_agent = f"jev-router-service/{settings.service_version}"
        self.aliases = ("jev-latest", "jev", "typesafe")
        self.remote = True

    @property
    def ready(self) -> bool:
        return True

    @property
    def loaded_checkpoints(self) -> list[str]:
        return []

    def load(self) -> None:
        return None

    def close(self) -> None:
        return None

    def predict(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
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
        result.setdefault("model", self.model)
        result["usage"] = _normalize_usage(result.get("usage"), state, questions)
        return result


class VLLMDecisionEngine:
    """One locally served decision model behind the gateway.

    ``protocol="decide"`` is autotrust/JEV-27B's bare endpoint: one
    ``POST /v1/decide`` per question.  ``protocol="systemone"`` is used by
    KnowLine and GLiDE, whose servers already expose TypeSafe's
    ``POST /v1/systemone`` contract; the whole question batch is forwarded in
    one request there.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        model: str | None = None,
        base_url: str | None = None,
        protocol: str = "decide",
        aliases: tuple[str, ...] = (),
        timeout_seconds: float | None = None,
        startup_timeout_seconds: float | None = None,
        max_workers: int | None = None,
        health_path: str = "/health",
        remote: bool = False,
        api_key: str | None = None,
    ):
        self.base_url = (base_url or settings.vllm_base_url).rstrip("/")
        self.model = model or settings.vllm_model
        self.protocol = protocol
        self.aliases = aliases
        self.timeout = (
            settings.vllm_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self.startup_timeout = (
            settings.vllm_startup_timeout_seconds
            if startup_timeout_seconds is None
            else startup_timeout_seconds
        )
        self.max_workers = settings.vllm_max_workers if max_workers is None else max_workers
        self.health_path = health_path
        self.remote = remote
        self.api_key = api_key
        self.user_agent = f"jev-router-service/{settings.service_version}"
        self._ready = threading.Event()

    @classmethod
    def from_endpoint(cls, settings: Settings, endpoint: ModelEndpoint) -> "VLLMDecisionEngine":
        return cls(
            settings,
            model=endpoint.model,
            base_url=endpoint.base_url,
            protocol=endpoint.protocol,
            aliases=endpoint.aliases,
            timeout_seconds=endpoint.timeout_seconds,
            startup_timeout_seconds=endpoint.startup_timeout_seconds,
            max_workers=endpoint.max_workers,
            health_path=endpoint.health_path,
            remote=endpoint.remote,
            api_key=endpoint.api_key,
        )

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": self.user_agent}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    @property
    def loaded_checkpoints(self) -> list[str]:
        return [self.model] if self.ready else []

    def load(self) -> None:
        """Wait until the model server reports healthy, then mark the engine ready."""

        deadline = time.monotonic() + self.startup_timeout
        last_error = "no response yet"
        paths: list[str] = []
        for path in (self.health_path, "/health", "/v1/models"):
            if path and path not in paths:
                paths.append(path)

        while time.monotonic() < deadline:
            retry_after_sleep = False
            for index, path in enumerate(paths):
                try:
                    request = Request(
                        f"{self.base_url}{path}",
                        method="GET",
                        headers={"Accept": "application/json", **self._headers()},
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
                    if exc.code in {404, 405} and index < len(paths) - 1:
                        continue
                except (URLError, TimeoutError, OSError) as exc:
                    last_error = str(exc)
                    retry_after_sleep = True
                    break
            if retry_after_sleep or time.monotonic() < deadline:
                time.sleep(2.0)

        raise EngineNotReadyError(
            f"model server at {self.base_url} was not ready within "
            f"{self.startup_timeout:g}s: {last_error}"
        )

    def close(self) -> None:
        self._ready.clear()

    def _decide(
        self,
        state: Any,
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
        return self.raw_decide(payload)

    def raw_decide(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Forward a bare ``/v1/decide`` request to a ``decide`` upstream."""

        body = dict(payload)
        body.pop("model", None)
        body.setdefault("thinking", "off")
        result = _post_json(
            f"{self.base_url}/v1/decide",
            body,
            timeout=self.timeout,
            headers=self._headers(),
            error_cls=VLLMInferenceError,
            label="vLLM /v1/decide",
        )
        probabilities = result.get("probabilities")
        if not isinstance(probabilities, list) or not probabilities:
            raise VLLMInferenceError(
                "vLLM /v1/decide response does not contain probabilities"
            )
        result["probabilities"] = [
            _coerce_probability(value, "vLLM /v1/decide") for value in probabilities
        ]
        return result

    def _answer_for(self, state: Any, question: dict[str, Any]) -> dict[str, Any]:
        kind = str(question.get("type", "")).strip()
        instructions = str(question.get("instructions", "")).strip()
        if not instructions:
            raise ValueError(f"question type {kind!r} requires instructions")

        if kind == "choice":
            criteria = question.get("criteria") or {}
            if not isinstance(criteria, dict) or len(criteria) < 1:
                raise ValueError("choice questions require at least one criterion")
            names = list(criteria)
            options = [
                f"{name}: {criteria[name]}" if criteria[name] else name
                for name in names
            ]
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
                "type": "choice",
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
            return {"type": "noul", "noul": probabilities[1]}

        if kind == "score":
            result = self._decide(state, "score", instructions)
            probabilities = result["probabilities"]
            if len(probabilities) < 2:
                raise VLLMInferenceError(
                    "vLLM score response must contain at least two probabilities"
                )
            criteria = question.get("criteria")
            if isinstance(criteria, list) and criteria and len(criteria) != len(
                probabilities
            ):
                raise ValueError(
                    "this backend requires exactly "
                    f"{len(probabilities)} score criteria levels, got {len(criteria)}"
                )
            legend = (
                {str(index): str(level) for index, level in enumerate(criteria)}
                if isinstance(criteria, list) and criteria
                else {str(index): str(index) for index in range(len(probabilities))}
            )
            return {
                "type": "score",
                "score": sum(
                    index * value for index, value in enumerate(probabilities)
                ),
                "confidence": max(probabilities),
                "legend": legend,
                "probabilities": {
                    str(index): value for index, value in enumerate(probabilities)
                },
            }

        raise ValueError(f"unsupported question type: {kind}")

    def _predict_decide(
        self, state: Any, questions: dict[str, Any]
    ) -> dict[str, Any]:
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

        return {
            "answers": answers,
            "model": self.model,
            "usage": _estimate_usage(state, questions),
        }

    def _normalize_answers(
        self, questions: dict[str, Any], answers: dict[str, Any]
    ) -> dict[str, Any]:
        """Fill in TypeSafe fields a native System One server may omit."""

        normalized: dict[str, Any] = {}
        for qid, question in questions.items():
            answer = answers.get(qid)
            if not isinstance(answer, dict):
                raise VLLMInferenceError(
                    f"System One response is missing a valid answer for {qid!r}"
                )
            answer = dict(answer)
            kind = str(question.get("type", "")).strip()
            answer.setdefault("type", kind)
            probabilities = answer.get("probabilities")

            if kind == "choice":
                criteria = question.get("criteria") or {}
                names = list(criteria) if isinstance(criteria, dict) else []
                if isinstance(probabilities, list):
                    values = [
                        _coerce_probability(value, "System One choice")
                        for value in probabilities
                    ]
                    if names and len(values) == len(names):
                        mapped = dict(zip(names, values))
                    else:
                        mapped = {str(index): value for index, value in enumerate(values)}
                    answer["probabilities"] = mapped
                elif isinstance(probabilities, dict):
                    mapped = {
                        str(name): _coerce_probability(
                            value, "System One choice"
                        )
                        for name, value in probabilities.items()
                    }
                    answer["probabilities"] = mapped
                else:
                    mapped = {}
                if mapped:
                    if "choice" not in answer:
                        answer["choice"] = max(mapped, key=mapped.__getitem__)
                    if "confidence" not in answer:
                        answer["confidence"] = max(mapped.values())
            elif kind == "noul":
                if "noul" not in answer:
                    if isinstance(probabilities, list) and len(probabilities) == 2:
                        answer["noul"] = _coerce_probability(
                            probabilities[1], "System One noul"
                        )
                    elif isinstance(probabilities, dict):
                        for key in ("true", "True", "yes", "1"):
                            if key in probabilities:
                                answer["noul"] = _coerce_probability(
                                    probabilities[key], "System One noul"
                                )
                                break
                if "noul" not in answer:
                    raise VLLMInferenceError(
                        f"System One response is missing noul for {qid!r}"
                    )
            elif kind == "score":
                # GLiDE returns the arg-max level in ``score`` and the
                # probability-weighted value in ``expected_level``.  TypeSafe's
                # contract calls the expected value ``score``.
                if "expected_level" in answer:
                    answer["score"] = _coerce_probability(
                        answer["expected_level"], "System One score"
                    )
                elif "score" not in answer and isinstance(probabilities, list):
                    values = [
                        _coerce_probability(value, "System One score")
                        for value in probabilities
                    ]
                    answer["score"] = sum(
                        index * value for index, value in enumerate(values)
                    )
                elif "score" not in answer and isinstance(probabilities, dict):
                    values = [
                        _coerce_probability(value, "System One score")
                        for _, value in sorted(
                            probabilities.items(), key=lambda item: int(item[0])
                        )
                    ]
                    answer["score"] = sum(
                        index * value for index, value in enumerate(values)
                    )
                if isinstance(probabilities, list):
                    answer["probabilities"] = {
                        str(index): _coerce_probability(value, "System One score")
                        for index, value in enumerate(probabilities)
                    }
                criteria = question.get("criteria")
                if "legend" not in answer:
                    answer["legend"] = (
                        {
                            str(index): str(level)
                            for index, level in enumerate(criteria)
                        }
                        if isinstance(criteria, list) and criteria
                        else {
                            str(index): str(index)
                            for index in range(
                                len(answer.get("probabilities") or {})
                            )
                        }
                    )
                if "confidence" not in answer and isinstance(
                    answer.get("probabilities"), dict
                ):
                    values = [
                        _coerce_probability(value, "System One score")
                        for value in answer["probabilities"].values()
                    ]
                    if values:
                        answer["confidence"] = max(values)

            allowed = {
                "choice": {"type", "choice", "confidence", "probabilities"},
                "noul": {"type", "noul"},
                "score": {"type", "score", "confidence", "legend", "probabilities"},
            }.get(kind)
            if allowed is not None:
                answer = {key: value for key, value in answer.items() if key in allowed}
            normalized[qid] = answer
        return normalized

    def _predict_systemone(
        self, state: Any, questions: dict[str, Any]
    ) -> dict[str, Any]:
        result = _post_json(
            f"{self.base_url}/v1/systemone",
            {"model": self.model, "state": state, "questions": questions},
            timeout=self.timeout,
            headers=self._headers(),
            error_cls=VLLMInferenceError,
            label="System One /v1/systemone",
        )
        answers = result.get("answers")
        if not isinstance(answers, dict):
            raise VLLMInferenceError(
                "System One response does not contain an answers object"
            )
        return {
            "answers": self._normalize_answers(questions, answers),
            "model": (
                str(result.get("model") or self.model)
                if self.remote
                else self.model
            ),
            "usage": _normalize_usage(result.get("usage"), state, questions),
        }

    def predict(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        if not self.ready:
            raise EngineNotReadyError("model backend is not ready")
        if not questions:
            raise ValueError("questions must not be empty")
        if self.protocol == "systemone":
            return self._predict_systemone(state, questions)
        return self._predict_decide(state, questions)

    def decide_one(
        self,
        state: Any,
        kind: str,
        question: str,
        options: list[str] | None = None,
        criteria: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run one bare decision, converting through System One when needed."""

        if self.protocol == "decide":
            payload: dict[str, Any] = {"kind": kind, "state": state, "question": question}
            if options is not None:
                payload["options"] = options
            return self.raw_decide(payload)

        if kind == "choice":
            if not options or len(options) < 1:
                raise ValueError("choice decisions require at least one option")
            criteria = {option: option for option in options}
            questions = {
                "q": {
                    "type": "choice",
                    "instructions": question,
                    "criteria": criteria,
                }
            }
        elif kind == "noul":
            questions = {"q": {"type": "noul", "instructions": question}}
        elif kind == "score":
            questions = {
                "q": {
                    "type": "score",
                    "instructions": question,
                    "criteria": criteria or [str(index) for index in range(6)],
                }
            }
        else:
            raise ValueError(f"unsupported question kind: {kind}")

        answer = self.predict(state, questions)["answers"]["q"]
        if kind == "choice":
            probabilities = answer.get("probabilities") or {}
            values = [_coerce_probability(probabilities.get(name, 0.0), "choice") for name in options]
            choice = answer.get("choice")
            choice_index = options.index(choice) if choice in options else max(
                range(len(values)), key=values.__getitem__
            )
            return {
                "kind": "choice",
                "options": options,
                "probabilities": values,
                "choice_index": choice_index,
                "choice": options[choice_index],
                "protocol": "systemone-converted",
            }
        if kind == "noul":
            probability = _coerce_probability(answer.get("noul", 0.0), "noul")
            return {
                "kind": "noul",
                "options": ["false", "true"],
                "probabilities": [1.0 - probability, probability],
                "protocol": "systemone-converted",
            }
        probabilities = answer.get("probabilities") or {}
        if isinstance(probabilities, dict) and probabilities:
            ordered = [
                _coerce_probability(value, "score")
                for _, value in sorted(probabilities.items(), key=lambda item: int(item[0]))
            ]
        else:
            ordered = []
        return {
            "kind": "score",
            "score": _coerce_probability(answer.get("score", 0.0), "score"),
            "probabilities": ordered,
            "protocol": "systemone-converted",
        }
