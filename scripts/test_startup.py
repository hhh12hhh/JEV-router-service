#!/usr/bin/env python3
"""Startup smoke test for the single-active JEV gateway.

Usage:
    python scripts/test_startup.py

It reads .env, waits for the selected model and the gateway to become ready,
then calls /v1/models and /v1/systemone with choice/noul/score questions.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

SELECTORS = {
    "jev27": "JEV27",
    "autotrust/jev-27b": "JEV27",
    "jev-27b": "JEV27",
    "jev-local": "JEV27",
    "knowline_26b": "KNOWLINE_26B",
    "pelaai/knowline-26b-a4b-gen2.5": "KNOWLINE_26B",
    "knowline-26b": "KNOWLINE_26B",
    "knowline-26b-a4b": "KNOWLINE_26B",
    "openjev_11": "OPENJEV_11",
    "openjev/openjev-1.1": "OPENJEV_11",
    "openjev": "OPENJEV_11",
    "openjev-1.1": "OPENJEV_11",
    "openjev-27b": "OPENJEV_11",
    "open-jev": "OPENJEV_11",
    "glide_27b": "GLIDE_27B",
    "fastino/glide-27b": "GLIDE_27B",
    "glide": "GLIDE_27B",
    "glide-27b": "GLIDE_27B",
    "fastino/glide": "GLIDE_27B",
    "typesafe": "TYPESAFE",
    "jev-latest": "TYPESAFE",
    "jev": "TYPESAFE",
}


def load_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


ENV = load_env(ROOT / ".env")
ACTIVE = (ENV.get("ACTIVE_MODEL") or ENV.get("DEFAULT_JEV_MODEL") or "JEV27").strip()
BACKEND = SELECTORS.get(ACTIVE.lower())
PORT = ENV.get("PORT", "8200")
BASE = f"http://127.0.0.1:{PORT}"
SERVICE_KEY = ENV.get("SERVICE_API_KEY", "")
WAIT_SECONDS = int(ENV.get("STARTUP_WAIT_SECONDS", "1800"))
REQUEST_TIMEOUT = int(ENV.get("TEST_REQUEST_TIMEOUT_SECONDS", "180"))


def backend_config() -> tuple[str, list[str], list[dict[str, str]], list[str], str]:
    """Return (expected_model, health_urls, request_headers, services, token)."""

    if BACKEND == "JEV27":
        port = ENV.get("JEV27_PORT", "8000")
        return (
            ENV.get("JEV27_MODEL", "autotrust/JEV-27B"),
            [f"http://127.0.0.1:{port}/health", f"http://127.0.0.1:{port}/v1/decide/info"],
            {},
            ["jev27-vllm", "jev27-router"],
            SERVICE_KEY,
        )
    if BACKEND == "KNOWLINE_26B":
        port = ENV.get("KNOWLINE_26B_PORT", "8080")
        return (
            ENV.get("KNOWLINE_26B_MODEL", "PelaAI/KnowLine-26B-A4B-Gen2.5"),
            [f"http://127.0.0.1:{port}/health"],
            {},
            ["knowline26b", "jev27-router"],
            SERVICE_KEY,
        )
    if BACKEND == "OPENJEV_11":
        helper_port = ENV.get("OPENJEV_11_PORT", "8081")
        vllm_port = ENV.get("OPENJEV_11_VLLM_PORT", "18000")
        shim_token = ENV.get("OPENJEV_11_SHIM_TOKEN", "")
        return (
            ENV.get("OPENJEV_11_MODEL", "openjev/OpenJev-1.1"),
            [
                f"http://127.0.0.1:{vllm_port}/health",
                f"http://127.0.0.1:{helper_port}/v1/version",
            ],
            {"Authorization": f"Bearer {shim_token}"} if shim_token else {},
            ["openjev11-vllm", "openjev11-helper", "jev27-router"],
            SERVICE_KEY,
        )
    if BACKEND == "GLIDE_27B":
        port = ENV.get("GLIDE_27B_PORT", "8082")
        return (
            ENV.get("GLIDE_27B_MODEL", "fastino/GLiDE-27B"),
            [f"http://127.0.0.1:{port}/health"],
            {},
            ["glide27b", "jev27-router"],
            SERVICE_KEY,
        )
    if BACKEND == "TYPESAFE":
        return (
            ENV.get("JEV_MODEL", "jev-latest"),
            [],
            {},
            ["jev27-router"],
            SERVICE_KEY,
        )
    raise SystemExit(
        f"Unknown ACTIVE_MODEL={ACTIVE!r}; expected one of {sorted(SELECTORS)}"
    )


def http_request(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> tuple[int, dict[str, str], bytes]:
    body = None
    request_headers = {"Accept": "application/json", **(headers or {})}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=body, method=method, headers=request_headers
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"{method} {url} failed: {error}") from error


def wait_for_urls(name: str, urls: list[str]) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    pending = list(urls)
    started = time.monotonic()
    while pending:
        for url in list(pending):
            try:
                status, _, body = http_request("GET", url, timeout=10)
            except RuntimeError:
                continue
            if 200 <= status < 300:
                pending.remove(url)
                print(f"[ok] {name}: {url}")
            elif time.monotonic() >= deadline:
                raise RuntimeError(
                    f"{name} did not become healthy: {url} -> HTTP {status}: "
                    f"{body[:300].decode('utf-8', errors='replace')}"
                )
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{name} still not healthy: {pending}")
        print(f"[wait] {name} ({len(pending)} endpoint(s), {int(time.monotonic() - started)}s)")
        time.sleep(5)


def wait_for_gateway() -> dict[str, Any]:
    deadline = time.monotonic() + WAIT_SECONDS
    started = time.monotonic()
    last = ""
    while time.monotonic() < deadline:
        try:
            status, headers, body = http_request(
                "GET", f"{BASE}/health/ready", timeout=10
            )
        except RuntimeError as error:
            last = str(error)
            status, headers, body = 0, {}, b""
        if status == 200:
            print(f"[ok] gateway ready after {int(time.monotonic() - started)}s")
            return json.loads(body.decode("utf-8"))
        last = body[:300].decode("utf-8", errors="replace")
        print(f"[wait] gateway {int(time.monotonic() - started)}s: HTTP {status} {last}")
        time.sleep(5)
    raise RuntimeError(f"gateway did not become ready: {last}")


def check_compose(services: list[str]) -> None:
    try:
        result = subprocess.run(
            [
                "docker",
                "compose",
                "ps",
                "--services",
                "--filter",
                "status=running",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as error:
        print(f"[warn] docker compose ps unavailable: {error}")
        return
    running = set(result.stdout.split())
    missing = [service for service in services if service not in running]
    if missing:
        print(f"[warn] not running: {', '.join(missing)} (health checks still decide)")
    else:
        print(f"[ok] compose services running: {', '.join(services)}")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    if BACKEND is None:
        print(
            f"Unknown ACTIVE_MODEL={ACTIVE!r}; expected one of {sorted(SELECTORS)}",
            file=sys.stderr,
        )
        return 2

    expected_model, health_urls, health_headers, services, gateway_token = backend_config()
    print(f"ACTIVE_MODEL={ACTIVE} backend={BACKEND}")
    print(f"gateway={BASE} expected_model={expected_model}")

    check_compose(services)
    if health_urls:
        if health_headers:
            # OpenJev helper health may require SHIM_TOKEN; add it just for this check.
            original = http_request
            for url in health_urls:
                deadline = time.monotonic() + WAIT_SECONDS
                while True:
                    try:
                        status, _, body = original(
                            "GET", url, headers=health_headers, timeout=10
                        )
                    except RuntimeError:
                        status, body = 0, b""
                    if 200 <= status < 300:
                        print(f"[ok] model: {url}")
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"model not healthy: {url} -> HTTP {status}")
                    time.sleep(5)
        else:
            wait_for_urls("model", health_urls)

    ready = wait_for_gateway()
    print(f"[ok] /health/ready: {ready.get('model')}")

    gateway_headers = (
        {"Authorization": f"Bearer {gateway_token}"} if gateway_token else {}
    )
    status, _, body = http_request(
        "GET", f"{BASE}/v1/models", headers=gateway_headers
    )
    require(status == 200, f"/v1/models returned HTTP {status}")
    models = json.loads(body.decode("utf-8")).get("models", [])
    require(len(models) == 1, f"/v1/models must list exactly one model, got {models}")
    require(
        models[0].get("name") == expected_model,
        f"/v1/models name={models[0].get('name')!r}, expected {expected_model!r}",
    )
    print(f"[ok] /v1/models: {expected_model}")

    questions = {
        "route": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "Payments, invoices, refunds",
                "shipping": "Delivery or address issues",
                "technical": "Bugs or outages",
            },
        },
        "urgent": {
            "type": "noul",
            "instructions": "Is the request time-sensitive?",
        },
        "priority": {
            "type": "score",
            "instructions": "How urgent is this?",
            "criteria": ["none", "low", "medium", "high", "urgent", "critical"],
        },
    }
    request_body = {
        "model": expected_model,
        "state": (
            "Customer message: order 4821 was delivered to the wrong address "
            "and the customer wants it re-sent today."
        ),
        "questions": questions,
    }
    status, _, body = http_request(
        "POST",
        f"{BASE}/v1/systemone",
        payload=request_body,
        headers=gateway_headers,
        timeout=REQUEST_TIMEOUT,
    )
    require(status == 200, f"/v1/systemone returned HTTP {status}: {body[:500]}")
    payload = json.loads(body.decode("utf-8"))
    answers = payload.get("answers") or {}

    require(set(answers) == set(questions), f"answers keys mismatch: {set(answers)}")
    require(answers["route"].get("type") == "choice", "route is not choice")
    require(answers["route"].get("choice") in questions["route"]["criteria"], "bad choice")
    require(answers["urgent"].get("type") == "noul", "urgent is not noul")
    require(0.0 <= float(answers["urgent"]["noul"]) <= 1.0, "bad noul")
    require(answers["priority"].get("type") == "score", "priority is not score")
    require(isinstance(answers["priority"].get("score"), (int, float)), "bad score")

    for name in ("route", "priority"):
        probabilities = answers[name].get("probabilities")
        require(isinstance(probabilities, dict) and probabilities, f"{name} probabilities")
        total = sum(float(value) for value in probabilities.values())
        require(0.97 <= total <= 1.03, f"{name} probabilities sum to {total:.4f}")

    usage = payload.get("usage") or {}
    require(isinstance(usage.get("input_tokens"), int), "usage.input_tokens")
    require(isinstance(usage.get("output_tokens"), int), "usage.output_tokens")
    if BACKEND != "TYPESAFE":
        require(
            payload.get("model") == expected_model,
            f"response model={payload.get('model')!r}, expected {expected_model!r}",
        )

    print(
        "[PASS] route=%s urgent=%.3f priority=%.2f"
        % (
            answers["route"]["choice"],
            float(answers["urgent"]["noul"]),
            float(answers["priority"]["score"]),
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        raise SystemExit(1)
