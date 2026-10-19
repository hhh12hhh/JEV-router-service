"""Manual client for a running router. Not part of the unit test suite."""

import pprint

import requests


BASE = "http://127.0.0.1:8200"
KEY = None  # set this when SERVICE_API_KEY is configured

# model_uid values exposed by config/policy.yaml (informational only)
ROUTES = {"fast": "Qwen3-8B", "general": "Qwen3-32B", "reasoning": "GLM-5.3"}
REVIEW, BLOCK = 0.60, 0.90  # starting points; recalibrate on real traffic


def decide(text, context=None, backend="local"):
    response = requests.post(
        f"{BASE}/v1/decision",
        headers={"X-API-Key": KEY} if KEY else {},
        json={"backend": backend, "state": {"request": text, "context": context or {}}},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    result = decide("分析这个多线程 CUDA 程序为什么偶尔发生非法内存访问")
    pprint.pprint(result)

    # answers = result["answers"] or {}
    # risk = max(
    #     (value.get("noul", 0.0) for key, value in answers.items() if key.startswith("safety__")),
    #     default=0.0,
    # )
    #
    # if result.get("rule_matches") or risk >= BLOCK:
    #     action, model = "block", None
    # elif risk >= REVIEW:
    #     action, model = "review", None
    # else:
    #     action = "allow"
    #     model = ROUTES[answers["routing__target_model"]["choice"]]
    #
    # print(action, model, risk)
