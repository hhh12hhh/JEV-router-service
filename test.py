"""Manual client for a running JEV System One gateway.

Not part of the unit test suite.  Start the gateway first, then:

    python test.py
"""

from __future__ import annotations

import json
import os
import urllib.request


BASE = os.getenv("JEV_BASE_URL", "http://127.0.0.1:8200")
KEY = os.getenv("SERVICE_API_KEY")
MODEL = os.getenv("DEFAULT_JEV_MODEL", "autotrust/JEV-27B")


def systemone(state, questions, model=MODEL):
    payload = {"model": model, "state": state, "questions": questions}
    request = urllib.request.Request(
        f"{BASE}/v1/systemone",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    if KEY:
        request.add_header("Authorization", f"Bearer {KEY}")
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read().decode("utf-8"))


if __name__ == "__main__":
    result = systemone(
        "Order #4821 was delivered to the wrong address and the customer wants it re-sent today.",
        {
            "action": {
                "type": "choice",
                "instructions": "What should support do next?",
                "criteria": {
                    "resend": "Re-ship the order",
                    "refund": "Refund the order",
                    "investigate": "Open a carrier investigation",
                },
            },
            "urgent": {
                "type": "noul",
                "instructions": "Is the request time-sensitive?",
            },
            "priority": {
                "type": "score",
                "instructions": "How urgent is this?",
                "criteria": ["None", "Low", "Medium", "High", "Urgent", "Critical"],
            },
        },
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
