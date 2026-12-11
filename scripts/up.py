#!/usr/bin/env python3
"""Start only the Compose services for the ACTIVE_MODEL in .env.

This avoids pulling/building unrelated model images when Compose would
otherwise resolve every service in docker-compose.yml.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SERVICE_MAP = {
    "jev27": ["jev27-vllm", "jev27-router"],
    "autotrust/jev-27b": ["jev27-vllm", "jev27-router"],
    "jev-27b": ["jev27-vllm", "jev27-router"],
    "jev-local": ["jev27-vllm", "jev27-router"],
    "knowline_26b": ["knowline26b", "jev27-router"],
    "pelaai/knowline-26b-a4b-gen2.5": ["knowline26b", "jev27-router"],
    "knowline-26b": ["knowline26b", "jev27-router"],
    "knowline-26b-a4b": ["knowline26b", "jev27-router"],
    "openjev_11": ["openjev11-vllm", "openjev11-helper", "jev27-router"],
    "openjev/openjev-1.1": ["openjev11-vllm", "openjev11-helper", "jev27-router"],
    "openjev": ["openjev11-vllm", "openjev11-helper", "jev27-router"],
    "openjev-1.1": ["openjev11-vllm", "openjev11-helper", "jev27-router"],
    "openjev-27b": ["openjev11-vllm", "openjev11-helper", "jev27-router"],
    "open-jev": ["openjev11-vllm", "openjev11-helper", "jev27-router"],
    "glide_27b": ["glide27b", "jev27-router"],
    "fastino/glide-27b": ["glide27b", "jev27-router"],
    "glide": ["glide27b", "jev27-router"],
    "glide-27b": ["glide27b", "jev27-router"],
    "fastino/glide": ["glide27b", "jev27-router"],
    "typesafe": ["jev27-router"],
    "jev-latest": ["jev27-router"],
    "jev": ["jev27-router"],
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


def main() -> int:
    env = load_env(ROOT / ".env")
    selector = (
        env.get("ACTIVE_MODEL")
        or env.get("DEFAULT_JEV_MODEL")
        or "JEV27"
    ).strip()
    services = SERVICE_MAP.get(selector.lower())
    if services is None:
        print(
            f"Unknown ACTIVE_MODEL={selector!r}. "
            f"Expected one of: {', '.join(sorted(SERVICE_MAP))}",
            file=sys.stderr,
        )
        return 2

    offline = "--offline" in sys.argv or "--no-build" in sys.argv
    dry_run = "--dry-run" in sys.argv
    if offline:
        command = [
            "docker",
            "compose",
            "up",
            "-d",
            "--no-build",
            "--pull",
            "never",
            *services,
        ]
    else:
        command = ["docker", "compose", "up", "-d", "--build", *services]
    print("ACTIVE_MODEL=%s -> %s" % (selector, " ".join(services)))
    print("+", " ".join(command))
    if dry_run:
        return 0
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
