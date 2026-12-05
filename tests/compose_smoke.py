"""Run against an already started test stack, using only Python's standard library.

export COMPOSE_PROJECT_NAME=smoke-feed API_PORT=18000 UI_PORT=18501
docker compose up -d --build
python tests/compose_smoke.py
"""

import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
LOCAL_HTTP = build_opener(ProxyHandler({}))


def compose(*args):
    return subprocess.check_output(
        ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"), *args],
        cwd=ROOT, text=True,
    ).strip()


def verify_test_project():
    project = os.getenv("COMPOSE_PROJECT_NAME", "")
    if not project.startswith("smoke-"):
        raise SystemExit("Set COMPOSE_PROJECT_NAME to a dedicated smoke-* project.")

    for service, internal_port, var in [("api", 8000, "API_PORT"), ("ui", 8501, "UI_PORT")]:
        port = os.getenv(var)
        if not port or port in {"8000", "8501"}:
            raise SystemExit(f"Set {var} to a dedicated port.")
        address = compose("port", service, str(internal_port))
        if address != f"127.0.0.1:{port}":
            raise SystemExit(f"{project}/{service} is published on {address}, expected {var}={port}.")

    required = {"api", "ui", "worker", "simulator", "writer", "postgres", "kafka"}
    running = set(compose("ps", "--status", "running", "--services").splitlines())
    if missing := required - running:
        raise SystemExit(f"Start the complete test stack first. Missing: {sorted(missing)}")


def request(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    url = f"http://127.0.0.1:{os.environ['API_PORT']}{path}"
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with LOCAL_HTTP.open(req, timeout=5) as response:
        if body is not None:
            assert response.status == 202
        return json.load(response)


def wait_for(description, check, *, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if value := check():
                return value
        except HTTPError as exc:
            if exc.code not in (404, 503):
                raise
        except (URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError(description)


def main():
    verify_test_project()
    wait_for("API readiness", lambda: request("/health/ready"))
    comment_id = str(uuid4())
    path = f"/comments/{comment_id}"
    text = "Какой же ты тупой идиот, придурок!"

    try:
        compose("stop", "-t", "3", "ui", "worker")
        seen = {row["comment_id"] for row in request("/comments")["items"]}
        request("/comments", {"comment_id": comment_id, "text": text})
        pending = wait_for("pending manual comment", lambda: request(path))
        assert pending["status"] == "pending" and pending["is_toxic"] is None
        assert pending["comment_id"] == comment_id and pending["text"] == text
        print("Manual comment is visible before scoring.", flush=True)

        def new_simulated_comment():
            return any(row["source"] == "simulator" and row["comment_id"] not in seen
                       for row in request("/comments")["items"])

        wait_for("simulator with UI stopped", new_simulated_comment)
        print("Simulator is posting while the UI is stopped.", flush=True)

        compose("start", "worker")

        def finished_comment():
            row = request(path)
            return row if row["status"] != "pending" else None

        scored = wait_for("manual comment scoring", finished_comment, seconds=60)
        assert scored["status"] == "processed" and scored["is_toxic"] is True
        assert scored["comment_id"] == comment_id and scored["text"] == text
        assert scored["model_version"] and scored["toxicity_score"] >= scored["threshold"]
        print(f"Same comment marked toxic by model {scored['model_version']}.", flush=True)

        compose("restart", "-t", "3", "postgres", "writer", "api")
        wait_for("API readiness after restart", lambda: request("/health/ready"))
        assert request(path) == scored
        print("Full scored record survived the restart.", flush=True)
    finally:
        compose("start", "worker", "ui")


if __name__ == "__main__":
    main()
