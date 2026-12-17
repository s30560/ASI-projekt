import argparse
import os
import sqlite3
import sys
from pathlib import Path

import httpx

SAMPLE_PAYLOAD = {
    "Administrative": 2,
    "Administrative_Duration": 45.5,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 15,
    "ProductRelated_Duration": 420.0,
    "BounceRates": 0.01,
    "ExitRates": 0.03,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def run_smoke_test(base_url: str, api_key: str, sqlite_path: str | None) -> None:
    with httpx.Client(base_url=base_url, timeout=10.0) as client:
        # 1. GET /healthz without auth
        health_resp = client.get("/healthz")
        assert health_resp.status_code == 200, f"/healthz failed: {health_resp.text}"
        health = health_resp.json()
        assert health.get("status") == "ok", f"Unexpected health status: {health}"
        assert health.get("persistence") == "sql", f"Expected persistence='sql', got {health}"
        assert health.get("model_version"), f"Missing model_version in {health}"
        print(f"[OK] GET /healthz -> {health}")

        # 2. POST /predict without API_KEY -> 401
        unauth_resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert unauth_resp.status_code == 401, f"Expected 401, got {unauth_resp.status_code}"
        print("[OK] POST /predict without token -> 401")

        # 3. POST /predict with wrong API_KEY -> 401
        bad_auth_resp = client.post(
            "/predict",
            json=SAMPLE_PAYLOAD,
            headers={"API_KEY": "wrong-token"},
        )
        assert bad_auth_resp.status_code == 401, f"Expected 401, got {bad_auth_resp.status_code}"
        print("[OK] POST /predict with wrong token -> 401")

        # 4. POST /predict with invalid payload -> 422
        invalid_resp = client.post(
            "/predict",
            json={"Administrative": "not-an-int"},
            headers={"API_KEY": api_key},
        )
        assert invalid_resp.status_code == 422, f"Expected 422, got {invalid_resp.status_code}"
        print("[OK] POST /predict with invalid payload -> 422")

        # 5. Valid POST /predict -> 200
        pred_resp = client.post(
            "/predict",
            json=SAMPLE_PAYLOAD,
            headers={"API_KEY": api_key},
        )
        assert pred_resp.status_code == 200, f"Prediction failed: {pred_resp.text}"
        body = pred_resp.json()
        assert body["prediction"] in (0, 1), f"Unexpected prediction: {body}"
        assert 0.0 <= body["probability"] <= 1.0, f"Invalid probability: {body}"
        assert body["model_version"] == health["model_version"]
        print(f"[OK] POST /predict -> {body}")

    # 6. Verify SQLite persistence if path provided
    if sqlite_path:
        db_file = Path(sqlite_path)
        assert db_file.is_file(), f"SQLite database not found at {db_file}"
        with sqlite3.connect(db_file) as conn:
            count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        assert count >= 1, "Expected at least one prediction row in SQLite"
        print(f"[OK] SQLite persistence verified (rows in predictions: {count})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test for ASI Prediction API.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"),
        help="Running API base URL (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("API_KEY", ""),
        help="Valid API_KEY header value",
    )
    parser.add_argument(
        "--sqlite-path",
        default=os.getenv("SQLITE_PATH"),
        help="Optional path to SQLite DB file to verify inserted row",
    )
    args = parser.parse_args()
    if not args.api_key:
        print("Error: --api-key or API_KEY env var is required.", file=sys.stderr)
        sys.exit(1)

    run_smoke_test(args.base_url, args.api_key, args.sqlite_path)


if __name__ == "__main__":
    main()
