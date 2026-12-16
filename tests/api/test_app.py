from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from asi_project.api.app import create_app
from asi_project.api.settings import get_settings
from asi_project.model_package import save_model_package

VALID_PAYLOAD = {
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


@pytest.fixture
def dummy_package(tmp_path: Path) -> Path:
    features = [
        "Administrative",
        "Administrative_Duration",
        "Informational",
        "Informational_Duration",
        "ProductRelated",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "SpecialDay",
        "OperatingSystems",
        "Browser",
        "Region",
        "TrafficType",
    ]
    X = pd.DataFrame(
        [
            [2, 45.5, 0, 0.0, 15, 420.0, 0.01, 0.03, 0.0, 2, 2, 1, 2],
            [0, 0.0, 0, 0.0, 1, 0.0, 0.2, 0.2, 0.0, 1, 1, 1, 1],
        ],
        columns=features,
    )
    y = pd.Series([1, 0])
    model = LogisticRegression().fit(X, y)
    return save_model_package(
        model=model,
        package_dir=tmp_path / "package",
        feature_names=features,
        target_name="Revenue",
        extra_metadata={"model_version": "test-v1"},
    )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, dummy_package: Path, tmp_path: Path):
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("PERSISTENCE_MODE", "sql")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("MODEL_PACKAGE_DIR", str(dummy_package))
    get_settings.cache_clear()

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client

    get_settings.cache_clear()


def test_healthz_without_token(client: TestClient):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "model_version": "test-v1",
        "persistence": "sql",
    }


def test_predict_auth_and_validation(client: TestClient):
    assert client.post("/predict", json=VALID_PAYLOAD).status_code == 401
    assert (
        client.post("/predict", json=VALID_PAYLOAD, headers={"API_KEY": "wrong"}).status_code == 401
    )
    assert (
        client.post("/predict", json={"bad": 1}, headers={"API_KEY": "test-secret"}).status_code
        == 422
    )


def test_predict_success(client: TestClient):
    resp = client.post("/predict", json=VALID_PAYLOAD, headers={"API_KEY": "test-secret"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] in (0, 1)
    assert 0.0 <= data["probability"] <= 1.0
    assert data["model_version"] == "test-v1"
