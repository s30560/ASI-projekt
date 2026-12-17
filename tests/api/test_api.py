import json
import sqlite3

import joblib
import pytest
from fastapi.testclient import TestClient

from asi_project.api.app import create_app
from asi_project.api.security import API_KEY_HEADER
from asi_project.api.settings import get_settings
from asi_project.data import make_xy
from asi_project.model import build_baseline_pipeline
from asi_project.model_package import save_model_package

TOKEN = "test-token"
AUTH = {API_KEY_HEADER: TOKEN}


@pytest.fixture
def package_dir(project, tmp_path):
    config, contract = project.config, project.contract
    X, y = make_xy(project.sample, contract, config.model_features)
    model = build_baseline_pipeline(config.numeric_features, config.categorical_features)
    return save_model_package(
        model.fit(X, y),
        tmp_path / "package",
        feature_names=list(config.model_features),
        target_name=contract.target,
        positive_class=contract.positive_class,
        git_sha="abc1234",
    )


@pytest.fixture
def payload(project):
    features = list(project.config.model_features)
    return json.loads(project.sample[features].iloc[[0]].to_json(orient="records"))[0]


@pytest.fixture
def database(tmp_path):
    return tmp_path / "predictions.db"


@pytest.fixture
def start_api(package_dir, database, monkeypatch):
    clients = []

    def _start(mode: str) -> TestClient:
        monkeypatch.setenv("API_KEY", TOKEN)
        monkeypatch.setenv("PERSISTENCE_MODE", mode)
        monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database.as_posix()}")
        monkeypatch.setenv("MODEL_PACKAGE_DIR", str(package_dir))
        get_settings.cache_clear()
        client = TestClient(create_app())
        client.__enter__()
        clients.append(client)
        return client

    yield _start
    for client in clients:
        client.__exit__(None, None, None)
    get_settings.cache_clear()


def saved_rows(database) -> list[tuple]:
    connection = sqlite3.connect(database)
    try:
        return connection.execute(
            "SELECT payload, label, probability, model_version FROM predictions"
        ).fetchall()
    finally:
        connection.close()


@pytest.mark.parametrize("mode", ["sql", "disabled"])
def test_healthz_is_open_and_reports_mode(start_api, mode):
    response = start_api(mode).get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"]
    assert body["persistence"] == mode


def test_predict_returns_prediction_and_saves_it(start_api, payload, database):
    client = start_api("sql")
    response = client.post("/predict", json=payload, headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"] == client.get("/healthz").json()["model_version"]

    [(saved_payload, label, probability, model_version)] = saved_rows(database)
    assert json.loads(saved_payload) == payload
    assert (label, model_version) == (body["prediction"], body["model_version"])
    assert probability == pytest.approx(body["probability"])


def test_disabled_mode_predicts_without_saving(start_api, payload, database):
    response = start_api("disabled").post("/predict", json=payload, headers=AUTH)
    assert response.status_code == 200
    assert not database.exists()


@pytest.mark.parametrize("headers", [{}, {API_KEY_HEADER: "wrong"}])
def test_missing_or_wrong_token_returns_401(start_api, payload, database, headers):
    response = start_api("sql").post("/predict", json=payload, headers=headers)
    assert response.status_code == 401
    assert saved_rows(database) == []


@pytest.mark.parametrize("problem", ["missing", "wrong_type", "excluded_feature"])
def test_invalid_input_returns_422(start_api, payload, database, problem):
    if problem == "missing":
        del payload["Month"]
    elif problem == "wrong_type":
        payload["BounceRates"] = "dużo"
    else:
        payload["PageValues"] = 1.0
    response = start_api("sql").post("/predict", json=payload, headers=AUTH)
    assert response.status_code == 422
    assert saved_rows(database) == []


def test_model_is_loaded_once(start_api, payload, monkeypatch):
    loads = []
    original = joblib.load
    monkeypatch.setattr(joblib, "load", lambda *a, **kw: loads.append(a) or original(*a, **kw))
    client = start_api("disabled")
    for _ in range(3):
        assert client.post("/predict", json=payload, headers=AUTH).status_code == 200
    assert len(loads) == 1


def test_each_prediction_logs_one_json_line_without_token(start_api, payload, capsys):
    client = start_api("disabled")
    capsys.readouterr()
    for _ in range(2):
        client.post("/predict", json=payload, headers=AUTH)
    output = capsys.readouterr().out
    entries = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert [entry["message"] for entry in entries] == ["prediction", "prediction"]
    assert TOKEN not in output
