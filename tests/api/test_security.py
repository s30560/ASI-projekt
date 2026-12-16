import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from asi_project.api.security import API_KEY_HEADER, require_api_key
from asi_project.api.settings import Settings, get_settings


@pytest.fixture
def client():
    app = FastAPI()

    @app.get("/protected", dependencies=[Depends(require_api_key)])
    def protected() -> dict:
        return {"ok": True}

    settings = Settings(_env_file=None, api_key="test-token", persistence_mode="disabled")
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_valid_token_is_accepted(client):
    assert client.get("/protected", headers={API_KEY_HEADER: "test-token"}).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {API_KEY_HEADER: ""},
        {API_KEY_HEADER: "wrong"},
        {API_KEY_HEADER: "test-token-and-more"},
        {API_KEY_HEADER: "zły-token".encode()},
    ],
)
def test_missing_or_wrong_token_returns_401(client, headers):
    response = client.get("/protected", headers=headers)
    assert response.status_code == 401
    assert "test-token" not in response.text
