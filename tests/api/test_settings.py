import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from asi_project.api.settings import Settings

ENV_NAMES = ("API_KEY", "PERSISTENCE_MODE", "DATABASE_URL", "MODEL_PACKAGE_DIR")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def test_settings_are_read_from_environment(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-token")
    monkeypatch.setenv("PERSISTENCE_MODE", "sql")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///x.db")
    settings = Settings(_env_file=None)
    assert settings.api_key.get_secret_value() == "test-token"
    assert settings.persistence_mode == "sql"
    assert settings.database_url == "sqlite:///x.db"


def test_empty_api_key_stops_startup(monkeypatch):
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("PERSISTENCE_MODE", "disabled")
    with pytest.raises(ValidationError, match="api_key"):
        Settings(_env_file=None)


def test_unknown_persistence_mode_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-token")
    monkeypatch.setenv("PERSISTENCE_MODE", "postgres")
    with pytest.raises(ValidationError, match="persistence_mode"):
        Settings(_env_file=None)


def test_sql_without_database_url_fails_without_leaking_secret(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-token")
    monkeypatch.setenv("PERSISTENCE_MODE", "sql")
    with pytest.raises(ValidationError, match="DATABASE_URL") as error:
        Settings(_env_file=None)
    assert "test-token" not in str(error.value)


def test_repr_hides_secrets(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-token")
    monkeypatch.setenv("PERSISTENCE_MODE", "sql")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:db-password@db/asi")
    text = repr(Settings(_env_file=None))
    assert "test-token" not in text
    assert "db-password" not in text


def test_env_example_lists_settings_without_secret(repo_root, monkeypatch):
    path = repo_root / ".env.example"
    assert set(ENV_NAMES) <= set(dotenv_values(path))
    assert dotenv_values(path)["API_KEY"] == ""
    monkeypatch.setenv("API_KEY", "test-token")
    assert Settings(_env_file=path).persistence_mode == "sql"
