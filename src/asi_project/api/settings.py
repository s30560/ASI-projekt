from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
        protected_namespaces=(),
    )

    api_key: SecretStr
    persistence_mode: Literal["sql", "disabled"]
    database_url: str | None = Field(default=None, repr=False)
    model_package_dir: Path = Path("data/06_models/package")

    @model_validator(mode="after")
    def _sql_requires_database_url(self) -> Self:
        if self.persistence_mode == "sql" and not self.database_url:
            raise ValueError("PERSISTENCE_MODE=sql wymaga ustawienia DATABASE_URL.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
