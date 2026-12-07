"""Persistence layer for predictions, modes: "sql" and "disabled"."""

from sqlalchemy.orm import Session

from asi_project.api.db import Prediction, get_engine


class SqlRepository:
    """Saves predictions to the database."""

    def __init__(self, database_url: str):
        self.engine = get_engine(database_url)

    def save(self, payload: dict, label: int, probability: float, model_version: str) -> None:
        """Save one prediction."""
        row = Prediction(
            payload=payload, label=label, probability=probability, model_version=model_version
        )
        with Session(self.engine) as session:
            session.add(row)
            session.commit()


class DisabledRepository:
    """Used when persistence is turned off, saves nothing."""

    def save(self, payload: dict, label: int, probability: float, model_version: str) -> None:
        pass


def get_repository(mode: str, database_url: str | None = None):
    """Return the repository for the given PERSISTENCE_MODE."""
    if mode == "sql":
        return SqlRepository(database_url)
    if mode == "disabled":
        return DisabledRepository()
    raise ValueError(f"Unknown persistence mode: {mode}")
