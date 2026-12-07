from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    """One row per successful prediction."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    payload: Mapped[dict] = mapped_column(JSON)
    label: Mapped[int]
    probability: Mapped[float]
    model_version: Mapped[str] = mapped_column(String(128))


def get_engine(database_url: str):
    """Create the engine and the tables."""
    engine = create_engine(database_url)
    Base.metadata.create_all(engine)
    return engine
