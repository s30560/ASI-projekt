from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, FastAPI, Request

from asi_project.api.prediction_log import configure_logging, log_prediction
from asi_project.api.repository import get_repository
from asi_project.api.schemas import HealthResponse, PredictRequest, PredictResponse
from asi_project.api.security import require_api_key
from asi_project.api.settings import Settings, get_settings
from asi_project.data import normalize_input
from asi_project.model_package import load_model_package


def _extract_model_version(metadata: dict[str, Any]) -> str:
    """Build a readable model version string from package metadata."""
    if metadata.get("model_version"):
        return str(metadata["model_version"])
    model_class = metadata.get("model_class", "unknown")
    git_sha = str(metadata.get("git_sha", "unknown"))[:7]
    return f"{model_class}-{git_sha}"


def _positive_probability(model: Any, features_df: pd.DataFrame, prediction: int) -> float:
    """Extract probability of the positive class (label 1)."""
    if not hasattr(model, "predict_proba"):
        return float(prediction)

    proba = model.predict_proba(features_df)
    if hasattr(proba, "iloc"):
        if 1 in proba.columns:
            return float(proba[1].iloc[0])
        return float(proba.iloc[0, -1])

    row = proba[0]
    if hasattr(model, "classes_"):
        classes = list(model.classes_)
        if 1 in classes:
            return float(row[classes.index(1)])
    return float(row[-1])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model package once at startup and initialize repository."""
    configure_logging()
    settings = get_settings()

    if not getattr(app.state, "model", None):
        package_dir = Path(settings.model_package_dir)
        model, metadata = load_model_package(package_dir)
        app.state.model = model
        app.state.metadata = metadata
        app.state.model_version = _extract_model_version(metadata)

    if not getattr(app.state, "repository", None):
        app.state.repository = get_repository(
            mode=settings.persistence_mode,
            database_url=settings.database_url,
        )

    yield


def create_app() -> FastAPI:
    app = FastAPI(title="ASI Prediction API", lifespan=lifespan)

    @app.get("/healthz", response_model=HealthResponse)
    def healthz(
        request: Request,
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> HealthResponse:
        model_version = getattr(request.app.state, "model_version", "unloaded")
        return HealthResponse(
            status="ok",
            model_version=model_version,
            persistence=settings.persistence_mode,
        )

    @app.post(
        "/predict",
        response_model=PredictResponse,
        dependencies=[Depends(require_api_key)],
    )
    def predict(
        payload: PredictRequest,
        request: Request,
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> PredictResponse:
        start = perf_counter()
        raw_dict = payload.model_dump()
        df = pd.DataFrame([raw_dict])
        normalized_df = normalize_input(df)

        metadata: dict[str, Any] = getattr(request.app.state, "metadata", {})
        expected_features = metadata.get("features")
        if expected_features:
            normalized_df = normalized_df[expected_features]

        model = request.app.state.model
        raw_pred = model.predict(normalized_df)
        pred_value = raw_pred.iloc[0] if hasattr(raw_pred, "iloc") else raw_pred[0]
        label = int(pred_value)
        probability = _positive_probability(model, normalized_df, label)
        model_version: str = request.app.state.model_version

        request.app.state.repository.save(
            payload=raw_dict,
            label=label,
            probability=probability,
            model_version=model_version,
        )

        duration_ms = (perf_counter() - start) * 1000.0
        log_prediction(
            label=label,
            probability=probability,
            model_version=model_version,
            persistence=settings.persistence_mode,
            duration_ms=duration_ms,
        )

        return PredictResponse(
            prediction=label,
            probability=probability,
            model_version=model_version,
        )

    return app


app = create_app()
