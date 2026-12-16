import json
import logging
import sys
from datetime import UTC, datetime

logger = logging.getLogger("asi_project.api.predictions")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "severity": record.levelname,
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        return json.dumps(entry, ensure_ascii=False)


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False


def log_prediction(
    *,
    label: int,
    probability: float,
    model_version: str,
    persistence: str,
    duration_ms: float,
) -> None:
    fields = {
        "label": int(label),
        "probability": round(float(probability), 6),
        "model_version": model_version,
        "persistence": persistence,
        "duration_ms": round(float(duration_ms), 2),
    }
    logger.info("prediction", extra={"fields": fields})
