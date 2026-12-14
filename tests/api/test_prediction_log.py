import json

from asi_project.api.prediction_log import configure_logging, log_prediction


def test_prediction_is_one_json_line(capsys):
    configure_logging()
    configure_logging()
    log_prediction(
        label=1,
        probability=0.75,
        model_version="model-abc1234",
        persistence="sql",
        duration_ms=12.5,
    )
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry.pop("time")
    assert entry == {
        "severity": "INFO",
        "message": "prediction",
        "label": 1,
        "probability": 0.75,
        "model_version": "model-abc1234",
        "persistence": "sql",
        "duration_ms": 12.5,
    }
