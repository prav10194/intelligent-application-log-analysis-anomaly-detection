"""Exercise the full sample pipeline with a freshly persisted model."""

import json
from dataclasses import replace
from pathlib import Path

from src.anomaly_detection.model_trainer import ModelTrainer
from src.services.application_settings import ApplicationSettings
from src.services.pipeline_service import run_pipeline
from src.storage.model_storage import ModelStorage


def test_sample_pipeline_persists_outputs(tmp_path: Path) -> None:
    defaults = ApplicationSettings.load()
    config = tmp_path / "config"
    config.mkdir()
    for name in ("app_config.yaml", "model_config.yaml", "alert_config.yaml"):
        source = defaults.config_directory / name
        (config / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    settings = replace(ApplicationSettings.load(config), root=tmp_path)
    sample = defaults.path("sample_data", "data/sample")
    model_config = config / "model_config.yaml"
    trained = ModelTrainer(
        config_path=model_config,
        storage=ModelStorage(
            settings.path("trained_models", "models/trained"),
            settings.path("model_metadata", "models/model_metadata.json"),
        ),
    )
    trained.train(settings.log_service().analyze(sample).records)

    output = run_pipeline(settings, input_directory=sample)

    def load(stage: str) -> list[dict]:
        return json.loads((output / f"logs_{stage}_result.json").read_text(encoding="utf-8"))

    assert len(load("processed")) == len(load("features")) == len(load("predictions")) == 60
    summary, = load("summary")
    assert summary["detected_anomalies"] == sum(row["is_anomaly"] for row in load("predictions"))
    saved_alerts = (tmp_path / "logs/alerts/alerts.log").read_text(encoding="utf-8").splitlines()
    assert len(saved_alerts) == len(summary["alerts"]) > 0
    assert {json.loads(line)["event_id"] for line in saved_alerts} == {
        alert["event_id"] for alert in summary["alerts"]
    }
