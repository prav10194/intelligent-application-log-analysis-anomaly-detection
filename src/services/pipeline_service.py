"""Run and persist one complete analysis."""

from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from src.alerting.alert_manager import AlertManager
from src.services.application_settings import ApplicationSettings
from src.services.reporting_service import ReportingService
from src.storage.file_storage import FileStorage


def run_pipeline(
    settings: ApplicationSettings,
    *,
    input_directory: Path | None = None,
    output_directory: Path | None = None,
    notify_email: bool = False,
) -> Path:
    logs = settings.log_service().analyze(
        input_directory or settings.path("sample_data", "data/sample")
    )
    detection = settings.anomaly_service().analyze(logs)
    if detection.error is not None:
        raise ValueError(detection.error.message)

    manager = AlertManager.from_yaml(settings.config_directory / "alert_config.yaml")
    if manager.log_path is not None:
        manager.log_path = settings.root / manager.log_path
    if not notify_email:
        manager.notifier.email = None

    run_directory = (
        output_directory or settings.path("processed_data", "data/processed")
    ) / f"pipeline-{uuid4().hex}"
    storage = FileStorage(run_directory)
    options = {"dataset_name": "logs", "output_format": "json", "run_id": "result"}
    storage.save(logs.records, stage="processed", **options)
    storage.save((asdict(row) for row in logs.features), stage="features", **options)
    storage.save((asdict(row) for row in detection.results), stage="predictions", **options)

    alerts = []
    for anomaly in detection.anomalies:
        outcome = manager.process(anomaly)
        if outcome.alert is not None:
            alerts.append({
                **outcome.alert.to_dict(),
                "status": outcome.status,
                "notifications": outcome.notifications,
                "storage_error": outcome.storage_error,
            })
    summary = ReportingService(manager.formatter.classifier).summarize(logs, detection)
    storage.save(
        [{**asdict(summary), "alerts": alerts}], stage="summary", **options
    )
    if any(alert["storage_error"] for alert in alerts):
        raise ValueError(f"Alert log storage failed. Run results are available in {run_directory}.")
    return run_directory
