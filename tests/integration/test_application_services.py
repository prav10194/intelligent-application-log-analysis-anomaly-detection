"""Application service workflow coverage."""

from pathlib import Path
from unittest.mock import Mock

from src.anomaly_detection import (
    AnomalyDetectionResult,
    DetectionStatus,
    PredictionBatch,
    PredictionService,
)
from src.services.anomaly_analysis_service import AnomalyAnalysisService
from src.services.log_analysis_service import LogAnalysisService
from src.services.reporting_service import ReportingService

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"


def test_sample_workflow() -> None:
    logs = LogAnalysisService().analyze(SAMPLE_DIR)
    assert logs.error is None
    assert len(logs.records) == len(logs.features) == 60
    predictor = Mock(spec=PredictionService)
    predictor.predict.return_value = PredictionBatch(results=tuple(
        AnomalyDetectionResult(
            row.event_id,
            row.timestamp,
            DetectionStatus.ANOMALOUS if index == 0 else DetectionStatus.NORMAL,
            index == 0,
            0.8 if index == 0 else 0.0,
            ("statistical",) if index == 0 else (),
            ("volume spike",) if index == 0 else (),
            row,
        )
        for index, row in enumerate(logs.features)
    ))
    detection = AnomalyAnalysisService(predictor).analyze(logs)
    summary = ReportingService().summarize(logs, detection)
    predictor.predict.assert_called_once_with(logs.features)
    assert summary.processed_logs == summary.evaluated_logs == 60
    assert summary.detected_anomalies == 1
    assert sum(summary.log_severity_counts.values()) == 60
    assert summary.anomaly_severity_counts == {"low": 0, "medium": 0, "high": 1, "critical": 0}
    assert summary.errors == ()


def test_missing_logs_skip_prediction(tmp_path: Path) -> None:
    logs = LogAnalysisService().analyze(tmp_path / "private-directory")
    predictor = Mock(spec=PredictionService)
    detection = AnomalyAnalysisService(predictor).analyze(logs)
    summary = ReportingService().summarize(logs, detection)
    predictor.predict.assert_not_called()
    assert len(summary.errors) == 1
    assert summary.errors[0].code == "no_valid_logs"
    assert "private-directory" not in summary.errors[0].message


def test_prediction_errors_are_sanitized() -> None:
    logs = LogAnalysisService().analyze(SAMPLE_DIR)
    predictor = Mock(spec=PredictionService)
    predictor.predict.return_value = PredictionBatch(error="private model path")
    detection = AnomalyAnalysisService(predictor).analyze(logs)
    summary = ReportingService().summarize(logs, detection)
    assert summary.processed_logs == 60
    assert summary.evaluated_logs == 0
    assert summary.errors[0].code == "prediction_failed"
    assert "private" not in summary.errors[0].message
