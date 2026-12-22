"""Tests for coordinated anomaly detection and resilient predictions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.anomaly_detection.anomaly_detector import (
    AnomalyDetectionError,
    AnomalyDetector,
    DetectionStatus,
)
from src.anomaly_detection.isolation_forest import (
    IsolationForestDetector,
    IsolationForestParameters,
    IsolationForestPrediction,
)
from src.anomaly_detection.prediction_service import PredictionService
from src.anomaly_detection.statistical_detector import (
    StatisticalAnomalyResult,
)
from src.storage.model_storage import ModelStorage
from tests.unit.test_isolation_forest import feature, training_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class StubIsolationForest:
    def __init__(self, anomalous_ids: set[str], *, fail: bool = False) -> None:
        self.anomalous_ids = anomalous_ids
        self.fail = fail

    def predict(self, records: object) -> tuple[IsolationForestPrediction, ...]:
        if self.fail:
            raise RuntimeError("model unavailable")
        return tuple(
            IsolationForestPrediction(
                record,
                record.event_id in self.anomalous_ids,
                -1 if record.event_id in self.anomalous_ids else 1,
                0.8 if record.event_id in self.anomalous_ids else -0.1,
                -0.8 if record.event_id in self.anomalous_ids else 0.1,
            )
            for record in records  # type: ignore[union-attr]
        )


class StubStatisticalDetector:
    def __init__(self, anomalous_ids: set[str]) -> None:
        self.anomalous_ids = anomalous_ids

    def detect(self, records: object) -> tuple[StatisticalAnomalyResult, ...]:
        return tuple(
            StatisticalAnomalyResult(
                record,
                "unusual event volume",
                ("event_volume",),
                0.9,
                record.timestamp,
            )
            for record in records  # type: ignore[union-attr]
            if record.event_id in self.anomalous_ids
        )


def coordinator(
    isolation_ids: set[str], statistical_ids: set[str]
) -> AnomalyDetector:
    return AnomalyDetector(  # type: ignore[arg-type]
        StubIsolationForest(isolation_ids),
        StubStatisticalDetector(statistical_ids),
    )


def test_combines_detector_results_without_duplicate_events() -> None:
    records = (feature(1), feature(2), feature(3))

    results = coordinator({"event-1", "event-2"}, {"event-2", "event-3"}).detect(records)

    assert len(results) == 3
    assert [result.event_id for result in results] == ["event-1", "event-2", "event-3"]
    shared = results[1]
    assert shared.is_anomaly is True
    assert shared.status is DetectionStatus.ANOMALOUS
    assert shared.detectors == ("isolation_forest", "statistical")
    assert len(shared.reasons) == 2
    assert shared.score == 0.9


def test_returns_consistent_normal_result() -> None:
    result = coordinator(set(), set()).detect((feature(1),))[0]

    assert result.status is DetectionStatus.NORMAL
    assert result.is_anomaly is False
    assert result.score == 0.0
    assert result.detectors == ()
    assert result.reasons == ()


def test_wraps_detector_prediction_errors() -> None:
    detector = AnomalyDetector(  # type: ignore[arg-type]
        StubIsolationForest(set(), fail=True), StubStatisticalDetector(set())
    )

    with pytest.raises(AnomalyDetectionError, match="model unavailable"):
        detector.detect((feature(1),))


@pytest.mark.parametrize("records", [[], [object()]])
def test_rejects_invalid_feature_inputs(records: list[object]) -> None:
    with pytest.raises(AnomalyDetectionError):
        coordinator(set(), set()).detect(records)  # type: ignore[arg-type]


def build_service(tmp_path: Path) -> PredictionService:
    trained = IsolationForestDetector(
        IsolationForestParameters(n_estimators=10, contamination=0.1, random_state=42)
    ).fit(training_features())
    storage = ModelStorage(tmp_path / "trained", tmp_path / "model_metadata.json")
    storage.save(
        trained,
        model_name="isolation-forest",
        version="test-version",
        metadata={"artifact": "isolation-forest_test-version.joblib"},
    )
    return PredictionService(
        models_directory=tmp_path / "trained",
        metadata_path=tmp_path / "model_metadata.json",
        config_path=PROJECT_ROOT / "config" / "model_config.yaml",
    )


def test_prediction_service_loads_model_and_returns_all_records(tmp_path: Path) -> None:
    service = build_service(tmp_path)

    batch = service.predict(training_features()[:4])

    assert batch.success is True
    assert batch.error is None
    assert len(batch.results) == 4
    assert service.model_loaded is True
    assert all(result.status in DetectionStatus for result in batch.results)
    assert batch.anomalies == tuple(result for result in batch.results if result.is_anomaly)


def test_prediction_service_reports_missing_metadata(tmp_path: Path) -> None:
    service = PredictionService(
        models_directory=tmp_path / "trained",
        metadata_path=tmp_path / "missing.json",
        config_path=PROJECT_ROOT / "config" / "model_config.yaml",
    )

    batch = service.predict((feature(1),))

    assert batch.success is False
    assert "not found" in (batch.error or "")
    assert batch.results == ()


def test_prediction_service_reports_missing_artifact(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"artifact": "missing.joblib"}), encoding="utf-8")
    service = PredictionService(
        models_directory=tmp_path / "trained",
        metadata_path=metadata,
        config_path=PROJECT_ROOT / "config" / "model_config.yaml",
    )

    batch = service.predict((feature(1),))

    assert batch.success is False
    assert "must exist" in (batch.error or "")


def test_prediction_service_reports_invalid_features(tmp_path: Path) -> None:
    service = build_service(tmp_path)

    batch = service.predict([object()])  # type: ignore[list-item]

    assert batch.success is False
    assert "FeatureRecord" in (batch.error or "")
