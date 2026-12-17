"""Tests for Isolation Forest model training and prediction."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.anomaly_detection.isolation_forest import (
    IsolationForestConfigError,
    IsolationForestDetector,
    IsolationForestParameters,
)
from src.feature_extraction.feature_extractor import FeatureRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def feature(index: int, *, unusual: bool = False) -> FeatureRecord:
    timestamp = datetime(2026, 1, 1, 9, tzinfo=UTC) + timedelta(minutes=index)
    return FeatureRecord(
        event_id=f"event-{index}",
        timestamp=timestamp,
        component="api" if index % 2 else "worker",
        time_window="morning",
        severity_debug=0,
        severity_info=int(not unusual),
        severity_warning=0,
        severity_error=int(unusual),
        severity_critical=0,
        severity_score=3 if unusual else 1,
        message_length=400 if unusual else 20 + index % 3,
        message_word_count=60 if unusual else 4,
        is_error=int(unusual),
        has_error_keyword=int(unusual),
        event_count_window=80 if unusual else 4 + index % 2,
        error_count_window=70 if unusual else 0,
        error_frequency_window=0.875 if unusual else 0.0,
        component_event_count_window=60 if unusual else 3,
        hour=timestamp.hour,
        day_of_week=timestamp.weekday(),
        day_of_month=timestamp.day,
        is_weekend=0,
        minute_of_day=timestamp.hour * 60 + timestamp.minute,
        hour_sin=0.7,
        hour_cos=-0.7,
    )


def training_features() -> tuple[FeatureRecord, ...]:
    return tuple(feature(index) for index in range(30))


def test_initializes_sklearn_model_from_parameters() -> None:
    parameters = IsolationForestParameters(
        n_estimators=25,
        contamination=0.1,
        max_samples=12,
        random_state=7,
        bootstrap=True,
    )

    detector = IsolationForestDetector(parameters, standardize=False)

    assert detector.model.n_estimators == 25
    assert detector.model.contamination == 0.1
    assert detector.model.max_samples == 12
    assert detector.model.random_state == 7
    assert detector.model.bootstrap is True
    assert detector.is_fitted is False


def test_loads_model_parameters_from_yaml() -> None:
    detector = IsolationForestDetector.from_yaml(PROJECT_ROOT / "config" / "model_config.yaml")

    assert detector.parameters.n_estimators == 200
    assert detector.parameters.contamination == 0.05
    assert detector.parameters.max_samples == "auto"
    assert detector.parameters.random_state == 42
    assert detector.transformer.standardize is True


def test_training_fits_model_and_feature_transformer() -> None:
    detector = IsolationForestDetector(
        IsolationForestParameters(n_estimators=20, random_state=42)
    ).fit(training_features())

    assert detector.is_fitted is True
    assert detector.model.n_features_in_ == len(detector.feature_names)
    assert "component=api" in detector.feature_names


def test_prediction_returns_labels_and_finite_scores() -> None:
    detector = IsolationForestDetector(
        IsolationForestParameters(n_estimators=40, contamination=0.1, random_state=42)
    ).fit(training_features())
    records = (feature(100), feature(101, unusual=True))

    results = detector.predict(records)

    assert [result.source_event.event_id for result in results] == ["event-100", "event-101"]
    assert all(result.prediction in {-1, 1} for result in results)
    assert all(result.is_anomaly == (result.prediction == -1) for result in results)
    assert all(result.anomaly_score == -result.decision_score for result in results)
    assert all(isinstance(result.anomaly_score, float) for result in results)


def test_reproducible_random_state_produces_same_predictions() -> None:
    parameters = IsolationForestParameters(n_estimators=30, contamination=0.1, random_state=17)
    first = IsolationForestDetector(parameters).fit_predict(training_features())
    second = IsolationForestDetector(parameters).fit_predict(training_features())

    assert [(item.prediction, item.anomaly_score) for item in first] == [
        (item.prediction, item.anomaly_score) for item in second
    ]


def test_rejects_prediction_before_training() -> None:
    with pytest.raises(RuntimeError, match="trained"):
        IsolationForestDetector().predict(training_features())


@pytest.mark.parametrize("operation", ["fit", "predict"])
def test_rejects_empty_input(operation: str) -> None:
    detector = IsolationForestDetector()
    if operation == "predict":
        detector.fit(training_features())

    with pytest.raises(ValueError, match="empty"):
        getattr(detector, operation)([])


def test_rejects_invalid_record_type() -> None:
    with pytest.raises(TypeError, match="FeatureRecord"):
        IsolationForestDetector().fit([object()])  # type: ignore[list-item]


def test_rejects_non_finite_feature_value() -> None:
    invalid = replace(feature(1), error_frequency_window=float("nan"))

    with pytest.raises(ValueError, match="finite"):
        IsolationForestDetector().fit([invalid])


def test_rejects_invalid_configuration() -> None:
    with pytest.raises(IsolationForestConfigError, match="contamination"):
        IsolationForestParameters(contamination=0.8)
