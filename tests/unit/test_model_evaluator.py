"""Tests for labeled anomaly evaluation and detector comparison."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.anomaly_detection.isolation_forest import IsolationForestPrediction
from src.anomaly_detection.model_evaluator import ModelEvaluator
from src.anomaly_detection.statistical_detector import StatisticalAnomalyResult
from tests.unit.test_isolation_forest import feature


def prediction(record_id: int, is_anomaly: bool) -> IsolationForestPrediction:
    record = feature(record_id)
    score = 0.8 if is_anomaly else -0.2
    return IsolationForestPrediction(record, is_anomaly, -1 if is_anomaly else 1, score, -score)


def statistical(record_id: int) -> StatisticalAnomalyResult:
    record = feature(record_id)
    return StatisticalAnomalyResult(record, "spike", ("event_volume",), 2.0, record.timestamp)


def test_calculates_metrics_confusion_matrix_and_comparison() -> None:
    features = tuple(feature(index) for index in range(4))
    isolation = tuple(prediction(index, index in {1, 2}) for index in range(4))
    report = ModelEvaluator().evaluate(
        features,
        isolation,
        (statistical(2), statistical(3)),
        {"event-1", "event-2"},
        generated_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    isolation_metrics = report.isolation_forest.metrics
    assert isolation_metrics.precision == 1.0
    assert isolation_metrics.recall == 1.0
    assert isolation_metrics.f1_score == 1.0
    assert isolation_metrics.confusion_matrix.true_positive == 2
    assert isolation_metrics.confusion_matrix.true_negative == 2
    statistical_metrics = report.statistical_detector.metrics
    assert statistical_metrics.precision == 0.5
    assert statistical_metrics.recall == 0.5
    assert statistical_metrics.f1_score == 0.5
    assert report.comparison.both_detected == ("event-2",)
    assert report.comparison.isolation_forest_only == ("event-1",)
    assert report.comparison.statistical_only == ("event-3",)
    assert report.comparison.agreement_rate == 0.5


def test_loads_only_expected_anomaly_labels(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    path.write_text(
        json.dumps(
            {
                "anomalies": [
                    {"expected": True, "event_ids": ["event-1", "event-2"]},
                    {"expected": False, "event_ids": ["event-3"]},
                ]
            }
        ),
        encoding="utf-8",
    )

    assert ModelEvaluator.load_labeled_anomalies(path) == {"event-1", "event-2"}


def test_saves_report_without_overwriting(tmp_path: Path) -> None:
    features = tuple(feature(index) for index in range(2))
    predictions = tuple(prediction(index, index == 1) for index in range(2))
    evaluator = ModelEvaluator()
    report = evaluator.evaluate(features, predictions, (), {"event-1"})

    output = evaluator.save(report, tmp_path, run_id="unit-test")

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["evaluated_events"] == 2
    assert payload["isolation_forest"]["metrics"]["precision"] == 1.0
    with pytest.raises(FileExistsError, match="already exists"):
        evaluator.save(report, tmp_path, run_id="unit-test")


def test_rejects_missing_isolation_predictions() -> None:
    with pytest.raises(ValueError, match="every event"):
        ModelEvaluator().evaluate(
            (feature(1), feature(2)), (prediction(1, False),), (), {"event-2"}
        )


def test_zero_division_metrics_are_zero() -> None:
    features = (feature(1), feature(2))
    predictions = (prediction(1, False), prediction(2, False))

    report = ModelEvaluator().evaluate(features, predictions, (), {"event-2"})
    metrics = report.isolation_forest.metrics

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1_score == 0.0
