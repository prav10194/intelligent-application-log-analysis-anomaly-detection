"""Tests for alert severity boundaries and structured formatting."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.alerting import (
    AlertConfigurationError,
    AlertFormatter,
    AlertSeverity,
    SeverityClassifier,
)
from src.anomaly_detection.anomaly_detector import (
    AnomalyDetectionResult,
    DetectionStatus,
)
from tests.unit.test_isolation_forest import feature

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def detection_result(
    *, score: float, reason: str = "unexpected pattern", event_severity: str = "INFO"
) -> AnomalyDetectionResult:
    source = feature(1)
    source = replace(
        source,
        component="payment-service",
        severity_info=int(event_severity == "INFO"),
        severity_warning=int(event_severity == "WARNING"),
        severity_error=int(event_severity == "ERROR"),
        severity_critical=int(event_severity == "CRITICAL"),
        severity_score={"INFO": 1, "WARNING": 2, "ERROR": 3, "CRITICAL": 4}[
            event_severity
        ],
    )
    return AnomalyDetectionResult(
        event_id=source.event_id,
        timestamp=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        status=DetectionStatus.ANOMALOUS,
        is_anomaly=True,
        score=score,
        detectors=("statistical",),
        reasons=(reason,),
        source_event=source,
    )


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, AlertSeverity.LOW),
        (0.4999, AlertSeverity.LOW),
        (0.5, AlertSeverity.MEDIUM),
        (0.6999, AlertSeverity.MEDIUM),
        (0.7, AlertSeverity.HIGH),
        (0.8999, AlertSeverity.HIGH),
        (0.9, AlertSeverity.CRITICAL),
        (1.0, AlertSeverity.CRITICAL),
    ],
)
def test_classifies_configured_score_boundaries(score: float, expected: AlertSeverity) -> None:
    classifier = SeverityClassifier.from_yaml(PROJECT_ROOT / "config" / "alert_config.yaml")

    assert classifier.classify(detection_result(score=score)) is expected


def test_event_severity_sets_minimum_alert_severity() -> None:
    classifier = SeverityClassifier.from_yaml(PROJECT_ROOT / "config" / "alert_config.yaml")

    assert classifier.classify(
        detection_result(score=0.1, event_severity="ERROR")
    ) is AlertSeverity.HIGH
    assert classifier.classify(
        detection_result(score=0.1, event_severity="CRITICAL")
    ) is AlertSeverity.CRITICAL


def test_reason_keyword_escalates_severity_case_insensitively() -> None:
    classifier = SeverityClassifier.from_yaml(PROJECT_ROOT / "config" / "alert_config.yaml")

    result = detection_result(score=0.2, reason="Payment CIRCUIT BREAKER opened")

    assert classifier.classify(result) is AlertSeverity.CRITICAL


def test_formats_readable_and_structured_alert() -> None:
    formatter = AlertFormatter.from_yaml(PROJECT_ROOT / "config" / "alert_config.yaml")

    alert = formatter.format(
        detection_result(score=0.7564, reason="Provider timeout", event_severity="WARNING")
    )

    assert alert.timestamp == "2026-01-02T03:04:05Z"
    assert alert.component == "payment-service"
    assert alert.reason == "Provider timeout"
    assert alert.severity is AlertSeverity.HIGH
    assert alert.detection_score == 0.756
    assert "[HIGH]" in alert.message
    assert "component=payment-service" in alert.message
    assert "score=0.756" in alert.message
    assert "reason=Provider timeout" in alert.message
    assert "event_id=event-1" in alert.message
    assert "detectors=statistical" in alert.message
    assert alert.to_dict()["severity"] == "high"


def test_loads_formatting_options_from_yaml(tmp_path: Path) -> None:
    config = tmp_path / "alerts.yaml"
    config.write_text(
        """severity:
  low_threshold: 0.0
  medium_threshold: 0.4
  high_threshold: 0.6
  critical_threshold: 0.8
formatting:
  timestamp_format: "%Y/%m/%d %H:%M"
  score_precision: 2
  include_event_id: false
  include_detectors: false
  template: "{severity} {timestamp} {component} {score} {reason}{details}"
""",
        encoding="utf-8",
    )

    alert = AlertFormatter.from_yaml(config).format(detection_result(score=0.65))

    assert alert.timestamp == "2026/01/02 03:04"
    assert alert.detection_score == 0.65
    assert "event_id=" not in alert.message
    assert "detectors=" not in alert.message


def test_rejects_non_increasing_thresholds(tmp_path: Path) -> None:
    config = tmp_path / "alerts.yaml"
    config.write_text(
        """severity:
  low_threshold: 0.0
  medium_threshold: 0.7
  high_threshold: 0.6
  critical_threshold: 0.9
""",
        encoding="utf-8",
    )

    with pytest.raises(AlertConfigurationError, match="increase"):
        SeverityClassifier.from_yaml(config)
