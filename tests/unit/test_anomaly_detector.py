"""Unit and sample-data tests for statistical anomaly detection."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.anomaly_detection.statistical_detector import (
    StatisticalDetector,
    StatisticalDetectorConfigError,
    StatisticalThresholds,
)
from src.feature_extraction.feature_extractor import FeatureExtractor, FeatureRecord
from src.ingestion import FileReader
from src.preprocessing import LogCleaner, LogParser, ParsedLogRecord, Severity

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parsed_record(
    event_id: str = "evt-001",
    *,
    timestamp: datetime | None = None,
    severity: Severity = Severity.INFO,
    message: str = "Request completed",
) -> ParsedLogRecord:
    return ParsedLogRecord(
        timestamp=timestamp or datetime(2026, 11, 15, 9, tzinfo=UTC),
        severity=severity,
        component="api-service",
        event_id=event_id,
        message=message,
        attributes={},
        raw_record="raw",
    )


def base_feature(**changes: object) -> FeatureRecord:
    feature = FeatureExtractor().extract([parsed_record()])[0]
    return replace(feature, **changes)


def isolated_thresholds() -> StatisticalThresholds:
    return StatisticalThresholds(
        minimum_baseline_records=5,
        minimum_window_events=3,
        z_score_threshold=3.0,
        error_frequency_threshold=0.75,
        event_volume_threshold=20,
        severity_spike_threshold=4,
        critical_error_count_threshold=3,
    )


def test_normal_activity_is_not_flagged() -> None:
    detector = StatisticalDetector(isolated_thresholds())
    normal = base_feature(
        event_count_window=5,
        error_count_window=1,
        error_frequency_window=0.2,
    )

    assert detector.detect([normal]) == ()


def test_detects_abnormal_error_frequency() -> None:
    detector = StatisticalDetector(isolated_thresholds())
    anomalous = base_feature(
        event_count_window=5,
        error_count_window=4,
        error_frequency_window=0.8,
    )

    result = detector.detect([anomalous])[0]

    assert "abnormal error frequency" in result.reason
    assert "abnormal error frequency" in result.signals[0]
    assert result.source_event is anomalous
    assert result.timestamp == anomalous.timestamp
    assert 0 < result.score <= 1


def test_detects_unusual_event_volume() -> None:
    detector = StatisticalDetector(isolated_thresholds())
    anomalous = base_feature(event_count_window=25)

    result = detector.detect([anomalous])[0]

    assert "unusual event volume" in result.reason


def test_detects_unexpected_severity_spike() -> None:
    detector = StatisticalDetector(isolated_thresholds())
    anomalous = base_feature(
        severity_info=0,
        severity_critical=1,
        severity_score=4,
        is_error=1,
        event_count_window=5,
        error_count_window=3,
        error_frequency_window=0.6,
    )

    result = detector.detect([anomalous])[0]

    assert "unexpected severity spike" in result.reason


def test_combines_multiple_signals_into_one_result() -> None:
    detector = StatisticalDetector(isolated_thresholds())
    anomalous = base_feature(
        severity_info=0,
        severity_error=1,
        severity_score=3,
        is_error=1,
        event_count_window=25,
        error_count_window=20,
        error_frequency_window=0.8,
    )

    result = detector.detect([anomalous])[0]

    assert len(result.signals) == 3
    assert result.detector == "statistical"


def test_fitted_baseline_detects_z_score_outlier_below_absolute_thresholds() -> None:
    thresholds = StatisticalThresholds(
        minimum_baseline_records=5,
        minimum_window_events=1,
        z_score_threshold=2.0,
        error_frequency_threshold=1.0,
        event_volume_threshold=100,
        severity_spike_threshold=100,
        critical_error_count_threshold=100,
    )
    detector = StatisticalDetector(thresholds)
    baseline = [
        base_feature(
            event_id=f"normal-{index}",
            event_count_window=2,
            error_count_window=0,
            error_frequency_window=0.0,
        )
        for index in range(5)
    ]
    detector.fit(baseline)
    outlier = base_feature(event_id="outlier", event_count_window=4)

    result = detector.detect([outlier])[0]

    assert "unusual event volume" in result.reason
    assert detector.baseline is not None
    assert detector.baseline.record_count == 5


def test_fit_rejects_too_small_baseline() -> None:
    with pytest.raises(ValueError, match="at least 5"):
        StatisticalDetector(isolated_thresholds()).fit([base_feature()])


def test_loads_thresholds_from_model_yaml() -> None:
    detector = StatisticalDetector.from_yaml(PROJECT_ROOT / "config" / "model_config.yaml")

    assert detector.thresholds.error_frequency_threshold == 0.60
    assert detector.thresholds.event_volume_threshold == 20
    assert detector.thresholds.severity_spike_threshold == 5


def test_rejects_unknown_configuration_values(tmp_path: Path) -> None:
    config = tmp_path / "model_config.yaml"
    config.write_text("statistical_detection:\n  unknown_setting: 3\n", encoding="utf-8")

    with pytest.raises(StatisticalDetectorConfigError, match="Unknown"):
        StatisticalDetector.from_yaml(config)


def test_known_anomalous_sample_events_are_detected() -> None:
    reader = FileReader()
    parser = LogParser()
    cleaner = LogCleaner()
    parsed = (
        parsed_record
        for path in sorted((PROJECT_ROOT / "data" / "sample").glob("*.log"))
        for parsed_record in parser.iter_parsed(reader.iter_records(path))
    )
    cleaned = tuple(cleaner.iter_clean(parsed))
    features = FeatureExtractor(frequency_window_minutes=5).extract(cleaned)
    detector = StatisticalDetector.from_yaml(PROJECT_ROOT / "config" / "model_config.yaml")

    results = detector.detect(features)
    detected_ids = {result.source_event.event_id for result in results}
    labels = json.loads(
        (PROJECT_ROOT / "data" / "sample" / "sample_anomalies.json").read_text(encoding="utf-8")
    )
    expected_ids = {
        event_id
        for anomaly in labels["anomalies"]
        if anomaly["expected"]
        for event_id in anomaly["event_ids"]
    }

    assert detected_ids.intersection(expected_ids)
    assert {"app-011", "srv-018", "err-014"}.intersection(detected_ids)
