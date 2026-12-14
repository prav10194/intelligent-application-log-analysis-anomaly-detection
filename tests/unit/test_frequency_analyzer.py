"""Unit tests for rolling event and error frequencies."""

from datetime import UTC, datetime, timedelta

import pytest

from src.feature_extraction.frequency_analyzer import FrequencyAnalyzer
from src.preprocessing.log_parser import ParsedLogRecord, Severity

BASE_TIME = datetime(2026, 11, 15, 9, 0, tzinfo=UTC)


def record(
    event_id: str,
    minute: int,
    severity: Severity = Severity.INFO,
    component: str = "api",
) -> ParsedLogRecord:
    return ParsedLogRecord(
        timestamp=BASE_TIME + timedelta(minutes=minute),
        severity=severity,
        component=component,
        event_id=event_id,
        message="message",
        attributes={},
        raw_record="raw",
    )


def test_calculates_counts_and_error_frequency_in_window() -> None:
    features = FrequencyAnalyzer(window_minutes=5).analyze(
        [
            record("evt-1", 0),
            record("evt-2", 2, Severity.ERROR),
            record("evt-3", 5, Severity.CRITICAL, "worker"),
        ]
    )

    assert features[0].event_count == 1
    assert features[1].event_count == 2
    assert features[1].error_count == 1
    assert features[1].error_frequency == 0.5
    assert features[2].event_count == 3
    assert features[2].error_count == 2
    assert features[2].error_frequency == pytest.approx(2 / 3)
    assert features[2].component_event_count == 1


def test_expires_records_older_than_window() -> None:
    features = FrequencyAnalyzer(window_minutes=5).analyze(
        [record("evt-1", 0, Severity.ERROR), record("evt-2", 6)]
    )

    assert features[1].event_count == 1
    assert features[1].error_count == 0
    assert features[1].error_frequency == 0.0


def test_rejects_invalid_window() -> None:
    with pytest.raises(ValueError, match="positive"):
        FrequencyAnalyzer(window_minutes=0)


def test_rejects_timezone_free_records() -> None:
    invalid = record("evt-1", 0)
    invalid = ParsedLogRecord(
        timestamp=invalid.timestamp.replace(tzinfo=None),
        severity=invalid.severity,
        component=invalid.component,
        event_id=invalid.event_id,
        message=invalid.message,
        attributes=invalid.attributes,
        raw_record=invalid.raw_record,
    )

    with pytest.raises(ValueError, match="timezone-free"):
        FrequencyAnalyzer().analyze([invalid])
