"""Unit tests for combined log feature extraction."""

from datetime import UTC, datetime

from src.feature_extraction.feature_extractor import FeatureExtractor
from src.preprocessing.log_parser import ParsedLogRecord, Severity


def make_record(
    event_id: str,
    timestamp: datetime,
    severity: Severity,
    component: str,
    message: str,
) -> ParsedLogRecord:
    return ParsedLogRecord(
        timestamp=timestamp,
        severity=severity,
        component=component,
        event_id=event_id,
        message=message,
        attributes={},
        raw_record="raw",
    )


def test_extracts_expected_severity_message_and_component_features() -> None:
    record = make_record(
        "app-001",
        datetime(2026, 11, 15, 9, 30, tzinfo=UTC),
        Severity.ERROR,
        "auth-service",
        "User login failed",
    )

    feature = FeatureExtractor().extract([record])[0]

    assert feature.component == "auth-service"
    assert feature.severity_debug == 0
    assert feature.severity_info == 0
    assert feature.severity_warning == 0
    assert feature.severity_error == 1
    assert feature.severity_critical == 0
    assert feature.severity_score == 3
    assert feature.message_length == len("User login failed")
    assert feature.message_word_count == 3
    assert feature.is_error == 1
    assert feature.has_error_keyword == 1


def test_non_error_record_has_zero_error_indicators() -> None:
    record = make_record(
        "app-002",
        datetime(2026, 11, 15, 10, 0, tzinfo=UTC),
        Severity.INFO,
        "catalog-service",
        "Product search completed",
    )

    feature = FeatureExtractor().extract([record])[0]

    assert feature.severity_info == 1
    assert feature.is_error == 0
    assert feature.has_error_keyword == 0


def test_combines_frequency_and_time_features() -> None:
    records = [
        make_record(
            "app-001",
            datetime(2026, 11, 15, 9, 0, tzinfo=UTC),
            Severity.INFO,
            "auth-service",
            "Login succeeded",
        ),
        make_record(
            "app-002",
            datetime(2026, 11, 15, 9, 2, tzinfo=UTC),
            Severity.ERROR,
            "auth-service",
            "Login failed",
        ),
    ]

    features = FeatureExtractor(frequency_window_minutes=5).extract(records)

    assert features[1].event_count_window == 2
    assert features[1].error_count_window == 1
    assert features[1].error_frequency_window == 0.5
    assert features[1].component_event_count_window == 2
    assert features[1].hour == 9
    assert features[1].day_of_week == 6
    assert features[1].is_weekend == 1
    assert features[1].time_window == "morning"


def test_returns_records_in_timestamp_order() -> None:
    later = make_record(
        "app-002",
        datetime(2026, 11, 15, 10, 0, tzinfo=UTC),
        Severity.INFO,
        "api",
        "later",
    )
    earlier = make_record(
        "app-001",
        datetime(2026, 11, 15, 9, 0, tzinfo=UTC),
        Severity.INFO,
        "api",
        "earlier",
    )

    features = FeatureExtractor().extract([later, earlier])

    assert [feature.event_id for feature in features] == ["app-001", "app-002"]
