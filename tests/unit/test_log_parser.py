"""Unit tests for canonical sample log parsing."""

from datetime import UTC
from pathlib import Path

import pytest

from src.ingestion.file_reader import LogRecord
from src.preprocessing.log_parser import LogParser, Severity


@pytest.mark.parametrize(
    ("raw_record", "expected_component", "expected_severity", "expected_event_id"),
    [
        (
            "2026-11-15T09:00:00.112Z | INFO | auth-service | event_id=app-001 | "
            "User login succeeded user_id=1842 ip=203.0.113.10 latency_ms=84",
            "auth-service",
            Severity.INFO,
            "app-001",
        ),
        (
            "2026-11-15T09:14:03.103Z | ERROR | waf | event_id=srv-018 | "
            "Suspected automated scraping blocked ip=203.0.113.250 "
            "signature=high_frequency_enumeration",
            "waf",
            Severity.ERROR,
            "srv-018",
        ),
        (
            "2026-11-15T09:10:29.010Z | CRITICAL | payment-service | event_id=err-014 | "
            "Circuit breaker opened provider=stripe failures=5 window_seconds=60",
            "payment-service",
            Severity.CRITICAL,
            "err-014",
        ),
    ],
)
def test_parses_each_sample_log_format(
    raw_record: str,
    expected_component: str,
    expected_severity: Severity,
    expected_event_id: str,
) -> None:
    result = LogParser().parse(raw_record)

    assert result.is_valid
    assert result.issue is None
    assert result.record is not None
    assert result.record.component == expected_component
    assert result.record.severity is expected_severity
    assert result.record.event_id == expected_event_id
    assert result.record.timestamp.tzinfo is UTC


def test_extracts_message_attributes_and_quoted_values() -> None:
    raw_record = (
        '2026-11-15T09:00:03.481Z | INFO | catalog-service | event_id=app-002 | '
        'Product search completed query="wireless keyboard" results=24 latency_ms=132'
    )

    record = LogParser().parse(raw_record).record

    assert record is not None
    assert record.attributes == {
        "query": "wireless keyboard",
        "results": "24",
        "latency_ms": "132",
    }


@pytest.mark.parametrize(
    ("raw_record", "missing_field"),
    [
        (
            " | INFO | auth-service | event_id=app-001 | User login succeeded",
            "timestamp",
        ),
        (
            "2026-11-15T09:00:00.112Z |  | auth-service | event_id=app-001 | message",
            "severity",
        ),
        (
            "2026-11-15T09:00:00.112Z | INFO |  | event_id=app-001 | message",
            "component",
        ),
        (
            "2026-11-15T09:00:00.112Z | INFO | auth-service |  | message",
            "event_id",
        ),
        (
            "2026-11-15T09:00:00.112Z | INFO | auth-service | event_id=app-001 |  ",
            "message",
        ),
    ],
)
def test_reports_missing_required_fields(raw_record: str, missing_field: str) -> None:
    result = LogParser().parse(raw_record)

    assert not result.is_valid
    assert result.record is None
    assert result.issue is not None
    assert result.issue.field == missing_field
    assert "missing" in result.issue.reason.lower()


@pytest.mark.parametrize(
    "timestamp",
    ["not-a-date", "2026-99-15T09:00:00.112Z", "2026-11-15 09:00:00"],
)
def test_reports_malformed_or_timezone_free_timestamps(timestamp: str) -> None:
    raw_record = f"{timestamp} | INFO | auth-service | event_id=app-001 | message"

    result = LogParser().parse(raw_record)

    assert not result.is_valid
    assert result.issue is not None
    assert result.issue.field == "timestamp"
    assert "malformed" in result.issue.reason.lower()


@pytest.mark.parametrize(
    "invalid_record",
    [
        "",
        "   ",
        "not a structured log record",
        "2026-11-15T09:00:00.112Z | UNKNOWN | auth-service | event_id=app-001 | message",
        "2026-11-15T09:00:00.112Z | INFO | auth-service | app-001 | message",
    ],
)
def test_invalid_records_return_issues(invalid_record: str) -> None:
    result = LogParser().parse(invalid_record)

    assert not result.is_valid
    assert result.record is None
    assert result.issue is not None
    assert result.issue.reason


def test_preserves_source_metadata_from_ingestion_record(tmp_path: Path) -> None:
    source_path = tmp_path / "application.log"
    ingestion_record = LogRecord(
        path=source_path,
        line_number=17,
        text=(
            "2026-11-15T09:11:02.664Z | INFO | payment-service | event_id=app-017 | "
            "Payment authorized after retry order_id=ORD-73028"
        ),
    )

    parsed = LogParser().parse(ingestion_record).record

    assert parsed is not None
    assert parsed.source_path == source_path
    assert parsed.line_number == 17


def test_streaming_parse_skips_invalid_records_and_continues() -> None:
    records = [
        "malformed record",
        "2026-11-15T09:00:00.112Z | INFO | auth-service | event_id=app-001 | valid",
        "2026-11-15T09:00:01.112Z | UNKNOWN | auth-service | event_id=app-002 | invalid",
        "2026-11-15T09:00:02.112Z | WARNING | auth-service | event_id=app-003 | valid",
    ]
    issues = []

    parsed = list(LogParser().iter_parsed(records, on_invalid=issues.append))

    assert [record.event_id for record in parsed] == ["app-001", "app-003"]
    assert len(issues) == 2


def test_structured_record_serializes_consistently() -> None:
    raw_record = (
        "2026-11-15T09:00:00.112+00:00 | WARNING | cache-service | event_id=app-007 | "
        "Cache miss rate elevated rate=0.38"
    )

    record = LogParser().parse(raw_record).record

    assert record is not None
    assert record.to_dict() == {
        "timestamp": "2026-11-15T09:00:00.112000Z",
        "severity": "WARNING",
        "component": "cache-service",
        "event_id": "app-007",
        "message": "Cache miss rate elevated rate=0.38",
        "attributes": {"rate": "0.38"},
        "source_path": None,
        "line_number": None,
    }
