"""Unit tests for parsed-record field and type validation."""

from datetime import UTC, datetime

from src.preprocessing.data_validator import DataValidator
from src.preprocessing.log_parser import ParsedLogRecord, Severity


def valid_record() -> ParsedLogRecord:
    return ParsedLogRecord(
        timestamp=datetime(2026, 11, 15, 9, 0, tzinfo=UTC),
        severity=Severity.INFO,
        component="auth-service",
        event_id="app-001",
        message="User login succeeded",
        attributes={"user_id": "1842"},
        raw_record="raw",
    )


def test_valid_parsed_record_passes() -> None:
    result = DataValidator().validate(valid_record())

    assert result.is_valid
    assert result.issues == ()


def test_reports_all_missing_required_fields() -> None:
    result = DataValidator().validate({})

    assert not result.is_valid
    assert {issue.field for issue in result.issues} == set(DataValidator.REQUIRED_FIELDS)


def test_reports_invalid_field_types() -> None:
    result = DataValidator().validate(
        {
            "timestamp": "2026-11-15T09:00:00Z",
            "severity": "INFO",
            "component": 42,
            "event_id": [],
            "message": " ",
            "attributes": {"attempt": 1},
        }
    )

    assert not result.is_valid
    assert {issue.field for issue in result.issues} == {
        "timestamp",
        "severity",
        "component",
        "event_id",
        "message",
        "attributes",
    }


def test_rejects_timezone_free_datetime() -> None:
    record = valid_record().to_dict()
    record["timestamp"] = datetime(2026, 11, 15, 9, 0)
    record["severity"] = Severity.INFO

    result = DataValidator().validate(record)

    assert not result.is_valid
    assert result.issues[0].field == "timestamp"
    assert "timezone" in result.issues[0].reason.lower()


def test_rejects_non_record_input() -> None:
    result = DataValidator().validate(object())  # type: ignore[arg-type]

    assert not result.is_valid
    assert result.issues[0].field == "record"
