"""Unit tests for safe timestamp conversion."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from src.preprocessing.timestamp_processor import TimestampProcessor


@pytest.mark.parametrize(
    "value",
    [
        "2026-11-15T09:00:00.112Z",
        "2026-11-15T09:00:00Z",
        "2026-11-15T09:00:00.112+00:00",
        "2026-11-15 09:00:00,112",
        "2026-11-15 09:00:00",
    ],
)
def test_converts_supported_timestamp_formats(value: str) -> None:
    result = TimestampProcessor().normalize(value)

    assert result.is_valid
    assert result.issue is None
    assert result.value is not None
    assert result.value.tzinfo is UTC
    assert result.value.date().isoformat() == "2026-11-15"


def test_converts_offset_datetime_to_utc() -> None:
    eastern = timezone(timedelta(hours=-5))
    value = datetime(2026, 11, 15, 4, 0, tzinfo=eastern)

    result = TimestampProcessor().normalize(value)

    assert result.value == datetime(2026, 11, 15, 9, 0, tzinfo=UTC)


def test_assigns_configured_timezone_to_naive_datetime() -> None:
    eastern = timezone(timedelta(hours=-5))
    processor = TimestampProcessor(assume_timezone=eastern)

    result = processor.normalize(datetime(2026, 11, 15, 4, 0))

    assert result.value == datetime(2026, 11, 15, 9, 0, tzinfo=UTC)


@pytest.mark.parametrize("value", [None, "", "not-a-date", "2026-99-15T09:00:00Z", 123])
def test_handles_missing_and_invalid_values_safely(value: object) -> None:
    result = TimestampProcessor().normalize(value)

    assert not result.is_valid
    assert result.value is None
    assert result.issue is not None
    assert result.issue.reason


def test_returns_consistent_iso_timestamp() -> None:
    value = "2026-11-15T09:00:00.112Z"

    assert TimestampProcessor().to_iso8601(value) == "2026-11-15T09:00:00.112Z"
