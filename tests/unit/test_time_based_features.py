"""Unit tests for time-derived features."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from src.feature_extraction.time_based_features import TimeBasedFeatureExtractor


@pytest.mark.parametrize(
    ("hour", "expected_window"),
    [(2, "night"), (8, "morning"), (14, "afternoon"), (20, "evening")],
)
def test_assigns_expected_time_windows(hour: int, expected_window: str) -> None:
    features = TimeBasedFeatureExtractor().extract(
        datetime(2026, 11, 16, hour, 15, tzinfo=UTC)
    )

    assert features.hour == hour
    assert features.minute_of_day == hour * 60 + 15
    assert features.time_window == expected_window


def test_extracts_day_and_weekend_indicators() -> None:
    sunday = TimeBasedFeatureExtractor().extract(datetime(2026, 11, 15, 9, tzinfo=UTC))
    monday = TimeBasedFeatureExtractor().extract(datetime(2026, 11, 16, 9, tzinfo=UTC))

    assert sunday.day_of_week == 6
    assert sunday.day_of_month == 15
    assert sunday.is_weekend == 1
    assert monday.day_of_week == 0
    assert monday.is_weekend == 0


def test_normalizes_offset_timestamp_to_utc() -> None:
    eastern = timezone(timedelta(hours=-5))

    features = TimeBasedFeatureExtractor().extract(datetime(2026, 11, 15, 4, tzinfo=eastern))

    assert features.hour == 9
    assert features.time_window == "morning"


def test_cyclical_features_have_expected_midnight_values() -> None:
    features = TimeBasedFeatureExtractor().extract(datetime(2026, 11, 15, 0, tzinfo=UTC))

    assert features.hour_sin == pytest.approx(0.0)
    assert features.hour_cos == pytest.approx(1.0)


def test_rejects_timezone_free_timestamp() -> None:
    with pytest.raises(ValueError, match="timezone"):
        TimeBasedFeatureExtractor().extract(datetime(2026, 11, 15, 9))
