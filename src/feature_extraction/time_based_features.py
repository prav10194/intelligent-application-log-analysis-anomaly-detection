"""Time-derived features for parsed log records."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True, slots=True)
class TimeBasedFeatures:
    """Calendar, clock, and cyclical features for one timestamp."""

    hour: int
    day_of_week: int
    day_of_month: int
    is_weekend: int
    minute_of_day: int
    time_window: str
    hour_sin: float
    hour_cos: float


class TimeBasedFeatureExtractor:
    """Normalize timestamps to UTC and derive stable time-based features."""

    def extract(self, timestamp: datetime) -> TimeBasedFeatures:
        if not isinstance(timestamp, datetime):
            raise TypeError("timestamp must be a datetime.")
        if timestamp.tzinfo is None:
            raise ValueError("timestamp must include timezone information.")

        utc_timestamp = timestamp.astimezone(UTC)
        hour = utc_timestamp.hour
        angle = 2 * math.pi * (hour + utc_timestamp.minute / 60) / 24
        return TimeBasedFeatures(
            hour=hour,
            day_of_week=utc_timestamp.weekday(),
            day_of_month=utc_timestamp.day,
            is_weekend=int(utc_timestamp.weekday() >= 5),
            minute_of_day=hour * 60 + utc_timestamp.minute,
            time_window=self._time_window(hour),
            hour_sin=math.sin(angle),
            hour_cos=math.cos(angle),
        )

    @staticmethod
    def _time_window(hour: int) -> str:
        if 0 <= hour < 6:
            return "night"
        if hour < 12:
            return "morning"
        if hour < 18:
            return "afternoon"
        return "evening"
