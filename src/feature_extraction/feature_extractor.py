"""Structured machine-learning feature extraction from parsed log records."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from src.feature_extraction.frequency_analyzer import FrequencyAnalyzer
from src.feature_extraction.time_based_features import TimeBasedFeatureExtractor
from src.preprocessing.log_parser import ParsedLogRecord, Severity


@dataclass(frozen=True, slots=True)
class FeatureRecord:
    """Raw numerical and categorical features associated with one event."""

    event_id: str
    timestamp: datetime
    component: str
    time_window: str
    severity_debug: int
    severity_info: int
    severity_warning: int
    severity_error: int
    severity_critical: int
    severity_score: int
    message_length: int
    message_word_count: int
    is_error: int
    has_error_keyword: int
    event_count_window: int
    error_count_window: int
    error_frequency_window: float
    component_event_count_window: int
    hour: int
    day_of_week: int
    day_of_month: int
    is_weekend: int
    minute_of_day: int
    hour_sin: float
    hour_cos: float


class FeatureExtractor:
    """Combine severity, message, frequency, component, and temporal features."""

    _ERROR_KEYWORDS = re.compile(
        r"\b(error|exception|fail(?:ed|ure)?|timeout|rejected|critical|unavailable)\b",
        flags=re.IGNORECASE,
    )
    _SEVERITY_SCORE = {
        Severity.DEBUG: 0,
        Severity.INFO: 1,
        Severity.WARNING: 2,
        Severity.ERROR: 3,
        Severity.CRITICAL: 4,
    }

    def __init__(self, *, frequency_window_minutes: float = 5.0) -> None:
        self.frequency_analyzer = FrequencyAnalyzer(window_minutes=frequency_window_minutes)
        self.time_extractor = TimeBasedFeatureExtractor()

    def extract(self, records: Iterable[ParsedLogRecord]) -> tuple[FeatureRecord, ...]:
        ordered = sorted(records, key=lambda record: (record.timestamp, record.event_id))
        frequency_by_id = {
            feature.event_id: feature for feature in self.frequency_analyzer.analyze(ordered)
        }
        features: list[FeatureRecord] = []

        for record in ordered:
            frequency = frequency_by_id[record.event_id]
            time_features = self.time_extractor.extract(record.timestamp)
            is_error = int(record.severity in {Severity.ERROR, Severity.CRITICAL})
            features.append(
                FeatureRecord(
                    event_id=record.event_id,
                    timestamp=record.timestamp,
                    component=record.component,
                    time_window=time_features.time_window,
                    severity_debug=int(record.severity is Severity.DEBUG),
                    severity_info=int(record.severity is Severity.INFO),
                    severity_warning=int(record.severity is Severity.WARNING),
                    severity_error=int(record.severity is Severity.ERROR),
                    severity_critical=int(record.severity is Severity.CRITICAL),
                    severity_score=self._SEVERITY_SCORE[record.severity],
                    message_length=len(record.message),
                    message_word_count=len(record.message.split()),
                    is_error=is_error,
                    has_error_keyword=int(bool(self._ERROR_KEYWORDS.search(record.message))),
                    event_count_window=frequency.event_count,
                    error_count_window=frequency.error_count,
                    error_frequency_window=frequency.error_frequency,
                    component_event_count_window=frequency.component_event_count,
                    hour=time_features.hour,
                    day_of_week=time_features.day_of_week,
                    day_of_month=time_features.day_of_month,
                    is_weekend=time_features.is_weekend,
                    minute_of_day=time_features.minute_of_day,
                    hour_sin=time_features.hour_sin,
                    hour_cos=time_features.hour_cos,
                )
            )

        return tuple(features)
