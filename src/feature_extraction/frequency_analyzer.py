"""Rolling event and error frequency analysis."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from src.preprocessing.log_parser import ParsedLogRecord, Severity


@dataclass(frozen=True, slots=True)
class FrequencyFeatures:
    """Rolling-window counts associated with one event."""

    event_id: str
    timestamp: datetime
    event_count: int
    error_count: int
    error_frequency: float
    component_event_count: int


class FrequencyAnalyzer:
    """Calculate causal rolling frequencies over a configurable time window."""

    def __init__(self, *, window_minutes: float = 5.0) -> None:
        if window_minutes <= 0:
            raise ValueError("window_minutes must be positive.")
        self.window = timedelta(minutes=window_minutes)

    def analyze(self, records: Iterable[ParsedLogRecord]) -> tuple[FrequencyFeatures, ...]:
        """Return time-ordered counts including each current record."""

        ordered = sorted(records, key=lambda record: (record.timestamp, record.event_id))
        active: deque[ParsedLogRecord] = deque()
        component_counts: Counter[str] = Counter()
        error_count = 0
        features: list[FrequencyFeatures] = []

        for record in ordered:
            if record.timestamp.tzinfo is None:
                raise ValueError(f"Record {record.event_id!r} has a timezone-free timestamp.")
            cutoff = record.timestamp - self.window
            while active and active[0].timestamp < cutoff:
                expired = active.popleft()
                component_counts[expired.component] -= 1
                if component_counts[expired.component] == 0:
                    del component_counts[expired.component]
                if self._is_error(expired):
                    error_count -= 1

            active.append(record)
            component_counts[record.component] += 1
            if self._is_error(record):
                error_count += 1

            event_count = len(active)
            features.append(
                FrequencyFeatures(
                    event_id=record.event_id,
                    timestamp=record.timestamp,
                    event_count=event_count,
                    error_count=error_count,
                    error_frequency=error_count / event_count,
                    component_event_count=component_counts[record.component],
                )
            )

        return tuple(features)

    @staticmethod
    def _is_error(record: ParsedLogRecord) -> bool:
        return record.severity in {Severity.ERROR, Severity.CRITICAL}
