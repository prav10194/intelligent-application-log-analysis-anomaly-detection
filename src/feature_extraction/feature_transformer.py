"""Categorical encoding and numerical preparation for feature records."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from src.feature_extraction.feature_extractor import FeatureRecord


@dataclass(frozen=True, slots=True)
class FeatureMatrix:
    """Framework-neutral numeric feature matrix with column metadata."""

    values: tuple[tuple[float, ...], ...]
    feature_names: tuple[str, ...]
    event_ids: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.values), len(self.feature_names))


class FeatureTransformer:
    """Fit deterministic category vocabularies and prepare numeric matrices."""

    NUMERIC_FEATURES = (
        "severity_debug",
        "severity_info",
        "severity_warning",
        "severity_error",
        "severity_critical",
        "severity_score",
        "message_length",
        "message_word_count",
        "is_error",
        "has_error_keyword",
        "event_count_window",
        "error_count_window",
        "error_frequency_window",
        "component_event_count_window",
        "hour",
        "day_of_week",
        "day_of_month",
        "is_weekend",
        "minute_of_day",
        "hour_sin",
        "hour_cos",
    )
    TIME_WINDOWS = ("night", "morning", "afternoon", "evening")

    def __init__(self, *, standardize: bool = False) -> None:
        self.standardize = standardize
        self.component_categories: tuple[str, ...] = ()
        self.means: tuple[float, ...] = ()
        self.scales: tuple[float, ...] = ()
        self._is_fitted = False

    @property
    def feature_names(self) -> tuple[str, ...]:
        if not self._is_fitted:
            raise RuntimeError("FeatureTransformer must be fitted before reading feature names.")
        component_names = tuple(
            f"component={component}" for component in (*self.component_categories, "__unknown__")
        )
        time_names = tuple(f"time_window={window}" for window in self.TIME_WINDOWS)
        return (*self.NUMERIC_FEATURES, *component_names, *time_names)

    def fit(self, records: Iterable[FeatureRecord]) -> FeatureTransformer:
        rows = tuple(records)
        if not rows:
            raise ValueError("Cannot fit feature transformer on an empty dataset.")
        self.component_categories = tuple(sorted({record.component for record in rows}))
        raw_rows = tuple(self._raw_row(record) for record in rows)
        numeric_count = len(self.NUMERIC_FEATURES)
        self.means = tuple(
            sum(row[index] for row in raw_rows) / len(raw_rows) for index in range(numeric_count)
        )
        self.scales = tuple(
            self._standard_deviation(raw_rows, index, self.means[index])
            for index in range(numeric_count)
        )
        self._is_fitted = True
        return self

    def transform(self, records: Iterable[FeatureRecord]) -> FeatureMatrix:
        if not self._is_fitted:
            raise RuntimeError("FeatureTransformer must be fitted before transform().")
        rows = tuple(records)
        values = tuple(self._transform_row(record) for record in rows)
        return FeatureMatrix(
            values=values,
            feature_names=self.feature_names,
            event_ids=tuple(record.event_id for record in rows),
        )

    def fit_transform(self, records: Iterable[FeatureRecord]) -> FeatureMatrix:
        rows = tuple(records)
        self.fit(rows)
        return self.transform(rows)

    def _raw_row(self, record: FeatureRecord) -> tuple[float, ...]:
        numeric = tuple(float(getattr(record, name)) for name in self.NUMERIC_FEATURES)
        components = tuple(
            float(record.component == category) for category in self.component_categories
        )
        component_unknown = (float(record.component not in self.component_categories),)
        time_windows = tuple(float(record.time_window == window) for window in self.TIME_WINDOWS)
        return (*numeric, *components, *component_unknown, *time_windows)

    def _transform_row(self, record: FeatureRecord) -> tuple[float, ...]:
        row = self._raw_row(record)
        if not self.standardize:
            return row
        numeric_count = len(self.NUMERIC_FEATURES)
        standardized = tuple(
            (row[index] - self.means[index]) / self.scales[index]
            for index in range(numeric_count)
        )
        return (*standardized, *row[numeric_count:])

    @staticmethod
    def _standard_deviation(
        rows: tuple[tuple[float, ...], ...],
        index: int,
        mean: float,
    ) -> float:
        variance = sum((row[index] - mean) ** 2 for row in rows) / len(rows)
        deviation = math.sqrt(variance)
        return deviation if deviation > 0 else 1.0
