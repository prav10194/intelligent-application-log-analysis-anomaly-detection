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

    def to_records(self) -> tuple[dict[str, object], ...]:
        """Return storage-friendly rows containing event IDs and named values."""

        return tuple(
            {"event_id": event_id, **dict(zip(self.feature_names, row, strict=True))}
            for event_id, row in zip(self.event_ids, self.values, strict=True)
        )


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
    MISSING_CATEGORY = "__missing__"
    UNKNOWN_CATEGORY = "__unknown__"

    def __init__(
        self,
        *,
        standardize: bool = False,
        imputation_strategy: str = "mean",
    ) -> None:
        if imputation_strategy not in {"mean", "zero"}:
            raise ValueError("imputation_strategy must be 'mean' or 'zero'.")
        self.standardize = standardize
        self.imputation_strategy = imputation_strategy
        self.component_categories: tuple[str, ...] = ()
        self.imputation_values: tuple[float, ...] = ()
        self.means: tuple[float, ...] = ()
        self.scales: tuple[float, ...] = ()
        self._is_fitted = False

    @property
    def feature_names(self) -> tuple[str, ...]:
        if not self._is_fitted:
            raise RuntimeError("FeatureTransformer must be fitted before reading feature names.")
        component_names = tuple(
            f"component={component}"
            for component in (
                *self.component_categories,
                self.MISSING_CATEGORY,
                self.UNKNOWN_CATEGORY,
            )
        )
        time_names = tuple(
            f"time_window={window}"
            for window in (*self.TIME_WINDOWS, self.MISSING_CATEGORY, self.UNKNOWN_CATEGORY)
        )
        return (*self.NUMERIC_FEATURES, *component_names, *time_names)

    def fit(self, records: Iterable[FeatureRecord]) -> FeatureTransformer:
        rows = tuple(records)
        if not rows:
            raise ValueError("Cannot fit feature transformer on an empty dataset.")
        self.component_categories = tuple(
            sorted(
                {
                    category
                    for record in rows
                    if (category := self._valid_category(record.component)) is not None
                }
            )
        )
        numeric_columns = tuple(
            tuple(self._finite_number(getattr(record, name, None)) for record in rows)
            for name in self.NUMERIC_FEATURES
        )
        self.imputation_values = tuple(
            self._imputation_value(column) for column in numeric_columns
        )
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
        numeric_values: list[float] = []
        for index, name in enumerate(self.NUMERIC_FEATURES):
            value = self._finite_number(getattr(record, name, None))
            numeric_values.append(
                value if value is not None else self.imputation_values[index]
            )
        numeric = tuple(numeric_values)
        component = self._category_for_transform(record.component, self.component_categories)
        components = tuple(
            float(component == category)
            for category in (
                *self.component_categories,
                self.MISSING_CATEGORY,
                self.UNKNOWN_CATEGORY,
            )
        )
        time_window = self._time_window_for_transform(record.time_window)
        time_windows = tuple(
            float(time_window == window)
            for window in (*self.TIME_WINDOWS, self.MISSING_CATEGORY, self.UNKNOWN_CATEGORY)
        )
        return (*numeric, *components, *time_windows)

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

    def _imputation_value(self, values: tuple[float | None, ...]) -> float:
        if self.imputation_strategy == "zero":
            return 0.0
        finite_values = tuple(value for value in values if value is not None)
        return sum(finite_values) / len(finite_values) if finite_values else 0.0

    @staticmethod
    def _finite_number(value: object) -> float | None:
        if not isinstance(value, (int, float)):
            return None
        converted = float(value)
        return converted if math.isfinite(converted) else None

    @staticmethod
    def _valid_category(value: object) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        return value.strip()

    def _category_for_transform(
        self,
        value: object,
        fitted_categories: tuple[str, ...],
    ) -> str:
        category = self._valid_category(value)
        if category is None:
            return self.MISSING_CATEGORY
        return category if category in fitted_categories else self.UNKNOWN_CATEGORY

    def _time_window_for_transform(self, value: object) -> str:
        category = self._valid_category(value)
        if category is None:
            return self.MISSING_CATEGORY
        return category if category in self.TIME_WINDOWS else self.UNKNOWN_CATEGORY
