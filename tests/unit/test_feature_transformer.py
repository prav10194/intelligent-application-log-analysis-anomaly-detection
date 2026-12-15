"""Unit tests for categorical encoding and numeric preparation."""

import math
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

import pytest

from src.feature_extraction.feature_extractor import FeatureExtractor
from src.feature_extraction.feature_transformer import FeatureTransformer
from src.preprocessing.log_parser import ParsedLogRecord, Severity


def parsed_record(
    event_id: str,
    component: str,
    severity: Severity,
    hour: int,
) -> ParsedLogRecord:
    return ParsedLogRecord(
        timestamp=datetime(2026, 11, 16, hour, tzinfo=UTC),
        severity=severity,
        component=component,
        event_id=event_id,
        message="request failed" if severity is Severity.ERROR else "request completed",
        attributes={},
        raw_record="raw",
    )


def feature_records():
    return FeatureExtractor().extract(
        [
            parsed_record("evt-1", "api", Severity.INFO, 8),
            parsed_record("evt-2", "worker", Severity.ERROR, 14),
        ]
    )


def test_produces_expected_feature_names_shape_and_float_types() -> None:
    matrix = FeatureTransformer().fit_transform(feature_records())

    assert matrix.shape == (2, len(matrix.feature_names))
    assert matrix.event_ids == ("evt-1", "evt-2")
    assert "message_length" in matrix.feature_names
    assert "is_error" in matrix.feature_names
    assert "component=api" in matrix.feature_names
    assert "component=worker" in matrix.feature_names
    assert "component=__unknown__" in matrix.feature_names
    assert "time_window=morning" in matrix.feature_names
    assert all(isinstance(value, float) for row in matrix.values for value in row)


def test_one_hot_component_and_time_window_values() -> None:
    matrix = FeatureTransformer().fit_transform(feature_records())
    api_index = matrix.feature_names.index("component=api")
    worker_index = matrix.feature_names.index("component=worker")
    morning_index = matrix.feature_names.index("time_window=morning")
    afternoon_index = matrix.feature_names.index("time_window=afternoon")

    assert matrix.values[0][api_index] == 1.0
    assert matrix.values[0][worker_index] == 0.0
    assert matrix.values[0][morning_index] == 1.0
    assert matrix.values[1][worker_index] == 1.0
    assert matrix.values[1][afternoon_index] == 1.0


def test_unknown_component_uses_reserved_column() -> None:
    training = feature_records()
    transformer = FeatureTransformer().fit(training)
    unknown = FeatureExtractor().extract(
        [parsed_record("evt-3", "new-service", Severity.WARNING, 20)]
    )

    matrix = transformer.transform(unknown)
    unknown_index = matrix.feature_names.index("component=__unknown__")

    assert matrix.values[0][unknown_index] == 1.0


def test_standardization_centers_variable_numeric_features() -> None:
    matrix = FeatureTransformer(standardize=True).fit_transform(feature_records())
    severity_score_index = matrix.feature_names.index("severity_score")

    assert sum(row[severity_score_index] for row in matrix.values) == pytest.approx(0.0)
    assert matrix.values[0][severity_score_index] == pytest.approx(-1.0)
    assert matrix.values[1][severity_score_index] == pytest.approx(1.0)


def test_requires_fit_and_non_empty_training_data() -> None:
    with pytest.raises(RuntimeError, match="fitted"):
        FeatureTransformer().transform(feature_records())
    with pytest.raises(ValueError, match="empty"):
        FeatureTransformer().fit([])


def test_empty_prediction_set_preserves_fitted_columns() -> None:
    transformer = FeatureTransformer().fit(feature_records())

    matrix = transformer.transform([])

    assert matrix.shape == (0, len(transformer.feature_names))
    assert matrix.feature_names == transformer.feature_names


def test_missing_numeric_values_are_mean_imputed() -> None:
    records = feature_records()
    expected_mean = sum(record.message_length for record in records) / len(records)
    transformer = FeatureTransformer(imputation_strategy="mean").fit(records)
    missing = replace(records[0], message_length=cast(Any, None))

    matrix = transformer.transform([missing])
    index = matrix.feature_names.index("message_length")

    assert matrix.values[0][index] == expected_mean


def test_invalid_numeric_values_are_replaced_with_finite_values() -> None:
    records = feature_records()
    invalid = replace(
        records[0],
        error_frequency_window=cast(Any, float("nan")),
        hour_sin=cast(Any, float("inf")),
    )

    matrix = FeatureTransformer(imputation_strategy="zero").fit_transform([invalid, records[1]])

    assert all(math.isfinite(value) for row in matrix.values for value in row)


def test_missing_categories_use_reserved_columns() -> None:
    records = feature_records()
    transformer = FeatureTransformer().fit(records)
    missing = replace(
        records[0],
        component=cast(Any, None),
        time_window=cast(Any, ""),
    )

    matrix = transformer.transform([missing])

    assert matrix.values[0][matrix.feature_names.index("component=__missing__")] == 1.0
    assert matrix.values[0][matrix.feature_names.index("time_window=__missing__")] == 1.0


def test_training_and_prediction_have_identical_columns() -> None:
    records = feature_records()
    transformer = FeatureTransformer().fit(records)
    training_matrix = transformer.transform(records)
    prediction_matrix = transformer.transform(
        [FeatureExtractor().extract([parsed_record("evt-3", "unseen", Severity.INFO, 20)])[0]]
    )

    assert prediction_matrix.feature_names == training_matrix.feature_names
    assert prediction_matrix.shape[1] == training_matrix.shape[1]


def test_matrix_serializes_named_feature_records() -> None:
    matrix = FeatureTransformer().fit_transform(feature_records())

    records = matrix.to_records()

    assert records[0]["event_id"] == "evt-1"
    assert records[0]["message_length"] == matrix.values[0][
        matrix.feature_names.index("message_length")
    ]
