"""Unit tests for categorical encoding and numeric preparation."""

from datetime import UTC, datetime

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
