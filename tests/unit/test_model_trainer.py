"""Tests for coordinated model training and persistence."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.model_trainer import ModelTrainer
from src.storage.model_storage import ModelStorage
from tests.unit.test_isolation_forest import training_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def trainer(tmp_path: Path) -> ModelTrainer:
    return ModelTrainer(
        config_path=PROJECT_ROOT / "config" / "model_config.yaml",
        storage=ModelStorage(tmp_path / "trained", tmp_path / "model_metadata.json"),
    )


def test_trains_saves_metadata_and_reloads_for_prediction(tmp_path: Path) -> None:
    features = training_features()
    result = trainer(tmp_path).train_features(
        features, trained_at=datetime(2026, 2, 3, 4, 5, 6, tzinfo=UTC)
    )

    metadata = json.loads(result.stored_model.metadata_path.read_text(encoding="utf-8"))
    assert result.stored_model.artifact_path.name.startswith(
        "isolation-forest_20260203-t040506-"
    )
    assert metadata["model_type"] == "isolation_forest"
    assert metadata["training_date"] == "2026-02-03T04:05:06Z"
    assert metadata["training_records"] == len(features)
    assert metadata["feature_names"] == list(result.feature_names)
    assert metadata["configuration"]["random_state"] == 42

    loaded = trainer(tmp_path).storage.load(result.stored_model.artifact_path)
    assert isinstance(loaded, IsolationForestDetector)
    predictions = loaded.predict(features[:3])
    assert len(predictions) == 3
    assert [item.source_event.event_id for item in predictions] == [
        item.event_id for item in features[:3]
    ]


def test_rejects_empty_feature_dataset(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        trainer(tmp_path).train_features([])


def test_rejects_naive_training_timestamp(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timezone"):
        trainer(tmp_path).train_features(
            training_features(), trained_at=datetime(2026, 1, 1)
        )
