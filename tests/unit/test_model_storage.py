"""Tests for trained model persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.storage.model_storage import (
    ModelArtifactExistsError,
    ModelStorage,
    ModelStorageError,
)


def storage(tmp_path: Path) -> ModelStorage:
    return ModelStorage(tmp_path / "trained", tmp_path / "model_metadata.json")


def test_saves_and_loads_model_with_metadata(tmp_path: Path) -> None:
    model_storage = storage(tmp_path)
    model = {"kind": "test", "values": [1, 2, 3]}
    metadata = {"model_type": "test"}

    result = model_storage.save(
        model, model_name="test-model", version="20260101-t120000-z", metadata=metadata
    )

    assert result.artifact_path.name == "test-model_20260101-t120000-z.joblib"
    assert model_storage.load(result.artifact_path) == model
    assert json.loads(result.metadata_path.read_text(encoding="utf-8")) == metadata


def test_prevents_accidental_overwrite(tmp_path: Path) -> None:
    model_storage = storage(tmp_path)
    arguments = {
        "model_name": "test-model",
        "version": "version-1",
        "metadata": {"model_type": "test"},
    }
    model_storage.save({}, **arguments)

    with pytest.raises(ModelArtifactExistsError, match="already exists"):
        model_storage.save({}, **arguments)


@pytest.mark.parametrize("unsafe", ["../model", "Model Name", "model_name", ""])
def test_rejects_unsafe_model_names(tmp_path: Path, unsafe: str) -> None:
    with pytest.raises(ValueError, match="model_name"):
        storage(tmp_path).save({}, model_name=unsafe, version="v1", metadata={})


def test_rejects_loading_outside_trained_directory(tmp_path: Path) -> None:
    outside = tmp_path / "outside.joblib"
    outside.write_bytes(b"not a model")

    with pytest.raises(ModelStorageError, match="inside"):
        storage(tmp_path).load(outside)
