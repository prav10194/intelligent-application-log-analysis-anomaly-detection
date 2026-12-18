
"""Safe persistence for trained model artifacts and their metadata."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


class ModelStorageError(RuntimeError):
    """Base error for model persistence failures."""


class ModelArtifactExistsError(ModelStorageError):
    """Raised when saving would overwrite an existing artifact."""


@dataclass(frozen=True, slots=True)
class StoredModel:
    """Paths written for a persisted model."""

    artifact_path: Path
    metadata_path: Path


class ModelStorage:
    """Save and load trusted joblib models within a dedicated directory."""

    _SAFE_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

    def __init__(
        self,
        trained_directory: str | Path = "models/trained",
        metadata_path: str | Path = "models/model_metadata.json",
    ) -> None:
        self.trained_directory = Path(trained_directory)
        self.metadata_path = Path(metadata_path)

    def save(
        self,
        model: object,
        *,
        model_name: str,
        version: str,
        metadata: dict[str, Any],
        overwrite: bool = False,
    ) -> StoredModel:
        """Persist a model and metadata without silently replacing an artifact."""

        safe_name = self._validated_segment(model_name, "model_name")
        safe_version = self._validated_segment(version, "version")
        self.trained_directory.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path = self.trained_directory / f"{safe_name}_{safe_version}.joblib"
        if artifact_path.exists() and not overwrite:
            raise ModelArtifactExistsError(f"Model artifact already exists: {artifact_path}")

        artifact_temp = artifact_path.with_suffix(".joblib.tmp")
        metadata_temp = self.metadata_path.with_suffix(".json.tmp")
        try:
            joblib.dump(model, artifact_temp)
            artifact_temp.replace(artifact_path)
            metadata_temp.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            metadata_temp.replace(self.metadata_path)
        except (OSError, TypeError, ValueError) as exc:
            artifact_temp.unlink(missing_ok=True)
            metadata_temp.unlink(missing_ok=True)
            raise ModelStorageError(f"Unable to save model artifact: {exc}") from exc
        return StoredModel(artifact_path=artifact_path, metadata_path=self.metadata_path)

    def load(self, artifact_path: str | Path) -> object:
        """Load a trusted joblib artifact located inside the trained directory."""

        path = Path(artifact_path)
        if not path.is_absolute():
            path = self.trained_directory / path
        try:
            resolved = path.resolve(strict=True)
            trained_root = self.trained_directory.resolve(strict=True)
            resolved.relative_to(trained_root)
        except (OSError, ValueError) as exc:
            raise ModelStorageError(
                f"Model artifact must exist inside {self.trained_directory}: {path}"
            ) from exc
        if resolved.suffix != ".joblib":
            raise ModelStorageError("Model artifact must use the .joblib extension.")
        try:
            return joblib.load(resolved)
        except (OSError, ValueError, TypeError) as exc:
            raise ModelStorageError(f"Unable to load model artifact {resolved}: {exc}") from exc

    @classmethod
    def _validated_segment(cls, value: str, field: str) -> str:
        if not isinstance(value, str) or not cls._SAFE_NAME.fullmatch(value):
            raise ValueError(
                f"{field} must contain lowercase letters, numbers, and single hyphens only."
            )
        return value
