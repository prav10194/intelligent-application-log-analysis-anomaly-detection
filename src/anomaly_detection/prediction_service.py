
"""Load a trained model and provide resilient anomaly predictions."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from src.anomaly_detection.anomaly_detector import (
    AnomalyDetectionError,
    AnomalyDetectionResult,
    AnomalyDetector,
)
from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.statistical_detector import StatisticalDetector
from src.feature_extraction.feature_extractor import FeatureRecord
from src.storage.model_storage import ModelStorage, ModelStorageError


@dataclass(frozen=True, slots=True)
class PredictionBatch:
    """Prediction output that represents success or a recoverable failure."""

    results: tuple[AnomalyDetectionResult, ...] = ()
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None

    @property
    def anomalies(self) -> tuple[AnomalyDetectionResult, ...]:
        return tuple(result for result in self.results if result.is_anomaly)


class PredictionService:
    """Lazily load model artifacts and coordinate predictions."""

    def __init__(
        self,
        *,
        models_directory: str | Path = "models/trained",
        metadata_path: str | Path = "models/model_metadata.json",
        config_path: str | Path = "config/model_config.yaml",
    ) -> None:
        self.models_directory = Path(models_directory)
        self.metadata_path = Path(metadata_path)
        self.config_path = Path(config_path)
        self.storage = ModelStorage(self.models_directory, self.metadata_path)
        self._detector: AnomalyDetector | None = None

    @property
    def model_loaded(self) -> bool:
        return self._detector is not None

    def predict(self, records: Iterable[FeatureRecord]) -> PredictionBatch:
        """Return combined predictions or a clear recoverable error."""

        try:
            detector = self._detector or self._load_detector()
            results = detector.detect(records)
        except (AnomalyDetectionError, ModelStorageError, OSError, ValueError, TypeError) as exc:
            return PredictionBatch(error=str(exc))
        self._detector = detector
        return PredictionBatch(results=results)

    def _load_detector(self) -> AnomalyDetector:
        try:
            payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ModelStorageError(
                f"Model metadata file was not found: {self.metadata_path}"
            ) from exc
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ModelStorageError(f"Unable to read model metadata: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ModelStorageError("Model metadata must contain a JSON object.")
        artifact = payload.get("artifact")
        if not isinstance(artifact, str) or not artifact:
            raise ModelStorageError("Model metadata must contain a non-empty artifact name.")
        loaded = self.storage.load(artifact)
        if not isinstance(loaded, IsolationForestDetector):
            raise ModelStorageError(
                "Loaded artifact is not a compatible IsolationForestDetector."
            )
        statistical = StatisticalDetector.from_yaml(self.config_path)
        return AnomalyDetector(loaded, statistical)
