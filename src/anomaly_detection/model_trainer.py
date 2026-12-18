
"""Coordinate log feature preparation, model training, and persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.feature_extraction.feature_extractor import FeatureExtractor, FeatureRecord
from src.preprocessing.log_parser import ParsedLogRecord
from src.storage.model_storage import ModelStorage, StoredModel


@dataclass(frozen=True, slots=True)
class ModelTrainingResult:
    """Summary of a completed training and persistence run."""

    detector: IsolationForestDetector
    stored_model: StoredModel
    training_records: int
    feature_names: tuple[str, ...]
    trained_at: datetime


class ModelTrainer:
    """Build an Isolation Forest from parsed logs or extracted feature records."""

    def __init__(
        self,
        *,
        config_path: str | Path = "config/model_config.yaml",
        storage: ModelStorage | None = None,
        frequency_window_minutes: float = 5,
    ) -> None:
        self.config_path = Path(config_path)
        self.storage = storage or ModelStorage()
        self.feature_extractor = FeatureExtractor(
            frequency_window_minutes=frequency_window_minutes
        )

    def train(
        self,
        records: list[ParsedLogRecord] | tuple[ParsedLogRecord, ...],
        *,
        trained_at: datetime | None = None,
    ) -> ModelTrainingResult:
        """Extract machine-learning features and train a persisted model."""

        if not records:
            raise ValueError("Cannot train with an empty parsed-log dataset.")
        return self.train_features(
            self.feature_extractor.extract(records), trained_at=trained_at
        )

    def train_features(
        self,
        records: list[FeatureRecord] | tuple[FeatureRecord, ...],
        *,
        trained_at: datetime | None = None,
    ) -> ModelTrainingResult:
        """Train and persist from already extracted feature records."""

        features = tuple(records)
        if not features:
            raise ValueError("Cannot train with an empty feature dataset.")
        effective_time = trained_at or datetime.now(UTC)
        if effective_time.tzinfo is None:
            raise ValueError("trained_at must include timezone information.")

        detector = IsolationForestDetector.from_yaml(self.config_path).fit(features)
        version = effective_time.astimezone(UTC).strftime("%Y%m%d-t%H%M%S-%f-z")
        artifact_filename = f"isolation-forest_{version}.joblib"
        metadata = {
            "model_type": "isolation_forest",
            "training_date": effective_time.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "artifact": artifact_filename,
            "training_records": len(features),
            "feature_names": list(detector.feature_names),
            "configuration": {
                **asdict(detector.parameters),
                "feature_scaling": (
                    "standard" if detector.transformer.standardize else "none"
                ),
            },
        }
        stored = self.storage.save(
            detector,
            model_name="isolation-forest",
            version=version,
            metadata=metadata,
        )
        return ModelTrainingResult(
            detector=detector,
            stored_model=stored,
            training_records=len(features),
            feature_names=detector.feature_names,
            trained_at=effective_time,
        )
