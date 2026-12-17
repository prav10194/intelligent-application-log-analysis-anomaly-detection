
"""Isolation Forest training and prediction for extracted log features."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from sklearn.ensemble import IsolationForest

from src.feature_extraction.feature_extractor import FeatureRecord
from src.feature_extraction.feature_transformer import FeatureTransformer


class IsolationForestConfigError(ValueError):
    """Raised when Isolation Forest configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class IsolationForestParameters:
    """Validated parameters accepted by scikit-learn's IsolationForest."""

    n_estimators: int = 100
    contamination: float | str = "auto"
    max_samples: int | float | str = "auto"
    random_state: int | None = 42
    bootstrap: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.n_estimators, bool) or self.n_estimators < 1:
            raise IsolationForestConfigError("n_estimators must be a positive integer.")
        if self.contamination != "auto" and not (
            isinstance(self.contamination, (int, float))
            and not isinstance(self.contamination, bool)
            and 0 < float(self.contamination) <= 0.5
        ):
            raise IsolationForestConfigError(
                "contamination must be 'auto' or a number greater than 0 and at most 0.5."
            )
        valid_max_samples = self.max_samples == "auto" or (
            isinstance(self.max_samples, int)
            and not isinstance(self.max_samples, bool)
            and self.max_samples > 0
        ) or (
            isinstance(self.max_samples, float) and 0 < self.max_samples <= 1
        )
        if not valid_max_samples:
            raise IsolationForestConfigError(
                "max_samples must be 'auto', a positive integer, or a float in (0, 1]."
            )
        if self.random_state is not None and (
            not isinstance(self.random_state, int) or isinstance(self.random_state, bool)
        ):
            raise IsolationForestConfigError("random_state must be an integer or null.")
        if not isinstance(self.bootstrap, bool):
            raise IsolationForestConfigError("bootstrap must be true or false.")

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> IsolationForestParameters:
        allowed = {"n_estimators", "contamination", "max_samples", "random_state", "bootstrap"}
        unknown = set(values) - allowed - {"algorithm"}
        if unknown:
            raise IsolationForestConfigError(
                f"Unknown Isolation Forest configuration values: {', '.join(sorted(unknown))}."
            )
        if values.get("algorithm", "isolation_forest") != "isolation_forest":
            raise IsolationForestConfigError("model.algorithm must be 'isolation_forest'.")
        try:
            return cls(**{key: values[key] for key in allowed if key in values})
        except TypeError as exc:
            raise IsolationForestConfigError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class IsolationForestPrediction:
    """An anomaly prediction tied to its source feature record."""

    source_event: FeatureRecord
    is_anomaly: bool
    prediction: int
    anomaly_score: float
    decision_score: float


class IsolationForestDetector:
    """Prepare features, train an Isolation Forest, and predict anomalies."""

    def __init__(
        self,
        parameters: IsolationForestParameters | None = None,
        *,
        standardize: bool = True,
    ) -> None:
        self.parameters = parameters or IsolationForestParameters()
        self.transformer = FeatureTransformer(standardize=standardize)
        self.model = IsolationForest(
            n_estimators=self.parameters.n_estimators,
            contamination=self.parameters.contamination,
            max_samples=self.parameters.max_samples,
            random_state=self.parameters.random_state,
            bootstrap=self.parameters.bootstrap,
        )
        self._is_fitted = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> IsolationForestDetector:
        """Build a detector from the ``model`` and ``training`` YAML sections."""

        config_path = Path(path)
        try:
            document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise IsolationForestConfigError(
                f"Unable to load model configuration from {config_path}: {exc}"
            ) from exc
        if not isinstance(document, Mapping) or not isinstance(document.get("model"), Mapping):
            raise IsolationForestConfigError("Configuration must contain a 'model' mapping.")
        training = document.get("training", {})
        if not isinstance(training, Mapping):
            raise IsolationForestConfigError("Configuration 'training' must be a mapping.")
        scaling = training.get("feature_scaling", "standard")
        if scaling not in {"standard", "none"}:
            raise IsolationForestConfigError("feature_scaling must be 'standard' or 'none'.")
        return cls(
            IsolationForestParameters.from_mapping(document["model"]),
            standardize=scaling == "standard",
        )

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def feature_names(self) -> tuple[str, ...]:
        if not self._is_fitted:
            raise RuntimeError("IsolationForestDetector must be trained first.")
        return self.transformer.feature_names

    def fit(self, records: Iterable[FeatureRecord]) -> IsolationForestDetector:
        """Fit feature preparation and the Isolation Forest model."""

        rows = self._validated_records(records, operation="train")
        matrix = self.transformer.fit_transform(rows)
        self.model.fit(matrix.values)
        self._is_fitted = True
        return self

    def predict(self, records: Iterable[FeatureRecord]) -> tuple[IsolationForestPrediction, ...]:
        """Return labels and scores, where larger anomaly scores are more unusual."""

        if not self._is_fitted:
            raise RuntimeError("IsolationForestDetector must be trained before prediction.")
        rows = self._validated_records(records, operation="predict")
        matrix = self.transformer.transform(rows)
        predictions = self.model.predict(matrix.values)
        decision_scores = self.model.decision_function(matrix.values)
        return tuple(
            IsolationForestPrediction(
                source_event=record,
                is_anomaly=int(label) == -1,
                prediction=int(label),
                anomaly_score=-float(decision_score),
                decision_score=float(decision_score),
            )
            for record, label, decision_score in zip(
                rows, predictions, decision_scores, strict=True
            )
        )

    def fit_predict(
        self, records: Iterable[FeatureRecord]
    ) -> tuple[IsolationForestPrediction, ...]:
        """Train and predict the same feature records."""

        rows = tuple(records)
        self.fit(rows)
        return self.predict(rows)

    @staticmethod
    def _validated_records(
        records: Iterable[FeatureRecord], *, operation: str
    ) -> tuple[FeatureRecord, ...]:
        try:
            rows = tuple(records)
        except TypeError as exc:
            raise TypeError("records must be an iterable of FeatureRecord values.") from exc
        if not rows:
            raise ValueError(f"Cannot {operation} with an empty feature dataset.")
        if any(not isinstance(record, FeatureRecord) for record in rows):
            raise TypeError("All records must be FeatureRecord values.")
        for record in rows:
            for name in FeatureTransformer.NUMERIC_FEATURES:
                value: Any = getattr(record, name)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Feature '{name}' must be numeric.")
                if not math.isfinite(float(value)):
                    raise ValueError(f"Feature '{name}' must be finite.")
        return rows
