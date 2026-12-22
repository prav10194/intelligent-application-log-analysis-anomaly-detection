
"""Coordinate machine-learning and statistical anomaly detection."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.statistical_detector import StatisticalDetector
from src.feature_extraction.feature_extractor import FeatureRecord


class DetectionStatus(StrEnum):
    NORMAL = "normal"
    ANOMALOUS = "anomalous"


class AnomalyDetectionError(RuntimeError):
    """Raised when coordinated detection cannot produce reliable results."""


@dataclass(frozen=True, slots=True)
class AnomalyDetectionResult:
    """Consistent combined result for one normal or anomalous event."""

    event_id: str
    timestamp: datetime
    status: DetectionStatus
    is_anomaly: bool
    score: float
    detectors: tuple[str, ...]
    reasons: tuple[str, ...]
    source_event: FeatureRecord


class AnomalyDetector:
    """Run both detectors and merge their decisions by event ID."""

    def __init__(
        self,
        isolation_forest: IsolationForestDetector,
        statistical_detector: StatisticalDetector,
    ) -> None:
        self.isolation_forest = isolation_forest
        self.statistical_detector = statistical_detector

    def detect(
        self, records: Iterable[FeatureRecord]
    ) -> tuple[AnomalyDetectionResult, ...]:
        try:
            rows = tuple(records)
        except TypeError as exc:
            raise AnomalyDetectionError(
                "records must be an iterable of FeatureRecord values."
            ) from exc
        if not rows:
            raise AnomalyDetectionError("Cannot detect anomalies in an empty dataset.")
        if any(not isinstance(record, FeatureRecord) for record in rows):
            raise AnomalyDetectionError("All records must be FeatureRecord values.")
        event_ids = [record.event_id for record in rows]
        if len(event_ids) != len(set(event_ids)):
            raise AnomalyDetectionError("Feature event IDs must be unique.")

        try:
            isolation_results = self.isolation_forest.predict(rows)
            statistical_results = self.statistical_detector.detect(rows)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise AnomalyDetectionError(f"Detector prediction failed: {exc}") from exc

        isolation_by_id = {result.source_event.event_id: result for result in isolation_results}
        if len(isolation_by_id) != len(rows) or set(isolation_by_id) != set(event_ids):
            raise AnomalyDetectionError(
                "Isolation Forest must return exactly one prediction for every event."
            )
        statistical_by_id = {
            result.source_event.event_id: result for result in statistical_results
        }
        if len(statistical_by_id) != len(statistical_results):
            raise AnomalyDetectionError("Statistical detector returned duplicate event results.")
        if not set(statistical_by_id) <= set(event_ids):
            raise AnomalyDetectionError("Statistical detector returned an unknown event.")

        combined: list[AnomalyDetectionResult] = []
        for record in rows:
            isolation = isolation_by_id[record.event_id]
            statistical = statistical_by_id.get(record.event_id)
            detectors: list[str] = []
            reasons: list[str] = []
            scores: list[float] = []
            if isolation.is_anomaly:
                detectors.append("isolation_forest")
                reasons.append("Isolation Forest classified the event as anomalous.")
                scores.append(self._finite_score(isolation.anomaly_score))
            if statistical is not None:
                detectors.append("statistical")
                reasons.append(statistical.reason)
                scores.append(self._finite_score(statistical.score))
            is_anomaly = bool(detectors)
            combined.append(
                AnomalyDetectionResult(
                    event_id=record.event_id,
                    timestamp=record.timestamp,
                    status=(
                        DetectionStatus.ANOMALOUS if is_anomaly else DetectionStatus.NORMAL
                    ),
                    is_anomaly=is_anomaly,
                    score=max(scores, default=0.0),
                    detectors=tuple(detectors),
                    reasons=tuple(reasons),
                    source_event=record,
                )
            )
        return tuple(combined)

    @staticmethod
    def _finite_score(value: float) -> float:
        converted = float(value)
        return converted if math.isfinite(converted) else 0.0
