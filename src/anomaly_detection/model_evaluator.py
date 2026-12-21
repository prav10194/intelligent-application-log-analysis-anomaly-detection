
"""Evaluate anomaly detectors against labeled sample events."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from sklearn.metrics import roc_auc_score

from src.anomaly_detection.isolation_forest import IsolationForestPrediction
from src.anomaly_detection.statistical_detector import StatisticalAnomalyResult
from src.feature_extraction.feature_extractor import FeatureRecord


@dataclass(frozen=True, slots=True)
class ConfusionMatrix:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    precision: float
    recall: float
    f1_score: float
    accuracy: float
    roc_auc: float | None
    confusion_matrix: ConfusionMatrix


@dataclass(frozen=True, slots=True)
class DetectorEvaluation:
    detector: str
    predicted_anomalies: int
    predicted_event_ids: tuple[str, ...]
    metrics: EvaluationMetrics


@dataclass(frozen=True, slots=True)
class DetectorComparison:
    both_detected: tuple[str, ...]
    isolation_forest_only: tuple[str, ...]
    statistical_only: tuple[str, ...]
    neither_detected: tuple[str, ...]
    agreement_rate: float


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    generated_at: datetime
    evaluated_events: int
    labeled_anomalies: int
    isolation_forest: DetectorEvaluation
    statistical_detector: DetectorEvaluation
    comparison: DetectorComparison

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["generated_at"] = self.generated_at.astimezone(UTC).isoformat().replace(
            "+00:00", "Z"
        )
        return payload


class ModelEvaluator:
    """Calculate binary metrics and compare detector decisions."""

    _SAFE_RUN_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

    @staticmethod
    def load_labeled_anomalies(path: str | Path) -> frozenset[str]:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to load anomaly labels from {path}: {exc}") from exc
        anomalies = payload.get("anomalies") if isinstance(payload, Mapping) else None
        if not isinstance(anomalies, list):
            raise ValueError("Anomaly label file must contain an 'anomalies' list.")
        event_ids: set[str] = set()
        for anomaly in anomalies:
            if not isinstance(anomaly, Mapping) or not anomaly.get("expected", False):
                continue
            values = anomaly.get("event_ids")
            if not isinstance(values, list) or not all(
                isinstance(event_id, str) and event_id for event_id in values
            ):
                raise ValueError("Each expected anomaly must contain valid event_ids.")
            event_ids.update(values)
        if not event_ids:
            raise ValueError("No expected anomaly event IDs were found.")
        return frozenset(event_ids)

    def evaluate(
        self,
        features: Iterable[FeatureRecord],
        isolation_predictions: Iterable[IsolationForestPrediction],
        statistical_results: Iterable[StatisticalAnomalyResult],
        labeled_anomalies: set[str] | frozenset[str],
        *,
        generated_at: datetime | None = None,
    ) -> EvaluationReport:
        rows = tuple(features)
        if not rows:
            raise ValueError("Cannot evaluate an empty feature dataset.")
        event_ids = tuple(record.event_id for record in rows)
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("Feature event IDs must be unique.")
        known_ids = set(event_ids)
        unknown_labels = set(labeled_anomalies) - known_ids
        if unknown_labels:
            unknown_text = ", ".join(sorted(unknown_labels))
            raise ValueError(f"Labels reference unknown events: {unknown_text}")

        isolation = tuple(isolation_predictions)
        isolation_by_id = {result.source_event.event_id: result for result in isolation}
        if len(isolation_by_id) != len(isolation) or set(isolation_by_id) != known_ids:
            raise ValueError("Isolation Forest predictions must contain every event exactly once.")
        statistical = tuple(statistical_results)
        statistical_ids = {result.source_event.event_id for result in statistical}
        if not statistical_ids <= known_ids:
            raise ValueError("Statistical results contain unknown events.")

        isolation_ids = {
            event_id for event_id, result in isolation_by_id.items() if result.is_anomaly
        }
        isolation_scores = {
            event_id: result.anomaly_score for event_id, result in isolation_by_id.items()
        }
        statistical_scores = {event_id: 0.0 for event_id in known_ids}
        for result in statistical:
            statistical_scores[result.source_event.event_id] = result.score

        effective_time = generated_at or datetime.now(UTC)
        if effective_time.tzinfo is None:
            raise ValueError("generated_at must include timezone information.")
        return EvaluationReport(
            generated_at=effective_time,
            evaluated_events=len(rows),
            labeled_anomalies=len(labeled_anomalies),
            isolation_forest=self._evaluate_detector(
                "isolation_forest",
                event_ids,
                set(labeled_anomalies),
                isolation_ids,
                isolation_scores,
            ),
            statistical_detector=self._evaluate_detector(
                "statistical_detector",
                event_ids,
                set(labeled_anomalies),
                statistical_ids,
                statistical_scores,
            ),
            comparison=self._compare(event_ids, isolation_ids, statistical_ids),
        )

    def save(
        self,
        report: EvaluationReport,
        output_directory: str | Path = "models/evaluation",
        *,
        run_id: str | None = None,
    ) -> Path:
        effective_run_id = run_id or report.generated_at.astimezone(UTC).strftime(
            "%Y%m%d-t%H%M%S-%f-z"
        )
        if not self._SAFE_RUN_ID.fullmatch(effective_run_id):
            raise ValueError("run_id must contain lowercase letters, numbers, and hyphens only.")
        output = Path(output_directory)
        output.mkdir(parents=True, exist_ok=True)
        destination = output / f"model-evaluation_{effective_run_id}.json"
        if destination.exists():
            raise FileExistsError(f"Evaluation output already exists: {destination}")
        temporary = destination.with_suffix(".json.tmp")
        try:
            temporary.write_text(
                json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary.replace(destination)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
        return destination

    @staticmethod
    def _evaluate_detector(
        name: str,
        event_ids: tuple[str, ...],
        labels: set[str],
        predictions: set[str],
        scores: Mapping[str, float],
    ) -> DetectorEvaluation:
        true_positive = len(predictions & labels)
        false_positive = len(predictions - labels)
        false_negative = len(labels - predictions)
        true_negative = len(set(event_ids) - predictions - labels)
        precision = ModelEvaluator._safe_divide(true_positive, true_positive + false_positive)
        recall = ModelEvaluator._safe_divide(true_positive, true_positive + false_negative)
        f1_score = ModelEvaluator._safe_divide(2 * precision * recall, precision + recall)
        accuracy = ModelEvaluator._safe_divide(
            true_positive + true_negative, len(event_ids)
        )
        labels_binary = [int(event_id in labels) for event_id in event_ids]
        score_values = [float(scores[event_id]) for event_id in event_ids]
        roc_auc = None
        if len(set(labels_binary)) == 2 and all(math.isfinite(score) for score in score_values):
            roc_auc = float(roc_auc_score(labels_binary, score_values))
        return DetectorEvaluation(
            detector=name,
            predicted_anomalies=len(predictions),
            predicted_event_ids=tuple(sorted(predictions)),
            metrics=EvaluationMetrics(
                precision=precision,
                recall=recall,
                f1_score=f1_score,
                accuracy=accuracy,
                roc_auc=roc_auc,
                confusion_matrix=ConfusionMatrix(
                    true_positive=true_positive,
                    false_positive=false_positive,
                    true_negative=true_negative,
                    false_negative=false_negative,
                ),
            ),
        )

    @staticmethod
    def _compare(
        event_ids: tuple[str, ...], isolation: set[str], statistical: set[str]
    ) -> DetectorComparison:
        all_ids = set(event_ids)
        both = isolation & statistical
        neither = all_ids - (isolation | statistical)
        agreement = len(both) + len(neither)
        return DetectorComparison(
            both_detected=tuple(sorted(both)),
            isolation_forest_only=tuple(sorted(isolation - statistical)),
            statistical_only=tuple(sorted(statistical - isolation)),
            neither_detected=tuple(sorted(neither)),
            agreement_rate=ModelEvaluator._safe_divide(agreement, len(event_ids)),
        )

    @staticmethod
    def _safe_divide(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator else 0.0
