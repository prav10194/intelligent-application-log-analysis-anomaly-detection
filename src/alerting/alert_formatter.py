
"""Readable structured formatting for anomaly alerts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path

from src.alerting.severity_classifier import (
    AlertConfigurationError,
    AlertSeverity,
    SeverityClassifier,
    _load_alert_config,
)
from src.anomaly_detection.anomaly_detector import AnomalyDetectionResult


@dataclass(frozen=True, slots=True)
class AlertFormattingOptions:
    timestamp_format: str = "%Y-%m-%dT%H:%M:%SZ"
    score_precision: int = 3
    include_event_id: bool = True
    include_detectors: bool = True
    template: str = (
        "[{severity}] {timestamp} | component={component} | score={score} | "
        "reason={reason}{details}"
    )

    def __post_init__(self) -> None:
        if not self.timestamp_format:
            raise AlertConfigurationError("timestamp_format cannot be empty.")
        if isinstance(self.score_precision, bool) or not 0 <= self.score_precision <= 10:
            raise AlertConfigurationError("score_precision must be between 0 and 10.")
        if not isinstance(self.include_event_id, bool) or not isinstance(
            self.include_detectors, bool
        ):
            raise AlertConfigurationError("Alert include options must be true or false.")
        required = {"timestamp", "component", "reason", "severity", "score", "details"}
        missing = {field for field in required if f"{{{field}}}" not in self.template}
        if missing:
            raise AlertConfigurationError(
                f"Alert template is missing placeholders: {', '.join(sorted(missing))}."
            )


@dataclass(frozen=True, slots=True)
class FormattedAlert:
    event_id: str
    timestamp: str
    component: str
    reason: str
    severity: AlertSeverity
    detection_score: float
    detectors: tuple[str, ...]
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "component": self.component,
            "reason": self.reason,
            "severity": self.severity.value,
            "detection_score": self.detection_score,
            "detectors": list(self.detectors),
            "message": self.message,
        }


class AlertFormatter:
    """Classify and format one anomaly result as a structured alert."""

    def __init__(
        self,
        classifier: SeverityClassifier | None = None,
        options: AlertFormattingOptions | None = None,
    ) -> None:
        self.classifier = classifier or SeverityClassifier()
        self.options = options or AlertFormattingOptions()

    @classmethod
    def from_yaml(cls, path: str | Path) -> AlertFormatter:
        payload = _load_alert_config(path)
        section = payload.get("formatting", {})
        if not isinstance(section, Mapping):
            raise AlertConfigurationError("Alert 'formatting' configuration must be a mapping.")
        allowed = set(AlertFormattingOptions.__dataclass_fields__)
        unknown = set(section) - allowed
        if unknown:
            raise AlertConfigurationError(
                f"Unknown formatting settings: {', '.join(sorted(unknown))}."
            )
        try:
            options = AlertFormattingOptions(**dict(section))
        except TypeError as exc:
            raise AlertConfigurationError(str(exc)) from exc
        return cls(SeverityClassifier.from_yaml(path), options)

    def format(self, result: AnomalyDetectionResult) -> FormattedAlert:
        if not isinstance(result, AnomalyDetectionResult):
            raise TypeError("result must be an AnomalyDetectionResult.")
        severity = self.classifier.classify(result)
        timestamp = result.timestamp.astimezone(UTC).strftime(self.options.timestamp_format)
        reason = "; ".join(result.reasons) or "No anomaly reason provided."
        details: list[str] = []
        if self.options.include_event_id:
            details.append(f"event_id={result.event_id}")
        if self.options.include_detectors:
            details.append(f"detectors={','.join(result.detectors) or 'none'}")
        detail_text = f" | {' | '.join(details)}" if details else ""
        score = round(float(result.score), self.options.score_precision)
        message = self.options.template.format(
            severity=severity.value.upper(),
            timestamp=timestamp,
            component=result.source_event.component,
            score=f"{score:.{self.options.score_precision}f}",
            reason=reason,
            details=detail_text,
        )
        return FormattedAlert(
            event_id=result.event_id,
            timestamp=timestamp,
            component=result.source_event.component,
            reason=reason,
            severity=severity,
            detection_score=score,
            detectors=result.detectors,
            message=message,
        )
