
"""Configurable alert severity classification for anomaly results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import yaml

from src.anomaly_detection.anomaly_detector import AnomalyDetectionResult


class AlertConfigurationError(ValueError):
    """Raised when alert severity or formatting configuration is invalid."""


class AlertSeverity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


_SEVERITY_RANK = {
    AlertSeverity.LOW: 0,
    AlertSeverity.MEDIUM: 1,
    AlertSeverity.HIGH: 2,
    AlertSeverity.CRITICAL: 3,
}


@dataclass(frozen=True, slots=True)
class SeveritySettings:
    low_threshold: float = 0.0
    medium_threshold: float = 0.5
    high_threshold: float = 0.7
    critical_threshold: float = 0.9
    event_severity_floor: Mapping[str, AlertSeverity] = field(default_factory=dict)
    reason_keywords: Mapping[AlertSeverity, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        thresholds = (
            self.low_threshold,
            self.medium_threshold,
            self.high_threshold,
            self.critical_threshold,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in thresholds
        ):
            raise AlertConfigurationError("Severity thresholds must be numeric.")
        increasing = (
            0
            <= self.low_threshold
            < self.medium_threshold
            < self.high_threshold
            < self.critical_threshold
            <= 1
        )
        if not increasing:
            raise AlertConfigurationError(
                "Severity thresholds must increase from low to critical within [0, 1]."
            )


class SeverityClassifier:
    """Assign the strongest severity implied by score, event, or reason."""

    def __init__(self, settings: SeveritySettings | None = None) -> None:
        self.settings = settings or SeveritySettings()

    @classmethod
    def from_yaml(cls, path: str | Path) -> SeverityClassifier:
        payload = _load_alert_config(path)
        section = payload.get("severity")
        if not isinstance(section, Mapping):
            raise AlertConfigurationError("Alert config must contain a 'severity' mapping.")
        allowed = {
            "low_threshold",
            "medium_threshold",
            "high_threshold",
            "critical_threshold",
            "event_severity_floor",
            "reason_keywords",
        }
        unknown = set(section) - allowed
        if unknown:
            raise AlertConfigurationError(
                f"Unknown severity settings: {', '.join(sorted(unknown))}."
            )
        event_floors = cls._parse_event_floors(section.get("event_severity_floor", {}))
        reason_keywords = cls._parse_reason_keywords(section.get("reason_keywords", {}))
        nested = {"event_severity_floor", "reason_keywords"}
        scalar = {key: section[key] for key in allowed - nested if key in section}
        try:
            settings = SeveritySettings(
                **scalar,
                event_severity_floor=event_floors,
                reason_keywords=reason_keywords,
            )
        except TypeError as exc:
            raise AlertConfigurationError(str(exc)) from exc
        return cls(settings)

    def classify(self, result: AnomalyDetectionResult) -> AlertSeverity:
        if not isinstance(result, AnomalyDetectionResult):
            raise TypeError("result must be an AnomalyDetectionResult.")
        candidates = [self._from_score(result.score)]
        event_level = self._event_severity(result)
        floor = self.settings.event_severity_floor.get(event_level)
        if floor is not None:
            candidates.append(floor)
        reason_text = " ".join(result.reasons).casefold()
        for severity, keywords in self.settings.reason_keywords.items():
            if any(keyword.casefold() in reason_text for keyword in keywords):
                candidates.append(severity)
        return max(candidates, key=_SEVERITY_RANK.__getitem__)

    def _from_score(self, score: float) -> AlertSeverity:
        if score >= self.settings.critical_threshold:
            return AlertSeverity.CRITICAL
        if score >= self.settings.high_threshold:
            return AlertSeverity.HIGH
        if score >= self.settings.medium_threshold:
            return AlertSeverity.MEDIUM
        return AlertSeverity.LOW

    @staticmethod
    def _event_severity(result: AnomalyDetectionResult) -> str:
        event = result.source_event
        if event.severity_critical:
            return "CRITICAL"
        if event.severity_error:
            return "ERROR"
        if event.severity_warning:
            return "WARNING"
        if event.severity_info:
            return "INFO"
        return "DEBUG"

    @staticmethod
    def _parse_event_floors(value: object) -> dict[str, AlertSeverity]:
        if not isinstance(value, Mapping):
            raise AlertConfigurationError("event_severity_floor must be a mapping.")
        parsed: dict[str, AlertSeverity] = {}
        for event_severity, alert_severity in value.items():
            if not isinstance(event_severity, str) or not isinstance(alert_severity, str):
                raise AlertConfigurationError("Event severity floors must map strings to strings.")
            try:
                parsed[event_severity.upper()] = AlertSeverity(alert_severity.lower())
            except ValueError as exc:
                raise AlertConfigurationError(
                    f"Unknown alert severity floor: {alert_severity}."
                ) from exc
        return parsed

    @staticmethod
    def _parse_reason_keywords(value: object) -> dict[AlertSeverity, tuple[str, ...]]:
        if not isinstance(value, Mapping):
            raise AlertConfigurationError("reason_keywords must be a mapping.")
        parsed: dict[AlertSeverity, tuple[str, ...]] = {}
        for severity, keywords in value.items():
            try:
                level = AlertSeverity(str(severity).lower())
            except ValueError as exc:
                raise AlertConfigurationError(f"Unknown reason severity: {severity}.") from exc
            if not isinstance(keywords, list) or not all(
                isinstance(keyword, str) and keyword.strip() for keyword in keywords
            ):
                raise AlertConfigurationError("Reason keywords must be non-empty string lists.")
            parsed[level] = tuple(keyword.strip() for keyword in keywords)
        return parsed


def _load_alert_config(path: str | Path) -> Mapping[str, object]:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise AlertConfigurationError(
            f"Unable to load alert configuration from {config_path}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise AlertConfigurationError("Alert configuration root must be a mapping.")
    return payload
