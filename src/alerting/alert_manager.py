
"""Create, persist and notify on incoming anomaly alerts."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from src.alerting.alert_formatter import AlertFormatter, FormattedAlert
from src.alerting.notification_service import NotificationService
from src.alerting.severity_classifier import AlertSeverity, _load_alert_config
from src.anomaly_detection.anomaly_detector import AnomalyDetectionResult


@dataclass(frozen=True, slots=True)
class AlertOutcome:
    status: str
    alert: FormattedAlert | None = None
    notifications: dict[str, str | None] = field(default_factory=dict)
    storage_error: str | None = None


class AlertManager:
    """Suppress repeated notifications by event ID within one manager instance."""

    def __init__(
        self,
        formatter: AlertFormatter,
        notifier: NotificationService,
        *,
        log_path: str | Path | None = "logs/alerts/alerts.log",
        deduplication_window_seconds: float = 600,
        minimum_severity: AlertSeverity = AlertSeverity.LOW,
        enabled: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(deduplication_window_seconds) or deduplication_window_seconds < 0:
            raise ValueError("Deduplication window must be finite and nonnegative.")
        self.formatter = formatter
        self.notifier = notifier
        self.log_path = Path(log_path) if log_path is not None else None
        self.window = deduplication_window_seconds
        self.minimum_severity = minimum_severity
        self.enabled = enabled
        self.clock = clock
        self._recent: dict[str, float] = {}
        self._lock = Lock()

    @classmethod
    def from_yaml(cls, path: str | Path) -> AlertManager:
        config = _load_alert_config(path)
        alerts = config.get("alerts", {})
        channels = config.get("channels", {})
        log = channels.get("log", {})
        email = channels.get("email", {})
        minimum = alerts.get("minimum_severity", "low")
        minimum = {"warning": "medium", "info": "low"}.get(minimum, minimum)
        log_path = log.get("path", "logs/alerts/alerts.log")
        return cls(
            AlertFormatter.from_yaml(path),
            NotificationService(
                console=channels.get("console", {}).get("enabled", True),
                email=email if email.get("enabled", False) else None,
            ),
            log_path=log_path if log.get("enabled", True) else None,
            deduplication_window_seconds=alerts.get("deduplication_window_seconds", 600),
            minimum_severity=AlertSeverity(minimum),
            enabled=alerts.get("enabled", True),
        )

    def process(self, result: AnomalyDetectionResult) -> AlertOutcome:
        if not self.enabled or not result.is_anomaly:
            return AlertOutcome("ignored")
        alert = self.formatter.format(result)
        levels = tuple(AlertSeverity)
        if levels.index(alert.severity) < levels.index(self.minimum_severity):
            return AlertOutcome("ignored")

        with self._lock:
            now = self.clock()
            self._recent = {
                key: expires for key, expires in self._recent.items() if expires > now
            }
            if alert.event_id in self._recent:
                return AlertOutcome("duplicate", alert)
            try:
                if self.log_path is not None:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.log_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(alert.to_dict()) + "\n")
            except OSError as exc:
                return AlertOutcome("storage_failed", alert, storage_error=str(exc))
            self._recent[alert.event_id] = now + self.window
        return AlertOutcome("created", alert, self.notifier.notify(alert))
