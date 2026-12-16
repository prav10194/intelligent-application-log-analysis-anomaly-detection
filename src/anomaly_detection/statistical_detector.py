"""Configurable statistical anomaly detection for structured log features."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean, pstdev

import yaml

from src.feature_extraction.feature_extractor import FeatureRecord


class StatisticalDetectorConfigError(ValueError):
    """Raised when statistical detection configuration is invalid."""


@dataclass(frozen=True, slots=True)
class StatisticalThresholds:
    """Threshold values controlling each statistical signal."""

    minimum_baseline_records: int = 10
    minimum_window_events: int = 3
    z_score_threshold: float = 2.5
    error_frequency_threshold: float = 0.60
    event_volume_threshold: int = 15
    severity_spike_threshold: int = 3
    critical_error_count_threshold: int = 2

    def __post_init__(self) -> None:
        if self.minimum_baseline_records <= 0:
            raise StatisticalDetectorConfigError("minimum_baseline_records must be positive.")
        if self.minimum_window_events <= 0:
            raise StatisticalDetectorConfigError("minimum_window_events must be positive.")
        if self.z_score_threshold <= 0:
            raise StatisticalDetectorConfigError("z_score_threshold must be positive.")
        if not 0 <= self.error_frequency_threshold <= 1:
            raise StatisticalDetectorConfigError(
                "error_frequency_threshold must be between 0 and 1."
            )
        if self.event_volume_threshold <= 0:
            raise StatisticalDetectorConfigError("event_volume_threshold must be positive.")
        if self.severity_spike_threshold <= 0:
            raise StatisticalDetectorConfigError("severity_spike_threshold must be positive.")
        if self.critical_error_count_threshold <= 0:
            raise StatisticalDetectorConfigError(
                "critical_error_count_threshold must be positive."
            )

    @classmethod
    def from_mapping(cls, config: Mapping[str, object]) -> StatisticalThresholds:
        """Create thresholds while rejecting unknown or incorrectly typed values."""

        allowed = set(cls.__dataclass_fields__)
        unknown = set(config).difference(allowed)
        if unknown:
            raise StatisticalDetectorConfigError(
                f"Unknown statistical detection settings: {', '.join(sorted(unknown))}."
            )
        try:
            return cls(**dict(config))  # type: ignore[arg-type]
        except TypeError as exc:
            raise StatisticalDetectorConfigError(
                f"Invalid statistical detection configuration: {exc}"
            ) from exc


@dataclass(frozen=True, slots=True)
class BaselineMetric:
    """Mean and population standard deviation for one feature."""

    mean: float
    standard_deviation: float

    def z_score(self, value: float) -> float:
        if self.standard_deviation == 0:
            return 0.0 if value == self.mean else math.inf
        return (value - self.mean) / self.standard_deviation


@dataclass(frozen=True, slots=True)
class StatisticalBaseline:
    """Reference statistics learned from normal historical feature records."""

    record_count: int
    error_frequency: BaselineMetric
    event_volume: BaselineMetric
    error_count: BaselineMetric
    severity_score: BaselineMetric


@dataclass(frozen=True, slots=True)
class StatisticalAnomalyResult:
    """Consistent anomaly result for one source event."""

    source_event: FeatureRecord
    reason: str
    signals: tuple[str, ...]
    score: float
    timestamp: datetime
    detector: str = "statistical"


class StatisticalDetector:
    """Detect abnormal frequencies, volumes, and severity spikes."""

    CONFIG_SECTION = "statistical_detection"

    def __init__(self, thresholds: StatisticalThresholds | None = None) -> None:
        self.thresholds = thresholds or StatisticalThresholds()
        self.baseline: StatisticalBaseline | None = None

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> StatisticalDetector:
        """Load ``statistical_detection`` thresholds from model configuration YAML."""

        path = Path(config_path)
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except OSError as exc:
            raise StatisticalDetectorConfigError(
                f"Unable to read model config {path}: {exc}"
            ) from exc
        except yaml.YAMLError as exc:
            raise StatisticalDetectorConfigError(
                f"Invalid YAML in model config {path}: {exc}"
            ) from exc

        if not isinstance(payload, Mapping):
            raise StatisticalDetectorConfigError("Model configuration root must be a mapping.")
        section = payload.get(cls.CONFIG_SECTION, {})
        if not isinstance(section, Mapping):
            raise StatisticalDetectorConfigError(
                f"'{cls.CONFIG_SECTION}' configuration must be a mapping."
            )
        return cls(StatisticalThresholds.from_mapping(section))

    def fit(self, records: Iterable[FeatureRecord]) -> StatisticalDetector:
        """Learn reference distributions from records considered normal."""

        rows = tuple(records)
        if len(rows) < self.thresholds.minimum_baseline_records:
            raise ValueError(
                "Statistical baseline requires at least "
                f"{self.thresholds.minimum_baseline_records} records; received {len(rows)}."
            )
        self.baseline = StatisticalBaseline(
            record_count=len(rows),
            error_frequency=self._metric(row.error_frequency_window for row in rows),
            event_volume=self._metric(float(row.event_count_window) for row in rows),
            error_count=self._metric(float(row.error_count_window) for row in rows),
            severity_score=self._metric(float(row.severity_score) for row in rows),
        )
        return self

    def detect(
        self,
        records: Iterable[FeatureRecord],
    ) -> tuple[StatisticalAnomalyResult, ...]:
        """Return one combined anomaly result for each event crossing any threshold."""

        results: list[StatisticalAnomalyResult] = []
        for record in records:
            signals: list[str] = []
            signal_scores: list[float] = []
            self._check_error_frequency(record, signals, signal_scores)
            self._check_event_volume(record, signals, signal_scores)
            self._check_severity_spike(record, signals, signal_scores)
            if signals:
                results.append(
                    StatisticalAnomalyResult(
                        source_event=record,
                        reason="; ".join(signals),
                        signals=tuple(signals),
                        score=max(signal_scores),
                        timestamp=record.timestamp,
                    )
                )
        return tuple(results)

    def _check_error_frequency(
        self,
        record: FeatureRecord,
        signals: list[str],
        scores: list[float],
    ) -> None:
        if record.event_count_window < self.thresholds.minimum_window_events:
            return
        absolute = record.error_frequency_window >= self.thresholds.error_frequency_threshold
        z_score = self._z_score("error_frequency", record.error_frequency_window)
        statistical = z_score >= self.thresholds.z_score_threshold
        if absolute or statistical:
            signals.append(
                "abnormal error frequency "
                f"({record.error_frequency_window:.3f}; z={self._format_z(z_score)})"
            )
            scores.append(
                max(
                    self._ratio_score(
                        record.error_frequency_window,
                        self.thresholds.error_frequency_threshold,
                    ),
                    self._z_score_strength(z_score),
                )
            )

    def _check_event_volume(
        self,
        record: FeatureRecord,
        signals: list[str],
        scores: list[float],
    ) -> None:
        absolute = record.event_count_window >= self.thresholds.event_volume_threshold
        z_score = self._z_score("event_volume", float(record.event_count_window))
        statistical = z_score >= self.thresholds.z_score_threshold
        if absolute or statistical:
            signals.append(
                "unusual event volume "
                f"({record.event_count_window} events; z={self._format_z(z_score)})"
            )
            scores.append(
                max(
                    self._ratio_score(
                        record.event_count_window,
                        self.thresholds.event_volume_threshold,
                    ),
                    self._z_score_strength(z_score),
                )
            )

    def _check_severity_spike(
        self,
        record: FeatureRecord,
        signals: list[str],
        scores: list[float],
    ) -> None:
        error_spike = record.error_count_window >= self.thresholds.severity_spike_threshold
        critical_spike = bool(
            record.severity_critical
            and record.error_count_window >= self.thresholds.critical_error_count_threshold
        )
        count_z = self._z_score("error_count", float(record.error_count_window))
        severity_z = self._z_score("severity_score", float(record.severity_score))
        statistical = max(count_z, severity_z) >= self.thresholds.z_score_threshold
        if error_spike or critical_spike or statistical:
            signals.append(
                "unexpected severity spike "
                f"({record.error_count_window} errors, severity={record.severity_score}; "
                f"z={self._format_z(max(count_z, severity_z))})"
            )
            scores.append(
                max(
                    self._ratio_score(
                        record.error_count_window,
                        self.thresholds.severity_spike_threshold,
                    ),
                    self._z_score_strength(max(count_z, severity_z)),
                )
            )

    def _z_score(self, metric: str, value: float) -> float:
        if self.baseline is None:
            return 0.0
        baseline_metric = getattr(self.baseline, metric)
        return max(0.0, baseline_metric.z_score(value))

    def _z_score_strength(self, z_score: float) -> float:
        if z_score < self.thresholds.z_score_threshold:
            return 0.0
        if math.isinf(z_score):
            return 1.0
        return min(1.0, z_score / (self.thresholds.z_score_threshold * 2))

    @staticmethod
    def _ratio_score(value: float, threshold: float) -> float:
        if threshold <= 0 or value < threshold:
            return 0.0
        return min(1.0, value / threshold)

    @staticmethod
    def _format_z(value: float) -> str:
        return "inf" if math.isinf(value) else f"{value:.2f}"

    @staticmethod
    def _metric(values: Iterable[float]) -> BaselineMetric:
        samples = tuple(float(value) for value in values)
        return BaselineMetric(mean=fmean(samples), standard_deviation=pstdev(samples))
