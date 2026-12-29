
"""Build application summaries from completed service results."""

from collections import Counter
from dataclasses import dataclass

from src.alerting import AlertSeverity, SeverityClassifier
from src.preprocessing.log_parser import Severity
from src.services.anomaly_analysis_service import AnomalyAnalysisResult
from src.services.log_analysis_service import LogAnalysisResult, ServiceIssue


@dataclass(frozen=True, slots=True)
class AnalysisSummary:
    processed_logs: int
    evaluated_logs: int
    detected_anomalies: int
    log_severity_counts: dict[str, int]
    anomaly_severity_counts: dict[str, int]
    errors: tuple[ServiceIssue, ...]


class ReportingService:
    def __init__(self, classifier: SeverityClassifier | None = None) -> None:
        self.classifier = classifier if classifier is not None else SeverityClassifier()

    def summarize(
        self, logs: LogAnalysisResult, detection: AnomalyAnalysisResult
    ) -> AnalysisSummary:
        log_counts = Counter(record.severity.value for record in logs.records)
        anomalies = detection.anomalies
        alert_counts = Counter(self.classifier.classify(result).value for result in anomalies)
        errors = tuple(dict.fromkeys(
            issue for issue in (logs.error, detection.error) if issue is not None
        ))
        return AnalysisSummary(
            len(logs.records),
            len(detection.results),
            len(anomalies),
            {level.value: log_counts[level.value] for level in Severity},
            {level.value: alert_counts[level.value] for level in AlertSeverity},
            errors,
        )
