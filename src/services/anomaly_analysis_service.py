
"""Run anomaly prediction on prepared logs."""

from dataclasses import dataclass

from src.anomaly_detection import AnomalyDetectionResult, PredictionService
from src.services.log_analysis_service import LogAnalysisResult, ServiceIssue


@dataclass(frozen=True, slots=True)
class AnomalyAnalysisResult:
    results: tuple[AnomalyDetectionResult, ...] = ()
    error: ServiceIssue | None = None

    @property
    def anomalies(self) -> tuple[AnomalyDetectionResult, ...]:
        return tuple(result for result in self.results if result.is_anomaly)


class AnomalyAnalysisService:
    def __init__(self, predictor: PredictionService | None = None) -> None:
        self.predictor = predictor if predictor is not None else PredictionService()

    def analyze(self, prepared: LogAnalysisResult) -> AnomalyAnalysisResult:
        if prepared.error is not None:
            return AnomalyAnalysisResult(error=prepared.error)
        if not prepared.features:
            return AnomalyAnalysisResult(error=ServiceIssue(
                "no_features", "Process valid logs before running anomaly detection."
            ))
        try:
            batch = self.predictor.predict(prepared.features)
            if batch.success:
                return AnomalyAnalysisResult(results=batch.results)
        except Exception:
            pass
        return AnomalyAnalysisResult(error=ServiceIssue(
            "prediction_failed", "Anomaly detection failed. Check the trained model and inputs."
        ))
