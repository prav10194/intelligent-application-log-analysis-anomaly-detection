
"""Application-scoped services and result storage."""

from dataclasses import dataclass, field
from uuid import UUID

from fastapi import Request

from src.services.anomaly_analysis_service import AnomalyAnalysisResult, AnomalyAnalysisService
from src.services.log_analysis_service import LogAnalysisResult, LogAnalysisService


@dataclass
class ApiState:
    logs: LogAnalysisService = field(default_factory=LogAnalysisService)
    anomalies: AnomalyAnalysisService = field(default_factory=AnomalyAnalysisService)
    log_results: dict[UUID, LogAnalysisResult] = field(default_factory=dict)
    anomaly_results: dict[UUID, AnomalyAnalysisResult] = field(default_factory=dict)


def get_state(request: Request) -> ApiState:
    return request.app.state.analysis
