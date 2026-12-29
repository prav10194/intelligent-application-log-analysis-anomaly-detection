
"""Run detection on submitted logs and retrieve anomaly results."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import ApiState, get_state
from src.api.schemas.anomaly_schema import AnomalyItem, AnomalyResponse
from src.services.anomaly_analysis_service import AnomalyAnalysisResult

router = APIRouter(prefix="/anomalies", tags=["anomalies"])
State = Annotated[ApiState, Depends(get_state)]


def _response(job_id: UUID, result: AnomalyAnalysisResult) -> AnomalyResponse:
    return AnomalyResponse(
        id=job_id,
        evaluated_records=len(result.results),
        anomalies=[AnomalyItem.model_validate(item, from_attributes=True)
                   for item in result.anomalies],
    )


@router.post("/{job_id}")
def run_detection(job_id: UUID, state: State) -> AnomalyResponse:
    logs = state.log_results.get(job_id)
    if logs is None:
        raise HTTPException(404, "Log processing result not found.")
    result = state.anomalies.analyze(logs)
    if result.error is not None:
        raise HTTPException(503, "Anomaly detection is unavailable.")
    state.anomaly_results[job_id] = result
    return _response(job_id, result)


@router.get("/{job_id}")
def get_detection(job_id: UUID, state: State) -> AnomalyResponse:
    result = state.anomaly_results.get(job_id)
    if result is None:
        raise HTTPException(404, "Anomaly result not found.")
    return _response(job_id, result)
