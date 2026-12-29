
"""Submit sample logs and retrieve processing results."""

from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import ApiState, get_state
from src.api.schemas.log_schema import LogProcessingResponse, LogSubmission
from src.services.log_analysis_service import LogAnalysisResult

router = APIRouter(prefix="/logs", tags=["logs"])
State = Annotated[ApiState, Depends(get_state)]


def _response(job_id: UUID, result: LogAnalysisResult) -> LogProcessingResponse:
    return LogProcessingResponse(
        id=job_id, processed_records=len(result.records), feature_records=len(result.features)
    )


@router.post("", status_code=201)
def submit_logs(payload: LogSubmission, state: State) -> LogProcessingResponse:
    result = state.logs.analyze_text(payload.text)
    if result.error is not None:
        if result.error.code == "no_valid_logs":
            raise HTTPException(422, "No valid log records were found.")
        raise HTTPException(500, "Log processing failed.")
    job_id = uuid4()
    state.log_results[job_id] = result
    return _response(job_id, result)


@router.get("/{job_id}")
def get_logs(job_id: UUID, state: State) -> LogProcessingResponse:
    result = state.log_results.get(job_id)
    if result is None:
        raise HTTPException(404, "Log processing result not found.")
    return _response(job_id, result)
