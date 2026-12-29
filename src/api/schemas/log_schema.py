
"""Request and response contracts for log submissions."""

from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, StringConstraints


class LogSubmission(BaseModel):
    text: Annotated[str, StringConstraints(
        strict=True, strip_whitespace=True, min_length=1, max_length=200_000
    )]


class LogProcessingResponse(BaseModel):
    id: UUID
    processed_records: int
    feature_records: int
