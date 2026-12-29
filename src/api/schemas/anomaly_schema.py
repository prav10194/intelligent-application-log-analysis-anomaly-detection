
"""Response contracts for anomaly detection."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class AnomalyItem(BaseModel):
    event_id: str
    timestamp: datetime
    score: float
    detectors: tuple[str, ...]
    reasons: tuple[str, ...]


class AnomalyResponse(BaseModel):
    id: UUID
    evaluated_records: int
    anomalies: list[AnomalyItem]
