
"""Integration tests for the FastAPI application."""

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from src.anomaly_detection import AnomalyDetectionResult, DetectionStatus
from src.api.app import create_app
from src.services.anomaly_analysis_service import AnomalyAnalysisResult
from src.services.log_analysis_service import LogAnalysisResult, ServiceIssue

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample" / "application.log"


def test_submit_retrieve_and_analyze(monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app()
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    response = client.post("/logs", json={"text": SAMPLE.read_text(encoding="utf-8")})
    assert response.status_code == 201
    body = response.json()
    job_id = body["id"]
    assert body["processed_records"] == body["feature_records"] == 20
    assert client.get(f"/logs/{job_id}").json() == body
    assert client.get(f"/anomalies/{job_id}").status_code == 404

    def detect(logs: LogAnalysisResult) -> AnomalyAnalysisResult:
        row = logs.features[0]
        return AnomalyAnalysisResult((AnomalyDetectionResult(
            row.event_id, row.timestamp, DetectionStatus.ANOMALOUS, True, 0.8,
            ("statistical",), ("unusual volume",), row,
        ),))

    monkeypatch.setattr(app.state.analysis.anomalies, "analyze", detect)
    detected = client.post(f"/anomalies/{job_id}")
    assert detected.status_code == 200
    assert detected.json()["anomalies"][0]["reasons"] == ["unusual volume"]
    assert client.get(f"/anomalies/{job_id}").json() == detected.json()


def test_invalid_and_missing_data() -> None:
    client = TestClient(create_app())
    for payload in ({}, {"text": 42}, {"text": " "}, {"text": "invalid log"}):
        assert client.post("/logs", json=payload).status_code == 422
    assert client.get("/logs/not-a-uuid").status_code == 422
    missing = uuid4()
    assert client.get(f"/logs/{missing}").status_code == 404
    assert client.post(f"/anomalies/{missing}").status_code == 404


def test_service_failures_are_sanitized(monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app()
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/logs", json={"text": SAMPLE.read_text(encoding="utf-8")})
    job_id = response.json()["id"]
    monkeypatch.setattr(app.state.analysis.anomalies, "analyze", lambda logs: (
        AnomalyAnalysisResult(error=ServiceIssue("prediction_failed", "private model path"))
    ))
    failed = client.post(f"/anomalies/{job_id}")
    assert failed.status_code == 503
    assert "private" not in failed.text

    def fail(text: str) -> None:
        raise RuntimeError("private storage path")

    monkeypatch.setattr(app.state.analysis.logs, "analyze_text", fail)
    failed = client.post("/logs", json={"text": "test"})
    assert failed.status_code == 500
    assert "private" not in failed.text
