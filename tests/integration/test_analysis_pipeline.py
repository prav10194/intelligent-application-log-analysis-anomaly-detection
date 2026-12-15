"""Integration tests for the complete sample raw-to-processed flow."""

import csv
import json
from pathlib import Path

import pytest

from scripts.process_sample_logs import process_sample_logs
from src.storage import OutputExistsError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIRECTORY = PROJECT_ROOT / "data" / "sample"


def test_complete_sample_raw_to_processed_flow(tmp_path: Path) -> None:
    processed_directory = tmp_path / "processed"

    report = process_sample_logs(
        input_directory=SAMPLE_DIRECTORY,
        processed_directory=processed_directory,
        output_formats=("json", "csv"),
        run_id="integration-001",
    )

    assert report.discovered_files == 3
    assert report.ingested_records == 60
    assert report.parsed_records == 60
    assert report.cleaned_records == 60
    assert report.feature_records == 60
    assert "message_length" in report.feature_columns
    assert "component=__unknown__" in report.feature_columns
    assert report.parse_issues == ()
    assert report.rejected_records == ()
    assert len(report.outputs) == 6

    paths = {result.path for result in report.outputs}
    assert paths == {
        (processed_directory / "parsed_logs/sample-logs_parsed_integration-001.json").resolve(),
        (processed_directory / "parsed_logs/sample-logs_parsed_integration-001.csv").resolve(),
        (processed_directory / "cleaned_logs/sample-logs_cleaned_integration-001.json").resolve(),
        (processed_directory / "cleaned_logs/sample-logs_cleaned_integration-001.csv").resolve(),
        (processed_directory / "feature_data/sample-logs_features_integration-001.json").resolve(),
        (processed_directory / "feature_data/sample-logs_features_integration-001.csv").resolve(),
    }
    assert all(path.exists() for path in paths)

    cleaned_json = processed_directory / "cleaned_logs/sample-logs_cleaned_integration-001.json"
    payload = json.loads(cleaned_json.read_text(encoding="utf-8"))
    assert len(payload) == 60
    assert {record["event_id"] for record in payload} >= {"app-001", "srv-001", "err-001"}

    cleaned_csv = processed_directory / "cleaned_logs/sample-logs_cleaned_integration-001.csv"
    with cleaned_csv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 60
    assert rows[0]["timestamp"].endswith("Z")

    feature_json = processed_directory / "feature_data/sample-logs_features_integration-001.json"
    feature_payload = json.loads(feature_json.read_text(encoding="utf-8"))
    assert len(feature_payload) == 60
    assert set(feature_payload[0]) == {"event_id", *report.feature_columns}
    assert all(
        isinstance(value, (int, float))
        for key, value in feature_payload[0].items()
        if key != "event_id"
    )


def test_pipeline_prevents_reusing_the_same_run_identifier(tmp_path: Path) -> None:
    options = {
        "input_directory": SAMPLE_DIRECTORY,
        "processed_directory": tmp_path / "processed",
        "output_formats": ("json",),
        "run_id": "fixed-run",
    }
    process_sample_logs(**options)

    with pytest.raises(OutputExistsError, match="already exists"):
        process_sample_logs(**options)


def test_pipeline_reports_missing_input_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No valid sample log files"):
        process_sample_logs(
            input_directory=tmp_path / "missing",
            processed_directory=tmp_path / "processed",
            output_formats=("json",),
            run_id="missing-input",
        )
