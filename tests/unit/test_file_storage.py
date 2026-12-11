"""Unit tests for processed record storage."""

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.preprocessing.log_parser import ParsedLogRecord, Severity
from src.storage.file_storage import (
    EmptyDatasetError,
    FileStorage,
    OutputExistsError,
    StorageWriteError,
    UnsupportedStorageFormatError,
)


def sample_record() -> ParsedLogRecord:
    return ParsedLogRecord(
        timestamp=datetime(2026, 11, 15, 9, 0, 0, 112000, tzinfo=UTC),
        severity=Severity.INFO,
        component="auth-service",
        event_id="app-001",
        message="User login succeeded",
        attributes={"user_id": "1842"},
        raw_record="raw",
        source_path=Path("data/sample/application.log"),
        line_number=1,
    )


def test_saves_json_with_consistent_filename(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path)

    result = storage.save(
        [sample_record()],
        dataset_name="Sample Logs",
        stage="Cleaned",
        output_format="json",
        run_id="RUN 001",
    )

    assert result.path.name == "sample-logs_cleaned_run-001.json"
    assert result.record_count == 1
    payload = json.loads(result.path.read_text(encoding="utf-8"))
    assert payload[0]["event_id"] == "app-001"
    assert payload[0]["severity"] == "INFO"
    assert payload[0]["attributes"] == {"user_id": "1842"}


def test_saves_csv_and_serializes_nested_attributes(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path)

    result = storage.save(
        [sample_record()],
        dataset_name="sample-logs",
        stage="parsed",
        output_format="csv",
        run_id="run-001",
    )

    with result.path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["event_id"] == "app-001"
    assert json.loads(rows[0]["attributes"]) == {"user_id": "1842"}


def test_prevents_accidental_overwrite(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path)
    options = {
        "dataset_name": "sample",
        "stage": "cleaned",
        "output_format": "json",
        "run_id": "fixed",
    }
    storage.save([sample_record()], **options)

    with pytest.raises(OutputExistsError, match="already exists"):
        storage.save([sample_record()], **options)


def test_allows_explicit_overwrite(tmp_path: Path) -> None:
    storage = FileStorage(tmp_path, overwrite=True)
    options = {
        "dataset_name": "sample",
        "stage": "cleaned",
        "output_format": "json",
        "run_id": "fixed",
    }

    first = storage.save([sample_record()], **options)
    second = storage.save([sample_record(), sample_record()], **options)

    assert first.path == second.path
    assert len(json.loads(second.path.read_text(encoding="utf-8"))) == 2


def test_rejects_empty_dataset(tmp_path: Path) -> None:
    with pytest.raises(EmptyDatasetError, match="empty"):
        FileStorage(tmp_path).save(
            [],
            dataset_name="sample",
            stage="cleaned",
            output_format="json",
            run_id="fixed",
        )


def test_rejects_unsupported_format(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedStorageFormatError, match="Unsupported"):
        FileStorage(tmp_path).save(
            [sample_record()],
            dataset_name="sample",
            stage="cleaned",
            output_format="parquet",
            run_id="fixed",
        )


def test_reports_file_writing_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output_directory = tmp_path / "outputs"
    original_open = Path.open

    def denied_open(path: Path, *args: object, **kwargs: object):
        if path.parent == output_directory:
            raise PermissionError("simulated permission failure")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied_open)

    with pytest.raises(StorageWriteError, match="Failed to write"):
        FileStorage(output_directory).save(
            [sample_record()],
            dataset_name="sample",
            stage="cleaned",
            output_format="json",
            run_id="fixed",
        )
