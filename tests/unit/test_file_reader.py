"""Unit tests for safe file reading and input validation."""

from pathlib import Path

import pytest

from src.ingestion.file_reader import FileReader
from src.ingestion.ingestion_validator import (
    EmptyLogFileError,
    MissingLogFileError,
    UnreadableLogFileError,
    UnsupportedLogFileError,
)


def test_reads_valid_log_file(tmp_path: Path) -> None:
    log_file = tmp_path / "application.log"
    log_file.write_text("first event\nsecond event\n", encoding="utf-8")

    records = list(FileReader().iter_records(log_file))

    assert [record.text for record in records] == ["first event", "second event"]
    assert [record.line_number for record in records] == [1, 2]
    assert all(record.path == log_file.resolve() for record in records)


def test_missing_file_has_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "missing.log"

    with pytest.raises(MissingLogFileError, match="does not exist"):
        list(FileReader().iter_records(missing))


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.log"
    empty_file.touch()

    with pytest.raises(EmptyLogFileError, match="empty"):
        list(FileReader().iter_records(empty_file))


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    json_file = tmp_path / "events.json"
    json_file.write_text("{}", encoding="utf-8")

    with pytest.raises(UnsupportedLogFileError, match="Unsupported"):
        list(FileReader().iter_records(json_file))


def test_unreadable_file_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_file = tmp_path / "protected.log"
    log_file.write_text("secret event\n", encoding="utf-8")
    original_open = Path.open

    def denied_open(path: Path, *args: object, **kwargs: object):
        if path == log_file:
            raise PermissionError("permission denied for test")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied_open)

    with pytest.raises(UnreadableLogFileError, match="cannot be read"):
        list(FileReader().iter_records(log_file))


def test_invalid_records_are_reported_and_skipped(tmp_path: Path) -> None:
    log_file = tmp_path / "mixed.log"
    log_file.write_text("valid event\n   \nsecond valid event\n", encoding="utf-8")
    issues = []

    records = list(FileReader().iter_records(log_file, on_invalid=issues.append))

    assert [record.text for record in records] == ["valid event", "second valid event"]
    assert len(issues) == 1
    assert issues[0].line_number == 2
    assert "empty" in issues[0].reason.lower()


def test_invalid_utf8_is_reported_as_unreadable(tmp_path: Path) -> None:
    log_file = tmp_path / "invalid.log"
    log_file.write_bytes(b"valid\n\xff\xfe\n")

    with pytest.raises(UnreadableLogFileError, match="Unable to read"):
        list(FileReader().iter_records(log_file))
