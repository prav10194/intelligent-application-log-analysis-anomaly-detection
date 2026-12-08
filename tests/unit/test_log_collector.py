"""Unit tests for configured file collection."""

from pathlib import Path

from src.ingestion.log_collector import LogCollector


def test_collects_supported_files_recursively(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    first = tmp_path / "application.log"
    second = nested / "server.txt"
    ignored = nested / "payload.json"
    first.write_text("event one\n", encoding="utf-8")
    second.write_text("event two\n", encoding="utf-8")
    ignored.write_text("{}", encoding="utf-8")

    result = LogCollector([tmp_path]).collect()

    assert result.files == tuple(sorted((first.resolve(), second.resolve()), key=str))
    assert result.issues == ()


def test_reports_missing_input_directory(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"

    result = LogCollector([missing]).collect()

    assert result.files == ()
    assert len(result.issues) == 1
    assert "does not exist" in result.issues[0].reason


def test_reports_empty_candidate_file(tmp_path: Path) -> None:
    (tmp_path / "empty.log").touch()

    result = LogCollector([tmp_path]).collect()

    assert result.files == ()
    assert len(result.issues) == 1
    assert "empty" in result.issues[0].reason.lower()


def test_builds_collector_from_configured_paths(tmp_path: Path) -> None:
    input_directory = tmp_path / "incoming"
    input_directory.mkdir()
    log_file = input_directory / "events.log"
    log_file.write_text("event\n", encoding="utf-8")
    config = {
        "ingestion": {
            "input_paths": ["incoming"],
            "supported_extensions": [".log"],
            "recursive": False,
        }
    }

    result = LogCollector.from_config(config, project_root=tmp_path).collect()

    assert result.files == (log_file.resolve(),)
    assert result.issues == ()
