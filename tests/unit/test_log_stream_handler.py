"""Unit tests for incremental stream processing."""

from pathlib import Path

from src.ingestion.log_stream_handler import LogStreamHandler


def test_processes_records_incrementally_and_reports_invalid_lines(tmp_path: Path) -> None:
    log_file = tmp_path / "stream.log"
    log_file.write_text("event one\n\nevent two\n", encoding="utf-8")
    received = []
    invalid = []

    report = LogStreamHandler().process_file(
        log_file,
        received.append,
        on_invalid=invalid.append,
    )

    assert [record.text for record in received] == ["event one", "event two"]
    assert report.processed_records == 2
    assert report.invalid_records == tuple(invalid)
    assert invalid[0].line_number == 2


def test_callback_runs_before_next_record_is_read(tmp_path: Path) -> None:
    log_file = tmp_path / "ordered.log"
    log_file.write_text("one\ntwo\nthree\n", encoding="utf-8")
    observed = []

    LogStreamHandler().process_file(log_file, lambda record: observed.append(record.line_number))

    assert observed == [1, 2, 3]
