"""Incremental processing for incoming log records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.ingestion.file_reader import FileReader, LogRecord
from src.ingestion.ingestion_validator import InvalidRecord

RecordHandler = Callable[[LogRecord], None]
InvalidRecordHandler = Callable[[InvalidRecord], None]


@dataclass(frozen=True, slots=True)
class StreamProcessingReport:
    """Summary of a completed streaming pass."""

    path: Path
    processed_records: int
    invalid_records: tuple[InvalidRecord, ...]


class LogStreamHandler:
    """Dispatch records incrementally while retaining only validation issues."""

    def __init__(self, reader: FileReader | None = None) -> None:
        self.reader = reader or FileReader()

    def process_file(
        self,
        file_path: str | Path,
        on_record: RecordHandler,
        *,
        on_invalid: InvalidRecordHandler | None = None,
    ) -> StreamProcessingReport:
        """Process one file line by line through ``on_record``."""

        if not callable(on_record):
            raise TypeError("on_record must be callable.")

        invalid_records: list[InvalidRecord] = []

        def report_invalid(issue: InvalidRecord) -> None:
            invalid_records.append(issue)
            if on_invalid is not None:
                on_invalid(issue)

        processed = 0
        resolved_path: Path | None = None
        for record in self.reader.iter_records(file_path, on_invalid=report_invalid):
            resolved_path = record.path
            on_record(record)
            processed += 1

        if resolved_path is None:
            resolved_path = Path(file_path).expanduser().resolve()

        return StreamProcessingReport(
            path=resolved_path,
            processed_records=processed,
            invalid_records=tuple(invalid_records),
        )
