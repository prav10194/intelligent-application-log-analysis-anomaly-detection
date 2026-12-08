"""Safe, memory-efficient reading of supported text log files."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from src.ingestion.ingestion_validator import (
    IngestionValidator,
    InvalidRecord,
    UnreadableLogFileError,
)


@dataclass(frozen=True, slots=True)
class LogRecord:
    """A valid log record with source information."""

    path: Path
    line_number: int
    text: str


InvalidRecordCallback = Callable[[InvalidRecord], None]


class FileReader:
    """Read validated text logs one record at a time."""

    def __init__(
        self,
        *,
        encoding: str = "utf-8",
        supported_extensions: tuple[str, ...] = (".log", ".txt"),
        validator: IngestionValidator | None = None,
    ) -> None:
        if not encoding:
            raise ValueError("encoding cannot be empty.")
        self.encoding = encoding
        self.validator = validator or IngestionValidator(supported_extensions)

    def iter_records(
        self,
        file_path: str | Path,
        *,
        on_invalid: InvalidRecordCallback | None = None,
    ) -> Iterator[LogRecord]:
        """Yield valid records without loading the full file into memory."""

        path = self.validator.validate_file(file_path)
        try:
            with path.open("r", encoding=self.encoding, errors="strict", newline=None) as stream:
                for line_number, raw_line in enumerate(stream, start=1):
                    text = raw_line.rstrip("\r\n")
                    reason = self.validator.invalid_record_reason(text)
                    if reason is not None:
                        if on_invalid is not None:
                            on_invalid(
                                InvalidRecord(
                                    path=path,
                                    line_number=line_number,
                                    reason=reason,
                                    raw_record=text,
                                )
                            )
                        continue
                    yield LogRecord(path=path, line_number=line_number, text=text)
        except (OSError, PermissionError, UnicodeError) as exc:
            raise UnreadableLogFileError(
                f"Unable to read log file '{path}' using {self.encoding}: {exc}"
            ) from exc

    def read_lines(self, file_path: str | Path) -> list[str]:
        """Read a small log file into a list; prefer ``iter_records`` for large files."""

        return [record.text for record in self.iter_records(file_path)]
