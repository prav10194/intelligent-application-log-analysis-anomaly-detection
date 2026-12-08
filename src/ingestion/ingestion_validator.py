"""Validation primitives for log ingestion inputs and records."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


class IngestionError(Exception):
    """Base exception for expected ingestion failures."""


class MissingLogFileError(IngestionError):
    """Raised when an input path does not exist."""


class UnsupportedLogFileError(IngestionError):
    """Raised when a file extension is not supported."""


class EmptyLogFileError(IngestionError):
    """Raised when an input file contains no bytes."""


class UnreadableLogFileError(IngestionError):
    """Raised when an input path cannot be read safely."""


@dataclass(frozen=True, slots=True)
class InvalidRecord:
    """Description of a record rejected during streaming ingestion."""

    path: Path
    line_number: int
    reason: str
    raw_record: str


class IngestionValidator:
    """Validate files and individual text records before ingestion."""

    def __init__(
        self,
        supported_extensions: Iterable[str] = (".log", ".txt"),
        *,
        max_record_length: int | None = 1_000_000,
    ) -> None:
        extensions = {
            extension.lower() if extension.startswith(".") else f".{extension.lower()}"
            for extension in supported_extensions
        }
        if not extensions:
            raise ValueError("At least one supported extension must be configured.")
        if max_record_length is not None and max_record_length <= 0:
            raise ValueError("max_record_length must be positive or None.")

        self.supported_extensions = frozenset(extensions)
        self.max_record_length = max_record_length

    def validate_file(self, file_path: str | Path) -> Path:
        """Return a resolved file path or raise a clear ingestion exception."""

        path = Path(file_path).expanduser()
        display_path = str(path)

        if not path.exists():
            raise MissingLogFileError(f"Log file does not exist: {display_path}")
        if not path.is_file():
            raise UnreadableLogFileError(f"Log input is not a regular file: {display_path}")
        if path.suffix.lower() not in self.supported_extensions:
            supported = ", ".join(sorted(self.supported_extensions))
            raise UnsupportedLogFileError(
                f"Unsupported log file extension '{path.suffix or '<none>'}' for {display_path}. "
                f"Supported extensions: {supported}"
            )

        try:
            if path.stat().st_size == 0:
                raise EmptyLogFileError(f"Log file is empty: {display_path}")
            with path.open("rb") as stream:
                stream.read(1)
        except EmptyLogFileError:
            raise
        except (OSError, PermissionError) as exc:
            raise UnreadableLogFileError(f"Log file cannot be read: {display_path}: {exc}") from exc

        return path.resolve()

    def invalid_record_reason(self, record: str) -> str | None:
        """Return an explanatory reason when a text record is invalid."""

        if not isinstance(record, str):
            return "Record must be text."
        if not record.strip():
            return "Record is empty or contains only whitespace."
        if self.max_record_length is not None and len(record) > self.max_record_length:
            return f"Record exceeds maximum length of {self.max_record_length} characters."
        if "\x00" in record:
            return "Record contains a null byte."
        return None
