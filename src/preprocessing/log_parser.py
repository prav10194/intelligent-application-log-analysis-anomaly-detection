"""Parsing of canonical application, server, and error log records."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from src.ingestion.file_reader import LogRecord


class Severity(StrEnum):
    """Normalized log severity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, slots=True)
class ParsedLogRecord:
    """Consistent structured representation of a parsed log record."""

    timestamp: datetime
    severity: Severity
    component: str
    event_id: str
    message: str
    attributes: Mapping[str, str]
    raw_record: str
    source_path: Path | None = None
    line_number: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a serialization-friendly dictionary."""

        return {
            "timestamp": self.timestamp.isoformat().replace("+00:00", "Z"),
            "severity": self.severity.value,
            "component": self.component,
            "event_id": self.event_id,
            "message": self.message,
            "attributes": dict(self.attributes),
            "source_path": str(self.source_path) if self.source_path else None,
            "line_number": self.line_number,
        }


@dataclass(frozen=True, slots=True)
class ParseIssue:
    """Details about a record that could not be parsed."""

    reason: str
    raw_record: str
    field: str | None = None
    source_path: Path | None = None
    line_number: int | None = None


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Non-throwing result for one parse attempt."""

    record: ParsedLogRecord | None = None
    issue: ParseIssue | None = None

    @property
    def is_valid(self) -> bool:
        return self.record is not None


ParseIssueCallback = Callable[[ParseIssue], None]


class LogParser:
    """Parse the pipe-delimited format used by every sample log file."""

    _ATTRIBUTE_PATTERN = re.compile(
        r'(?<!\S)(?P<key>[A-Za-z_][\w.-]*)=(?:"(?P<quoted>[^"]*)"|(?P<bare>\S+))'
    )

    def parse(self, input_record: str | LogRecord) -> ParseResult:
        """Parse one record and return an issue instead of raising on bad input."""

        raw_record, source_path, line_number = self._record_context(input_record)
        if raw_record is None:
            return self._invalid(
                "Record must be a string or LogRecord.",
                repr(input_record),
                field="record",
            )
        if not raw_record.strip():
            return self._invalid(
                "Record is empty or contains only whitespace.",
                raw_record,
                field="record",
                source_path=source_path,
                line_number=line_number,
            )

        fields = [field.strip() for field in raw_record.split("|", maxsplit=4)]
        if len(fields) != 5:
            return self._invalid(
                "Expected five pipe-delimited fields: timestamp, severity, component, "
                "event_id, and message.",
                raw_record,
                field="format",
                source_path=source_path,
                line_number=line_number,
            )

        timestamp_text, severity_text, component, event_field, message = fields
        missing = next(
            (
                name
                for name, value in (
                    ("timestamp", timestamp_text),
                    ("severity", severity_text),
                    ("component", component),
                    ("event_id", event_field),
                    ("message", message),
                )
                if not value
            ),
            None,
        )
        if missing is not None:
            return self._invalid(
                f"Required field '{missing}' is missing.",
                raw_record,
                field=missing,
                source_path=source_path,
                line_number=line_number,
            )

        timestamp = self._parse_timestamp(timestamp_text)
        if timestamp is None:
            return self._invalid(
                f"Malformed timestamp '{timestamp_text}'. Expected an ISO 8601 timestamp "
                "with timezone information.",
                raw_record,
                field="timestamp",
                source_path=source_path,
                line_number=line_number,
            )

        try:
            severity = Severity(severity_text.upper())
        except ValueError:
            allowed = ", ".join(level.value for level in Severity)
            return self._invalid(
                f"Unsupported severity '{severity_text}'. Expected one of: {allowed}.",
                raw_record,
                field="severity",
                source_path=source_path,
                line_number=line_number,
            )

        event_match = re.fullmatch(r"event_id=(\S+)", event_field)
        if event_match is None:
            return self._invalid(
                "Event field must use the form event_id=<identifier>.",
                raw_record,
                field="event_id",
                source_path=source_path,
                line_number=line_number,
            )

        record = ParsedLogRecord(
            timestamp=timestamp,
            severity=severity,
            component=component,
            event_id=event_match.group(1),
            message=message,
            attributes=self._extract_attributes(message),
            raw_record=raw_record,
            source_path=source_path,
            line_number=line_number,
        )
        return ParseResult(record=record)

    def iter_parsed(
        self,
        records: Iterable[str | LogRecord],
        *,
        on_invalid: ParseIssueCallback | None = None,
    ) -> Iterator[ParsedLogRecord]:
        """Yield valid records while reporting and skipping malformed inputs."""

        for input_record in records:
            result = self.parse(input_record)
            if result.record is not None:
                yield result.record
            elif result.issue is not None and on_invalid is not None:
                on_invalid(result.issue)

    @staticmethod
    def _record_context(
        input_record: str | LogRecord,
    ) -> tuple[str | None, Path | None, int | None]:
        if isinstance(input_record, LogRecord):
            return input_record.text, input_record.path, input_record.line_number
        if isinstance(input_record, str):
            return input_record, None, None
        return None, None, None

    @staticmethod
    def _parse_timestamp(value: str) -> datetime | None:
        normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
        try:
            timestamp = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if timestamp.tzinfo is None:
            return None
        return timestamp.astimezone(UTC)

    def _extract_attributes(self, message: str) -> dict[str, str]:
        attributes: dict[str, str] = {}
        for match in self._ATTRIBUTE_PATTERN.finditer(message):
            attributes[match.group("key")] = match.group("quoted") or match.group("bare") or ""
        return attributes

    @staticmethod
    def _invalid(
        reason: str,
        raw_record: str,
        *,
        field: str | None = None,
        source_path: Path | None = None,
        line_number: int | None = None,
    ) -> ParseResult:
        return ParseResult(
            issue=ParseIssue(
                reason=reason,
                raw_record=raw_record,
                field=field,
                source_path=source_path,
                line_number=line_number,
            )
        )
