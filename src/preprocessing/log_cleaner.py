"""Normalization and duplicate handling for parsed log records."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace

from src.preprocessing.log_parser import ParsedLogRecord


@dataclass(frozen=True, slots=True)
class CleaningIssue:
    """A record that could not be cleaned safely."""

    reason: str
    record: object


@dataclass(frozen=True, slots=True)
class DuplicateRecord:
    """A cleaned record rejected because its identity was already observed."""

    record: ParsedLogRecord
    duplicate_key: str


CleaningIssueCallback = Callable[[CleaningIssue], None]
DuplicateCallback = Callable[[DuplicateRecord], None]


class LogCleaner:
    """Clean immutable parsed records and suppress duplicates incrementally."""

    _CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    _ZERO_WIDTH_CHARACTERS = re.compile(r"[\u200b\u200c\u200d\ufeff]")
    _WHITESPACE = re.compile(r"\s+")

    def __init__(self, *, deduplicate_by: str = "event_id") -> None:
        if deduplicate_by not in {"event_id", "content"}:
            raise ValueError("deduplicate_by must be 'event_id' or 'content'.")
        self.deduplicate_by = deduplicate_by
        self._seen: set[str] = set()

    def clean_text(self, value: str) -> str:
        """Normalize Unicode and whitespace and remove unsafe control characters."""

        if not isinstance(value, str):
            raise TypeError("Text value must be a string.")
        normalized = unicodedata.normalize("NFKC", value)
        normalized = self._CONTROL_CHARACTERS.sub("", normalized)
        normalized = self._ZERO_WIDTH_CHARACTERS.sub("", normalized)
        return self._WHITESPACE.sub(" ", normalized).strip()

    def clean(self, record: ParsedLogRecord) -> ParsedLogRecord:
        """Return a cleaned copy while preserving the original source metadata."""

        if not isinstance(record, ParsedLogRecord):
            raise TypeError("record must be a ParsedLogRecord.")

        attributes = {
            self.clean_text(str(key)): self.clean_text(str(value))
            for key, value in record.attributes.items()
            if self.clean_text(str(key))
        }
        return replace(
            record,
            component=self.clean_text(record.component),
            event_id=self.clean_text(record.event_id),
            message=self.clean_text(record.message),
            attributes=attributes,
        )

    def iter_clean(
        self,
        records: Iterable[ParsedLogRecord],
        *,
        on_error: CleaningIssueCallback | None = None,
        on_duplicate: DuplicateCallback | None = None,
    ) -> Iterator[ParsedLogRecord]:
        """Yield cleaned unique records while reporting recoverable problems."""

        for record in records:
            try:
                cleaned = self.clean(record)
            except (TypeError, ValueError, UnicodeError) as exc:
                if on_error is not None:
                    on_error(CleaningIssue(reason=str(exc), record=record))
                continue

            duplicate_key = self._duplicate_key(cleaned)
            if duplicate_key in self._seen:
                if on_duplicate is not None:
                    on_duplicate(DuplicateRecord(cleaned, duplicate_key))
                continue
            self._seen.add(duplicate_key)
            yield cleaned

    def reset_duplicates(self) -> None:
        self._seen.clear()

    def _duplicate_key(self, record: ParsedLogRecord) -> str:
        if self.deduplicate_by == "event_id":
            return record.event_id
        return "\x1f".join(
            (
                record.timestamp.isoformat(),
                record.severity.value,
                record.component,
                record.message,
                self._attributes_key(record.attributes),
            )
        )

    @staticmethod
    def _attributes_key(attributes: Mapping[str, str]) -> str:
        return "\x1e".join(f"{key}={value}" for key, value in sorted(attributes.items()))
