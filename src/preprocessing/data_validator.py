"""Validation of parsed log record fields and runtime data types."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from src.preprocessing.log_parser import ParsedLogRecord, Severity


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One required-field or data-type validation failure."""

    field: str
    reason: str
    value: object = None


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Complete validation result for a parsed record."""

    issues: tuple[ValidationIssue, ...] = ()

    @property
    def is_valid(self) -> bool:
        return not self.issues


class DataValidator:
    """Validate the contract expected from ``ParsedLogRecord`` instances."""

    REQUIRED_FIELDS = ("timestamp", "severity", "component", "event_id", "message", "attributes")

    def validate(self, record: ParsedLogRecord | Mapping[str, object]) -> ValidationResult:
        """Return every detected issue rather than failing on the first one."""

        if isinstance(record, ParsedLogRecord):
            data: Mapping[str, object] = {
                "timestamp": record.timestamp,
                "severity": record.severity,
                "component": record.component,
                "event_id": record.event_id,
                "message": record.message,
                "attributes": record.attributes,
            }
        elif isinstance(record, Mapping):
            data = record
        else:
            return ValidationResult(
                (ValidationIssue("record", "Record must be ParsedLogRecord or a mapping.", record),)
            )

        issues: list[ValidationIssue] = []
        for field in self.REQUIRED_FIELDS:
            if field not in data or data[field] is None:
                issues.append(ValidationIssue(field, f"Required field '{field}' is missing."))

        self._validate_timestamp(data.get("timestamp"), issues)
        self._validate_severity(data.get("severity"), issues)
        self._validate_text("component", data.get("component"), issues)
        self._validate_text("event_id", data.get("event_id"), issues)
        self._validate_text("message", data.get("message"), issues)
        self._validate_attributes(data.get("attributes"), issues)
        return ValidationResult(tuple(issues))

    @staticmethod
    def _validate_timestamp(value: object, issues: list[ValidationIssue]) -> None:
        if value is None:
            return
        if not isinstance(value, datetime):
            issues.append(ValidationIssue("timestamp", "Timestamp must be a datetime.", value))
        elif value.tzinfo is None:
            issues.append(
                ValidationIssue("timestamp", "Timestamp must include timezone data.", value)
            )

    @staticmethod
    def _validate_severity(value: object, issues: list[ValidationIssue]) -> None:
        if value is None:
            return
        if not isinstance(value, Severity):
            issues.append(ValidationIssue("severity", "Severity must be a Severity value.", value))

    @staticmethod
    def _validate_text(
        field: str,
        value: object,
        issues: list[ValidationIssue],
    ) -> None:
        if value is None:
            return
        if not isinstance(value, str):
            issues.append(ValidationIssue(field, f"{field} must be text.", value))
        elif not value.strip():
            issues.append(ValidationIssue(field, f"{field} cannot be empty.", value))

    @staticmethod
    def _validate_attributes(value: object, issues: list[ValidationIssue]) -> None:
        if value is None:
            return
        if not isinstance(value, Mapping):
            issues.append(ValidationIssue("attributes", "Attributes must be a mapping.", value))
            return
        for key, item in value.items():
            if not isinstance(key, str) or not isinstance(item, str):
                issues.append(
                    ValidationIssue(
                        "attributes",
                        "Attribute keys and values must be text.",
                        value,
                    )
                )
                break
