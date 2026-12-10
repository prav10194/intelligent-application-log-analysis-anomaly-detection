"""Safe normalization of supported timestamps to timezone-aware UTC datetimes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True, slots=True)
class TimestampIssue:
    """Reason a timestamp could not be normalized."""

    reason: str
    value: object


@dataclass(frozen=True, slots=True)
class TimestampResult:
    """Non-throwing timestamp conversion result."""

    value: datetime | None = None
    issue: TimestampIssue | None = None

    @property
    def is_valid(self) -> bool:
        return self.value is not None


class TimestampProcessor:
    """Convert common application-log timestamps into UTC datetimes."""

    DEFAULT_FORMATS = (
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S,%f",
        "%Y-%m-%d %H:%M:%S",
    )

    def __init__(
        self,
        formats: tuple[str, ...] | None = None,
        *,
        assume_timezone=UTC,
    ) -> None:
        self.formats = formats or self.DEFAULT_FORMATS
        if not self.formats:
            raise ValueError("At least one timestamp format must be configured.")
        if assume_timezone is None:
            raise ValueError("assume_timezone cannot be None.")
        self.assume_timezone = assume_timezone

    def normalize(self, value: object) -> TimestampResult:
        """Normalize a datetime or supported string without raising for bad data."""

        if value is None:
            return self._invalid("Timestamp is missing.", value)

        if isinstance(value, datetime):
            timestamp = value
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return self._invalid("Timestamp is missing or empty.", value)
            timestamp = self._parse_string(text)
            if timestamp is None:
                return self._invalid(f"Unsupported or invalid timestamp: {value!r}.", value)
        else:
            return self._invalid(
                f"Timestamp must be a string or datetime, not {type(value).__name__}.",
                value,
            )

        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=self.assume_timezone)
        return TimestampResult(value=timestamp.astimezone(UTC))

    def format(self, value: object, *, timespec: str = "milliseconds") -> TimestampResult:
        """Normalize a value; callers can serialize the resulting datetime consistently."""

        result = self.normalize(value)
        if result.value is None:
            return result
        # Validate the requested precision early while preserving a datetime result.
        result.value.isoformat(timespec=timespec)
        return result

    def to_iso8601(self, value: object, *, timespec: str = "milliseconds") -> str | None:
        """Return a normalized ``Z`` timestamp, or ``None`` for invalid input."""

        result = self.normalize(value)
        if result.value is None:
            return None
        return result.value.isoformat(timespec=timespec).replace("+00:00", "Z")

    def _parse_string(self, value: str) -> datetime | None:
        normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
        try:
            return datetime.fromisoformat(normalized)
        except ValueError:
            pass

        for timestamp_format in self.formats:
            try:
                return datetime.strptime(value, timestamp_format)
            except ValueError:
                continue
        return None

    @staticmethod
    def _invalid(reason: str, value: object) -> TimestampResult:
        return TimestampResult(issue=TimestampIssue(reason=reason, value=value))
