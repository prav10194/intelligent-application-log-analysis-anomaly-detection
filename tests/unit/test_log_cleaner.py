"""Unit tests for log normalization and duplicate handling."""

from datetime import UTC, datetime

from src.preprocessing.log_cleaner import LogCleaner
from src.preprocessing.log_parser import ParsedLogRecord, Severity


def make_record(
    event_id: str = "app-001",
    *,
    component: str = " auth-service ",
    message: str = "User\tlogin\n succeeded",
) -> ParsedLogRecord:
    return ParsedLogRecord(
        timestamp=datetime(2026, 11, 15, 9, 0, tzinfo=UTC),
        severity=Severity.INFO,
        component=component,
        event_id=event_id,
        message=message,
        attributes={" user_id ": " 1842 ", "note": "ok\u200bvalue"},
        raw_record="raw",
    )


def test_normalizes_whitespace_and_unicode() -> None:
    cleaner = LogCleaner()

    cleaned = cleaner.clean(make_record(message="  User\tlogin\n\u3000succeeded  "))

    assert cleaned.component == "auth-service"
    assert cleaned.message == "User login succeeded"
    assert cleaned.attributes == {"user_id": "1842", "note": "okvalue"}


def test_removes_control_and_zero_width_characters() -> None:
    cleaner = LogCleaner()

    cleaned = cleaner.clean(make_record(message="login\x00\x07 failed\u200d now"))

    assert cleaned.message == "login failed now"


def test_removes_duplicate_event_ids_and_reports_them() -> None:
    cleaner = LogCleaner(deduplicate_by="event_id")
    duplicates = []
    records = [make_record("app-001"), make_record("app-001", message="changed")]

    cleaned = list(cleaner.iter_clean(records, on_duplicate=duplicates.append))

    assert [record.event_id for record in cleaned] == ["app-001"]
    assert len(duplicates) == 1
    assert duplicates[0].duplicate_key == "app-001"


def test_content_deduplication_retains_different_messages() -> None:
    cleaner = LogCleaner(deduplicate_by="content")
    records = [
        make_record("app-001", message="same"),
        make_record("app-002", message="same"),
        make_record("app-003", message="different"),
    ]

    cleaned = list(cleaner.iter_clean(records))

    assert [record.event_id for record in cleaned] == ["app-001", "app-003"]


def test_duplicate_state_can_be_reset() -> None:
    cleaner = LogCleaner()
    record = make_record()

    assert len(list(cleaner.iter_clean([record, record]))) == 1
    cleaner.reset_duplicates()
    assert len(list(cleaner.iter_clean([record]))) == 1


def test_invalid_record_is_reported_without_stopping() -> None:
    cleaner = LogCleaner()
    issues = []

    cleaned = list(cleaner.iter_clean([object(), make_record()], on_error=issues.append))  # type: ignore[list-item]

    assert len(cleaned) == 1
    assert len(issues) == 1
    assert "ParsedLogRecord" in issues[0].reason
