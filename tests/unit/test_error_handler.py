"""Unit tests for recoverable preprocessing error handling."""

from src.preprocessing.error_handler import ErrorHandler


def test_run_returns_default_and_records_recoverable_error() -> None:
    handler = ErrorHandler()

    result = handler.run("cleaning", int, "not-an-integer", default=-1)

    assert result == -1
    assert len(handler.errors) == 1
    assert handler.errors[0].stage == "cleaning"
    assert handler.errors[0].exception_type == "ValueError"


def test_successful_operation_does_not_record_error() -> None:
    handler = ErrorHandler()

    result = handler.run("parsing", int, "42")

    assert result == 42
    assert handler.errors == ()


def test_error_storage_is_bounded_but_callback_receives_every_issue() -> None:
    received = []
    handler = ErrorHandler(max_errors=2, on_error=received.append)

    for index in range(4):
        handler.report("validation", f"error {index}", field="message")

    assert len(handler.errors) == 2
    assert handler.dropped_errors == 2
    assert len(received) == 4


def test_clear_resets_collected_errors() -> None:
    handler = ErrorHandler(max_errors=1)
    handler.report("parsing", "failure")
    handler.report("parsing", "dropped")

    handler.clear()

    assert handler.errors == ()
    assert handler.dropped_errors == 0
