"""Central reporting for recoverable preprocessing errors."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar


@dataclass(frozen=True, slots=True)
class ProcessingError:
    """Serializable context for a recoverable preprocessing failure."""

    stage: str
    reason: str
    exception_type: str
    field: str | None = None
    record: str | None = None
    context: Mapping[str, object] | None = None
    recoverable: bool = True


T = TypeVar("T")


class ErrorHandler:
    """Collect recoverable failures and allow batch processing to continue."""

    def __init__(
        self,
        *,
        max_errors: int = 1000,
        on_error: Callable[[ProcessingError], None] | None = None,
    ) -> None:
        if max_errors <= 0:
            raise ValueError("max_errors must be positive.")
        self.max_errors = max_errors
        self.on_error = on_error
        self._errors: list[ProcessingError] = []
        self.dropped_errors = 0

    @property
    def errors(self) -> tuple[ProcessingError, ...]:
        return tuple(self._errors)

    def report(
        self,
        stage: str,
        error: BaseException | str,
        *,
        field: str | None = None,
        record: str | None = None,
        context: Mapping[str, object] | None = None,
    ) -> ProcessingError:
        """Record a recoverable error with bounded memory usage."""

        if not stage.strip():
            raise ValueError("stage cannot be empty.")
        issue = ProcessingError(
            stage=stage,
            reason=str(error),
            exception_type=type(error).__name__ if isinstance(error, BaseException) else "Error",
            field=field,
            record=record,
            context=dict(context) if context is not None else None,
        )
        if len(self._errors) < self.max_errors:
            self._errors.append(issue)
        else:
            self.dropped_errors += 1
        if self.on_error is not None:
            self.on_error(issue)
        return issue

    def run(
        self,
        stage: str,
        operation: Callable[..., T],
        *args: object,
        default: T | None = None,
        catch: tuple[type[BaseException], ...] = (ValueError, TypeError, UnicodeError),
        context: Mapping[str, object] | None = None,
        **kwargs: Any,
    ) -> T | None:
        """Run an operation and return a default after configured recoverable failures."""

        try:
            return operation(*args, **kwargs)
        except catch as exc:
            self.report(stage, exc, context=context)
            return default

    def clear(self) -> None:
        self._errors.clear()
        self.dropped_errors = 0
