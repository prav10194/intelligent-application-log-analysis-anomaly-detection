"""Safe persistence of parsed and cleaned log records."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol


class SerializableRecord(Protocol):
    """Protocol implemented by structured records that can be stored."""

    def to_dict(self) -> dict[str, object]: ...


class StorageError(Exception):
    """Base exception for expected processed-data storage failures."""


class EmptyDatasetError(StorageError):
    """Raised when storage is requested for an empty dataset."""


class OutputExistsError(StorageError):
    """Raised when an output already exists and overwriting is disabled."""


class UnsupportedStorageFormatError(StorageError):
    """Raised when a requested output format is not supported."""


class StorageWriteError(StorageError):
    """Raised when output cannot be written completely."""


@dataclass(frozen=True, slots=True)
class StorageResult:
    """Metadata about a successfully written processed dataset."""

    path: Path
    record_count: int
    output_format: str


class FileStorage:
    """Write structured records to CSV or JSON without accidental replacement."""

    SUPPORTED_FORMATS = frozenset({"csv", "json"})
    _SAFE_NAME = re.compile(r"[^A-Za-z0-9_-]+")
    _PREFERRED_FIELDS = (
        "timestamp",
        "severity",
        "component",
        "event_id",
        "message",
        "attributes",
        "source_path",
        "line_number",
    )

    def __init__(self, output_directory: str | Path, *, overwrite: bool = False) -> None:
        self.output_directory = Path(output_directory).expanduser()
        self.overwrite = overwrite

    def save(
        self,
        records: Iterable[SerializableRecord | Mapping[str, object]],
        *,
        dataset_name: str,
        stage: str,
        output_format: str,
        run_id: str | None = None,
    ) -> StorageResult:
        """Persist records with a consistent ``dataset_stage_run`` filename."""

        normalized_format = output_format.lower().lstrip(".")
        if normalized_format not in self.SUPPORTED_FORMATS:
            supported = ", ".join(sorted(self.SUPPORTED_FORMATS))
            raise UnsupportedStorageFormatError(
                f"Unsupported output format '{output_format}'. Supported formats: {supported}."
            )

        serialized = [self._serialize_record(record) for record in records]
        if not serialized:
            raise EmptyDatasetError("Cannot write an empty processed dataset.")

        filename = self.build_filename(
            dataset_name=dataset_name,
            stage=stage,
            output_format=normalized_format,
            run_id=run_id,
        )
        destination = self.output_directory / filename
        self._prepare_destination(destination)

        try:
            mode = "w" if self.overwrite else "x"
            with destination.open(mode, encoding="utf-8", newline="") as stream:
                if normalized_format == "json":
                    json.dump(serialized, stream, indent=2, ensure_ascii=False)
                    stream.write("\n")
                else:
                    self._write_csv(stream, serialized)
        except FileExistsError as exc:
            raise OutputExistsError(f"Output already exists: {destination}") from exc
        except (OSError, TypeError, ValueError) as exc:
            raise StorageWriteError(
                f"Failed to write processed data to {destination}: {exc}"
            ) from exc

        return StorageResult(
            path=destination.resolve(),
            record_count=len(serialized),
            output_format=normalized_format,
        )

    def build_filename(
        self,
        *,
        dataset_name: str,
        stage: str,
        output_format: str,
        run_id: str | None = None,
    ) -> str:
        """Build a filesystem-safe, consistent output filename."""

        dataset = self._slug(dataset_name, field="dataset_name")
        normalized_stage = self._slug(stage, field="stage")
        normalized_run = self._slug(
            run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ"),
            field="run_id",
        )
        extension = output_format.lower().lstrip(".")
        if extension not in self.SUPPORTED_FORMATS:
            raise UnsupportedStorageFormatError(f"Unsupported output format '{output_format}'.")
        return f"{dataset}_{normalized_stage}_{normalized_run}.{extension}"

    def _prepare_destination(self, destination: Path) -> None:
        try:
            self.output_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageWriteError(
                f"Unable to create output directory {self.output_directory}: {exc}"
            ) from exc
        if destination.exists() and not self.overwrite:
            raise OutputExistsError(f"Output already exists: {destination}")

    @classmethod
    def _slug(cls, value: str, *, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} cannot be empty.")
        slug = cls._SAFE_NAME.sub("-", value.strip()).strip("-_").lower()
        if not slug:
            raise ValueError(f"{field} must contain at least one letter or number.")
        return slug

    @staticmethod
    def _serialize_record(
        record: SerializableRecord | Mapping[str, object],
    ) -> dict[str, object]:
        if isinstance(record, Mapping):
            data = dict(record)
        elif callable(getattr(record, "to_dict", None)):
            data = dict(record.to_dict())
        else:
            raise TypeError("Each record must be a mapping or implement to_dict().")
        return {key: FileStorage._json_value(value) for key, value in data.items()}

    @staticmethod
    def _json_value(value: Any) -> Any:
        if isinstance(value, datetime):
            timestamp = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
            return timestamp.astimezone(UTC).isoformat().replace("+00:00", "Z")
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "value") and isinstance(value.value, str):
            return value.value
        if isinstance(value, Mapping):
            return {str(key): FileStorage._json_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [FileStorage._json_value(item) for item in value]
        return value

    @classmethod
    def _write_csv(cls, stream: Any, records: list[dict[str, object]]) -> None:
        discovered = {key for record in records for key in record}
        fieldnames = [field for field in cls._PREFERRED_FIELDS if field in discovered]
        fieldnames.extend(sorted(discovered.difference(fieldnames)))
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for record in records:
            row = {
                key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                if isinstance(value, (dict, list))
                else value
                for key, value in record.items()
            }
            writer.writerow(row)
