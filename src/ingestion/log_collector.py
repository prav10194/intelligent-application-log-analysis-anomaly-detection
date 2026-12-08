"""Discovery and collection of configured log input files."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.ingestion.ingestion_validator import IngestionError, IngestionValidator


@dataclass(frozen=True, slots=True)
class CollectionIssue:
    """A configured path or candidate file that could not be collected."""

    path: Path
    reason: str


@dataclass(frozen=True, slots=True)
class CollectionResult:
    """Valid files and non-fatal issues found during collection."""

    files: tuple[Path, ...]
    issues: tuple[CollectionIssue, ...]


class LogCollector:
    """Collect valid logs from configured files and directories."""

    def __init__(
        self,
        input_paths: Iterable[str | Path],
        *,
        supported_extensions: Iterable[str] = (".log", ".txt"),
        recursive: bool = True,
        validator: IngestionValidator | None = None,
    ) -> None:
        self.input_paths = tuple(Path(path).expanduser() for path in input_paths)
        if not self.input_paths:
            raise ValueError("At least one input path must be configured.")
        self.validator = validator or IngestionValidator(supported_extensions)
        self.recursive = recursive

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        project_root: str | Path = ".",
    ) -> LogCollector:
        """Create a collector from an application configuration mapping."""

        ingestion = config.get("ingestion", {})
        configured_paths = ingestion.get("input_paths")
        if not configured_paths:
            raw_data = config.get("paths", {}).get("raw_data")
            if not raw_data:
                raise ValueError(
                    "Configuration must define ingestion.input_paths or paths.raw_data."
                )
            configured_paths = [raw_data]

        root = Path(project_root)
        paths = [path if Path(path).is_absolute() else root / path for path in configured_paths]
        return cls(
            paths,
            supported_extensions=ingestion.get("supported_extensions", (".log", ".txt")),
            recursive=bool(ingestion.get("recursive", True)),
        )

    def collect(self) -> CollectionResult:
        """Discover valid files and report invalid candidates without failing the batch."""

        valid_files: set[Path] = set()
        issues: list[CollectionIssue] = []

        for input_path in self.input_paths:
            if not input_path.exists():
                issues.append(
                    CollectionIssue(input_path, f"Input path does not exist: {input_path}")
                )
                continue

            if input_path.is_file():
                candidates = (input_path,)
            elif input_path.is_dir():
                pattern = "**/*" if self.recursive else "*"
                candidates = (path for path in input_path.glob(pattern) if path.is_file())
            else:
                issues.append(CollectionIssue(input_path, f"Unsupported input path: {input_path}"))
                continue

            for candidate in candidates:
                if candidate.suffix.lower() not in self.validator.supported_extensions:
                    continue
                try:
                    valid_files.add(self.validator.validate_file(candidate))
                except IngestionError as exc:
                    issues.append(CollectionIssue(candidate, str(exc)))

        return CollectionResult(
            files=tuple(sorted(valid_files, key=lambda path: str(path).lower())),
            issues=tuple(issues),
        )
