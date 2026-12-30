
"""Prepare validated logs and features for application workflows."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from src.feature_extraction import FeatureExtractor, FeatureRecord
from src.ingestion import FileReader, LogCollector, LogRecord
from src.preprocessing import DataValidator, LogCleaner, LogParser, ParsedLogRecord


@dataclass(frozen=True, slots=True)
class ServiceIssue:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class LogAnalysisResult:
    records: tuple[ParsedLogRecord, ...] = ()
    features: tuple[FeatureRecord, ...] = ()
    error: ServiceIssue | None = None


def load_processed_logs(
    input_directory: str | Path,
    *,
    encoding: str = "utf-8",
    supported_extensions: tuple[str, ...] = (".log", ".txt"),
    recursive: bool = True,
) -> tuple[ParsedLogRecord, ...]:
    """Share ingestion and preprocessing with model training and evaluation."""
    collection = LogCollector(
        [input_directory], recursive=recursive, supported_extensions=supported_extensions
    ).collect()
    reader = FileReader(encoding=encoding, supported_extensions=supported_extensions)
    return _preprocess(
        record for path in collection.files for record in reader.iter_records(path)
    )


def _preprocess(records: Iterable[str | LogRecord]) -> tuple[ParsedLogRecord, ...]:
    parser = LogParser()
    validator = DataValidator()
    parsed = parser.iter_parsed(records)
    return tuple(
        record for record in LogCleaner().iter_clean(parsed)
        if validator.validate(record).is_valid
    )


class LogAnalysisService:
    def __init__(
        self,
        *,
        frequency_window_minutes: float = 5,
        encoding: str = "utf-8",
        supported_extensions: tuple[str, ...] = (".log", ".txt"),
        recursive: bool = True,
    ) -> None:
        self.extractor = FeatureExtractor(frequency_window_minutes=frequency_window_minutes)
        self.encoding = encoding
        self.supported_extensions = supported_extensions
        self.recursive = recursive

    def analyze(self, input_directory: str | Path) -> LogAnalysisResult:
        try:
            records = load_processed_logs(
                input_directory,
                encoding=self.encoding,
                supported_extensions=self.supported_extensions,
                recursive=self.recursive,
            )
        except Exception:
            return LogAnalysisResult(error=ServiceIssue(
                "ingestion_failed", "Unable to process the supplied log files."
            ))
        return self._prepare(records)

    def analyze_text(self, text: str) -> LogAnalysisResult:
        return self._prepare(_preprocess(text.splitlines()))

    def _prepare(self, records: tuple[ParsedLogRecord, ...]) -> LogAnalysisResult:
        if not records:
            return LogAnalysisResult(error=ServiceIssue(
                "no_valid_logs", "No valid log records were found in the input."
            ))
        try:
            features = self.extractor.extract(records)
        except Exception:
            return LogAnalysisResult(records=records, error=ServiceIssue(
                "feature_extraction_failed", "Unable to prepare features from the processed logs."
            ))
        return LogAnalysisResult(records, features)
