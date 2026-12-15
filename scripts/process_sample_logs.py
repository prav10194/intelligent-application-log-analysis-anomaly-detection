"""Run the sample logs through ingestion, parsing, cleaning, validation, and storage."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction import FeatureExtractor, FeatureTransformer  # noqa: E402
from src.ingestion import FileReader, LogCollector  # noqa: E402
from src.preprocessing import (  # noqa: E402
    DataValidator,
    LogCleaner,
    LogParser,
    ParseIssue,
    ValidationIssue,
)
from src.storage import FileStorage, StorageResult  # noqa: E402


@dataclass(frozen=True, slots=True)
class RejectedRecord:
    """A parsed record that failed data validation."""

    event_id: str
    issues: tuple[ValidationIssue, ...]


@dataclass(frozen=True, slots=True)
class SamplePipelineReport:
    """Summary and output locations for one sample-processing run."""

    discovered_files: int
    ingested_records: int
    parsed_records: int
    cleaned_records: int
    feature_records: int
    feature_columns: tuple[str, ...]
    parse_issues: tuple[ParseIssue, ...]
    rejected_records: tuple[RejectedRecord, ...]
    outputs: tuple[StorageResult, ...]


def process_sample_logs(
    *,
    input_directory: str | Path = "data/sample",
    processed_directory: str | Path = "data/processed",
    output_formats: Sequence[str] = ("json", "csv"),
    run_id: str | None = None,
) -> SamplePipelineReport:
    """Process every supported sample log and write parsed and cleaned datasets."""

    if not output_formats:
        raise ValueError("At least one output format must be requested.")

    collector_result = LogCollector([input_directory], recursive=False).collect()
    if not collector_result.files:
        reasons = "; ".join(issue.reason for issue in collector_result.issues)
        raise ValueError(f"No valid sample log files were found. {reasons}".strip())

    reader = FileReader()
    parser = LogParser()
    cleaner = LogCleaner(deduplicate_by="event_id")
    validator = DataValidator()
    parse_issues: list[ParseIssue] = []
    ingested_records = 0
    parsed_records = []

    for input_path in collector_result.files:
        for ingestion_record in reader.iter_records(input_path):
            ingested_records += 1
            result = parser.parse(ingestion_record)
            if result.record is not None:
                parsed_records.append(result.record)
            elif result.issue is not None:
                parse_issues.append(result.issue)

    cleaned_records = list(cleaner.iter_clean(parsed_records))
    valid_cleaned = []
    rejected: list[RejectedRecord] = []
    for record in cleaned_records:
        validation = validator.validate(record)
        if validation.is_valid:
            valid_cleaned.append(record)
        else:
            rejected.append(RejectedRecord(record.event_id, validation.issues))

    effective_run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    processed_root = Path(processed_directory)
    parsed_storage = FileStorage(processed_root / "parsed_logs")
    cleaned_storage = FileStorage(processed_root / "cleaned_logs")
    feature_storage = FileStorage(processed_root / "feature_data")
    extracted_features = FeatureExtractor(frequency_window_minutes=5).extract(valid_cleaned)
    feature_matrix = FeatureTransformer(standardize=False).fit_transform(extracted_features)
    feature_records = feature_matrix.to_records()
    outputs: list[StorageResult] = []
    for output_format in output_formats:
        outputs.append(
            parsed_storage.save(
                parsed_records,
                dataset_name="sample-logs",
                stage="parsed",
                output_format=output_format,
                run_id=effective_run_id,
            )
        )
        outputs.append(
            cleaned_storage.save(
                valid_cleaned,
                dataset_name="sample-logs",
                stage="cleaned",
                output_format=output_format,
                run_id=effective_run_id,
            )
        )
        outputs.append(
            feature_storage.save(
                feature_records,
                dataset_name="sample-logs",
                stage="features",
                output_format=output_format,
                run_id=effective_run_id,
            )
        )

    return SamplePipelineReport(
        discovered_files=len(collector_result.files),
        ingested_records=ingested_records,
        parsed_records=len(parsed_records),
        cleaned_records=len(valid_cleaned),
        feature_records=len(feature_records),
        feature_columns=feature_matrix.feature_names,
        parse_issues=tuple(parse_issues),
        rejected_records=tuple(rejected),
        outputs=tuple(outputs),
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        default="data/sample",
        help="Directory containing sample logs.",
    )
    parser.add_argument(
        "--processed-dir",
        default="data/processed",
        help="Root directory for parsed, cleaned, and feature outputs.",
    )
    parser.add_argument(
        "--format",
        dest="formats",
        action="append",
        choices=("json", "csv"),
        help="Output format; repeat for both. Defaults to JSON and CSV.",
    )
    parser.add_argument("--run-id", help="Optional stable run identifier for output filenames.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    report = process_sample_logs(
        input_directory=args.input_dir,
        processed_directory=args.processed_dir,
        output_formats=args.formats or ("json", "csv"),
        run_id=args.run_id,
    )
    print(
        f"Processed {report.cleaned_records}/{report.ingested_records} records "
        f"from {report.discovered_files} files."
    )
    for output in report.outputs:
        print(f"{output.output_format.upper()}: {output.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
