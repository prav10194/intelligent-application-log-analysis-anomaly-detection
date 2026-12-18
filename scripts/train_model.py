
"""Train and persist an Isolation Forest model from log files."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection.model_trainer import ModelTrainer  # noqa: E402
from src.ingestion import FileReader, LogCollector  # noqa: E402
from src.preprocessing import (  # noqa: E402
    DataValidator,
    LogCleaner,
    LogParser,
    ParsedLogRecord,
)
from src.storage import ModelStorage  # noqa: E402


def load_training_records(input_directory: str | Path) -> tuple[ParsedLogRecord, ...]:
    """Ingest, parse, clean, and validate all supported logs in a directory."""

    collection = LogCollector([input_directory], recursive=True).collect()
    if not collection.files:
        details = "; ".join(issue.reason for issue in collection.issues)
        raise ValueError(f"No valid training log files found. {details}".strip())
    reader = FileReader()
    parser = LogParser()
    cleaner = LogCleaner()
    validator = DataValidator()
    parsed = (
        record
        for path in collection.files
        for record in parser.iter_parsed(reader.iter_records(path))
    )
    cleaned = tuple(cleaner.iter_clean(parsed))
    valid = tuple(record for record in cleaned if validator.validate(record).is_valid)
    if not valid:
        raise ValueError("No valid records remain after parsing, cleaning, and validation.")
    return valid


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/sample", help="Training log directory.")
    parser.add_argument(
        "--config", default="config/model_config.yaml", help="Model YAML configuration."
    )
    parser.add_argument(
        "--models-dir", default="models/trained", help="Trained artifact directory."
    )
    parser.add_argument(
        "--metadata", default="models/model_metadata.json", help="Metadata JSON path."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    records = load_training_records(args.input_dir)
    storage = ModelStorage(args.models_dir, args.metadata)
    result = ModelTrainer(config_path=args.config, storage=storage).train(records)
    print(f"Trained isolation_forest on {result.training_records} records.")
    print(f"Model: {result.stored_model.artifact_path}")
    print(f"Metadata: {result.stored_model.metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
