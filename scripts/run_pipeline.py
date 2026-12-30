
"""Analyze sample logs and save processed records, predictions, and alerts."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.application_settings import ApplicationSettings  # noqa: E402
from src.services.pipeline_service import run_pipeline  # noqa: E402
from src.storage.file_storage import StorageError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--notify-email", action="store_true")
    args = parser.parse_args()
    try:
        output = run_pipeline(
            ApplicationSettings.load(args.config_dir),
            input_directory=args.input_dir,
            output_directory=args.output_dir,
            notify_email=args.notify_email,
        )
    except (OSError, StorageError, ValueError) as exc:
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1
    print(f"Pipeline results: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
