
"""Evaluate a saved Isolation Forest and statistical detector on labeled logs."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_model import load_training_records  # noqa: E402
from src.anomaly_detection import (  # noqa: E402
    IsolationForestDetector,
    StatisticalDetector,
)
from src.anomaly_detection.model_evaluator import ModelEvaluator  # noqa: E402
from src.feature_extraction import FeatureExtractor  # noqa: E402
from src.storage import ModelStorage  # noqa: E402


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/sample", help="Labeled log directory.")
    parser.add_argument(
        "--labels", default="data/sample/sample_anomalies.json", help="Anomaly labels JSON."
    )
    parser.add_argument("--config", default="config/model_config.yaml", help="Model config YAML.")
    parser.add_argument(
        "--metadata", default="models/model_metadata.json", help="Trained model metadata JSON."
    )
    parser.add_argument(
        "--models-dir", default="models/trained", help="Trained model artifact directory."
    )
    parser.add_argument(
        "--output-dir", default="models/evaluation", help="Evaluation output directory."
    )
    parser.add_argument("--run-id", help="Optional safe identifier for the output filename.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    artifact = metadata.get("artifact")
    if not isinstance(artifact, str) or not artifact:
        raise ValueError("Model metadata must contain a non-empty artifact name.")
    detector = ModelStorage(args.models_dir, args.metadata).load(artifact)
    if not isinstance(detector, IsolationForestDetector):
        raise TypeError("Saved artifact is not an IsolationForestDetector.")

    parsed = load_training_records(args.input_dir)
    features = FeatureExtractor(frequency_window_minutes=5).extract(parsed)
    isolation_predictions = detector.predict(features)
    statistical_results = StatisticalDetector.from_yaml(args.config).detect(features)
    evaluator = ModelEvaluator()
    labels = evaluator.load_labeled_anomalies(args.labels)
    report = evaluator.evaluate(
        features, isolation_predictions, statistical_results, labels
    )
    output = evaluator.save(report, args.output_dir, run_id=args.run_id)

    for evaluation in (report.isolation_forest, report.statistical_detector):
        metrics = evaluation.metrics
        print(
            f"{evaluation.detector}: precision={metrics.precision:.3f} "
            f"recall={metrics.recall:.3f} f1={metrics.f1_score:.3f}"
        )
    print(f"Agreement: {report.comparison.agreement_rate:.3f}")
    print(f"Evaluation: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
