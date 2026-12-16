# Statistical Anomaly Detection Workflow

## Purpose

The statistical detector provides an interpretable first anomaly-detection layer before model-based approaches such as Isolation Forest. It consumes `FeatureRecord` values generated from cleaned log records and emits one consistent result per anomalous source event.

## Input signals

The detector evaluates three complementary behaviors over the feature extractor's configurable rolling window:

1. **Abnormal error frequency** compares `error_frequency_window` with an absolute threshold and, when a baseline is fitted, its historical z-score. A minimum number of events prevents unstable ratios from very small windows.
2. **Unusual event volume** compares `event_count_window` with its configured maximum and fitted historical distribution.
3. **Unexpected severity spike** examines rolling error counts, critical events, and the fitted distributions of error counts and severity scores.

Multiple signals for the same event are combined into a single result instead of producing duplicate alerts.

## Configuration

Thresholds are stored under `statistical_detection` in `config/model_config.yaml`:

```yaml
statistical_detection:
  minimum_baseline_records: 10
  minimum_window_events: 3
  z_score_threshold: 2.5
  error_frequency_threshold: 0.60
  event_volume_threshold: 15
  severity_spike_threshold: 3
  critical_error_count_threshold: 2
```

Load the configuration with:

```python
from src.anomaly_detection import StatisticalDetector

detector = StatisticalDetector.from_yaml("config/model_config.yaml")
```

Unknown settings and invalid threshold ranges are rejected with `StatisticalDetectorConfigError` so configuration mistakes cannot silently alter detection behavior.

## Optional fitted baseline

Absolute thresholds can be used without training. For environment-specific behavior, fit the detector on records considered normal:

```python
detector.fit(normal_feature_records)
anomalies = detector.detect(current_feature_records)
```

The baseline stores population means and standard deviations for error frequency, event volume, rolling error count, and severity score. A value is statistically unusual when its positive z-score crosses `z_score_threshold`. Constant baselines are handled safely: a changed value has an infinite z-score, while an unchanged value has a zero z-score.

The baseline should represent a stable normal period. Do not fit it on a batch already dominated by known incidents.

## Result contract

Every `StatisticalAnomalyResult` contains:

| Field | Meaning |
| --- | --- |
| `source_event` | Original `FeatureRecord` that triggered detection |
| `reason` | Human-readable combined explanation |
| `signals` | Individual triggered signal descriptions |
| `score` | Strongest normalized signal score from 0 to 1 |
| `timestamp` | Timestamp copied from the source event |
| `detector` | Constant value `statistical` |

## End-to-end flow

```text
raw logs
  → ingestion
  → parsing and cleaning
  → data validation
  → feature extraction
  → optional baseline fitting
  → statistical threshold and z-score checks
  → anomaly results
  → alerting or reporting
```

## Validation strategy

Unit tests isolate normal activity and each detection signal. Additional tests load thresholds from YAML, exercise fitted z-score behavior, validate result fields, and run the detector against the intentionally anomalous sample logs and their labels in `sample_anomalies.json`.

Thresholds should be tuned using representative production baselines. The sample defaults are intentionally conservative enough for development demonstrations and are not universal production limits.
