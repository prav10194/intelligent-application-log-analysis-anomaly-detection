# Intelligent Application Log Analysis and Anomaly Detection

## Purpose

This project builds a reproducible pipeline for ingesting application and infrastructure logs, normalizing their fields, extracting behavioral features, detecting anomalies, and producing alerts. The repository begins with deterministic sample data so parsing and detection behavior can be developed and tested without access to production systems.

## Day 2 sample datasets

The `data/sample` directory contains three complementary datasets. All records are synthetic and use documentation-only IP address ranges.

| File | Purpose | Example components |
| --- | --- | --- |
| `application.log` | Business and application events | auth, orders, payments, inventory |
| `server.log` | HTTP, proxy, load-balancer, and WAF events | API gateway, web server, reverse proxy |
| `error.log` | Failures, recovery events, and operational warnings | database, workers, circuit breakers |

`tests/sample_data/test_application.log` is intentionally separate from the exploration dataset. It provides a small, stable fixture for automated parser and pipeline tests.

## Canonical log format

Each line follows this pipe-delimited structure:

```text
TIMESTAMP | SEVERITY | COMPONENT | event_id=IDENTIFIER | MESSAGE key=value ...
```

Example:

```text
2026-11-15T09:00:00.112Z | INFO | auth-service | event_id=app-001 | User login succeeded user_id=1842 ip=203.0.113.10 latency_ms=84
```

### Fields

| Field | Type | Description |
| --- | --- | --- |
| `timestamp` | ISO 8601 UTC datetime | Event time with millisecond precision and a trailing `Z` |
| `severity` | enum | `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `component` | string | Service or infrastructure component that emitted the event |
| `event_id` | string | Stable identifier unique within the sample data |
| `message` | string | Human-readable event description followed by optional key-value context |

The message context may include fields such as `user_id`, `ip`, `status`, `latency_ms`, `retry`, `requests`, and `window_seconds`. The initial parser should preserve the complete message even when it extracts individual key-value pairs.

## Scenarios represented

Normal records include successful logins, search requests, order creation, payment authorization, health probes, asset delivery, and recovery events. Warning and anomalous patterns include:

- elevated cache misses, resource usage, connection-pool usage, and latency;
- repeated authentication failures and an account lock;
- clustered search-index and payment-provider failures;
- service timeouts and circuit-breaker state changes;
- unusual request bursts, rate limiting, and WAF blocking;
- disk-pressure warnings followed by log rotation and recovery.

## Ground-truth anomaly labels

`data/sample/sample_anomalies.json` maps groups of event IDs to expected anomaly labels. It is ground truth for experiments and tests, not model output. Each entry contains a label, severity, source file, related event IDs, expected flag, and explanation.

## Exploration notebook

`notebooks/01_log_data_exploration.ipynb` loads all three sample files, parses the canonical format, validates timestamps and required fields, and explores:

- record counts by file;
- severity distributions;
- component frequency;
- event volume over time;
- repeated normalized message patterns;
- known anomaly labels and their referenced event IDs.

Run the notebook from the repository root so its relative paths resolve correctly.

## Configuration overview

- `config/app_config.yaml` controls application paths, ingestion limits, and timestamp behavior.
- `config/logging_config.yaml` defines console and rotating JSON file handlers.
- `config/model_config.yaml` contains Isolation Forest, feature, training, and evaluation defaults.
- `config/alert_config.yaml` controls severity thresholds, deduplication, cooldowns, and disabled-by-default external channels.
- `.env.example` contains placeholders only. Copy it to `.env` for local use and never commit actual credentials.
