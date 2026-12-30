"""Shared configuration and service factories for the API and pipeline."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.anomaly_detection import PredictionService
from src.services.anomaly_analysis_service import AnomalyAnalysisService
from src.services.log_analysis_service import LogAnalysisService

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ApplicationSettings:
    root: Path
    config_directory: Path
    app: dict
    model: dict

    @classmethod
    def load(cls, config_directory: str | Path | None = None) -> "ApplicationSettings":
        directory = Path(
            config_directory or os.environ.get("LOG_ANALYSIS_CONFIG_DIR") or PROJECT_ROOT / "config"
        ).resolve()
        documents = []
        for name in ("app_config.yaml", "model_config.yaml"):
            document = yaml.safe_load((directory / name).read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                raise ValueError(f"{name} must contain a configuration mapping.")
            documents.append(document)
        return cls(PROJECT_ROOT, directory, *documents)

    def path(self, key: str, default: str) -> Path:
        return self.root / self.app.get("paths", {}).get(key, default)

    def log_service(self) -> LogAnalysisService:
        ingestion = self.app.get("ingestion", {})
        return LogAnalysisService(
            frequency_window_minutes=self.model.get("features", {}).get(
                "frequency_window_minutes", 5
            ),
            encoding=ingestion.get("encoding", "utf-8"),
            supported_extensions=tuple(ingestion.get("supported_extensions", (".log", ".txt"))),
            recursive=ingestion.get("recursive", True),
        )

    def anomaly_service(self) -> AnomalyAnalysisService:
        return AnomalyAnalysisService(PredictionService(
            models_directory=self.path("trained_models", "models/trained"),
            metadata_path=self.path("model_metadata", "models/model_metadata.json"),
            config_path=self.config_directory / "model_config.yaml",
        ))
