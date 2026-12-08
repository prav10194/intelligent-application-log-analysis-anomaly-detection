"""Public log-ingestion API."""

from src.ingestion.file_reader import FileReader, LogRecord
from src.ingestion.ingestion_validator import (
    EmptyLogFileError,
    IngestionError,
    IngestionValidator,
    InvalidRecord,
    MissingLogFileError,
    UnreadableLogFileError,
    UnsupportedLogFileError,
)
from src.ingestion.log_collector import CollectionIssue, CollectionResult, LogCollector
from src.ingestion.log_stream_handler import LogStreamHandler, StreamProcessingReport

__all__ = [
    "CollectionIssue",
    "CollectionResult",
    "EmptyLogFileError",
    "FileReader",
    "IngestionError",
    "IngestionValidator",
    "InvalidRecord",
    "LogCollector",
    "LogRecord",
    "LogStreamHandler",
    "MissingLogFileError",
    "StreamProcessingReport",
    "UnreadableLogFileError",
    "UnsupportedLogFileError",
]
