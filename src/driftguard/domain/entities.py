"""Domain entities for DriftGuard.

These are pure Python objects with no external dependencies.
"""

from dataclasses import dataclass
from typing import Optional
from datetime import datetime
from enum import Enum


@dataclass(frozen=True)
class Dataset:
    """Represents a dataset used in the system.

    Attributes:
        name: Human-readable name of the dataset.
        path: Location of the dataset on disk.
        n_rows: Number of rows (optional, filled after loading).
        n_features: Number of feature columns (optional).
        loaded_at: Timestamp when the data was loaded.
    """
    name: str
    path: str
    n_rows: Optional[int] = None
    n_features: Optional[int] = None
    loaded_at: Optional[datetime] = None


@dataclass(frozen=True)
class DriftReport:
    """Structured result of a drift detection run."""
    drift_detected: bool
    drift_score: float                  # overall score (0–1 style)
    n_features_drifted: int
    feature_drift_scores: dict          # feature → score
    report_path: str | None = None      # optional path to HTML/JSON report
    summary: str = ""



class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
@dataclass(frozen=True)
class Alert:
    """Represents a raised alert."""
    alert_id: str
    severity: AlertSeverity
    title: str
    message: str
    drift_score: float
    created_at: str
    acknowledged: bool = False



    