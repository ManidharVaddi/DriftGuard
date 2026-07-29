"""Domain entities for DriftGuard.

These are pure Python objects with no external dependencies.
"""

from dataclasses import dataclass
from typing import Optional
from datetime import datetime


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