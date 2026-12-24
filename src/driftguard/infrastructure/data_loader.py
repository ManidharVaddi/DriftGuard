"""Infrastructure adapters for loading data from disk."""

from pathlib import Path
from datetime import datetime
import logging
from typing import Tuple

from datetime import datetime,timezone

import pandas as pd

from src.driftguard.domain.entities import Dataset
from src.driftguard.config.settings import settings

logger = logging.getLogger(__name__)


class DataLoader:
    """Loads tabular data from CSV files and returns domain entities + DataFrames."""

    def __init__(self, base_path: str | None = None) -> None:
        self.base_path = Path(base_path or ".")

    def load_csv(self, relative_path: str, name: str) -> Tuple[Dataset, pd.DataFrame]:
        """Load a CSV file and return both the domain entity and the DataFrame.

        Args:
            relative_path: Path relative to project root (e.g. "data/reference/reference.csv")
            name: Logical name of the dataset (e.g. "reference", "production")

        Returns:
            Tuple of (Dataset entity, pandas DataFrame)

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is empty or cannot be parsed.
        """
        full_path = self.base_path / relative_path

        if not full_path.exists():
            logger.error("Dataset file not found: %s", full_path)
            raise FileNotFoundError(f"Dataset not found: {full_path}")

        try:
            df = pd.read_csv(full_path)
        except Exception as exc:
            logger.exception("Failed to read CSV: %s", full_path)
            raise ValueError(f"Could not parse CSV file: {full_path}") from exc

        if df.empty:
            raise ValueError(f"Dataset is empty: {full_path}")

        dataset = Dataset(
            name=name,
            path=str(full_path),
            n_rows=len(df),
            n_features=df.shape[1],
            loaded_at=datetime.now(timezone.utc),
        )

        logger.info(
            "Loaded dataset '%s' | rows=%d | features=%d | path=%s",
            name, dataset.n_rows, dataset.n_features, dataset.path
        )
        return dataset, df