"""Application service for data-related use cases."""

import logging
from pathlib import Path
from typing import Tuple

import pandas as pd
import yaml

from driftguard.domain.entities import Dataset
from driftguard.infrastructure.data_loader import DataLoader

logger = logging.getLogger(__name__)


def _load_data_config():
    """
    Always read the latest data settings directly from config.yaml.
    This avoids the old cached settings problem.
    """
    config_file = Path("config/config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    data = config.get("data", {})
    return {
        "dataset_path": data.get("dataset_path", "data/reference/reference.csv"),
        "target_column": data.get("target_column", "target"),
        "exclude_columns": data.get("exclude_columns", []),
    }


class DataService:
    """Orchestrates loading of reference and production data."""

    def __init__(self, loader: DataLoader | None = None) -> None:
        self.loader = loader or DataLoader()

    def load_reference_data(self) -> Tuple[Dataset, pd.DataFrame]:
        """
        Load the reference dataset using the latest config.
        """
        # always get fresh values from config.yaml
        cfg = _load_data_config()
        path = cfg["dataset_path"]
        exclude_cols = cfg["exclude_columns"]

        logger.info("Loading reference dataset from config: %s", path)

        # check if file exists and give a clear message
        full_path = Path(path)
        if not full_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {path}\n"
                f"Please check the Dataset Path in the dashboard and click Apply."
            )

        dataset, df = self.loader.load_csv(relative_path=path, name="reference")

        # drop excluded columns if any
        if exclude_cols:
            cols_to_drop = [c for c in exclude_cols if c in df.columns]
            if cols_to_drop:
                df = df.drop(columns=cols_to_drop)
                logger.info("Dropped excluded columns: %s", cols_to_drop)

        return dataset, df

    def load_production_data(self, path: str) -> Tuple[Dataset, pd.DataFrame]:
        """Load a production / current dataset from a given path."""
        logger.info("Loading production dataset: %s", path)
        return self.loader.load_csv(relative_path=path, name="production")

    def get_target_column(self) -> str:
        """Return the latest target column name from config."""
        cfg = _load_data_config()
        return cfg["target_column"]