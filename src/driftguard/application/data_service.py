"""Application service for data-related use cases."""

import logging
from pathlib import Path
from typing import Tuple, List, Optional

import pandas as pd
import yaml

from driftguard.domain.entities import Dataset
from driftguard.infrastructure.data_loader import DataLoader

logger = logging.getLogger(__name__)


def _load_data_config() -> dict:
    """Always read the latest data settings from config.yaml."""
    config_file = Path("config/config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    data = config.get("data", {})
    return {
        "training_dataset_path": data.get("training_dataset_path", "data/training_dataset"),
        "production_dataset_path": data.get("production_dataset_path", "data/production_dataset"),
        "target_column": data.get("target_column", "target"),
        "exclude_columns": data.get("exclude_columns", []),
    }


class DataService:
    """Orchestrates loading of training and production data."""

    def __init__(self, loader: DataLoader | None = None) -> None:
        self.loader = loader or DataLoader()

    def _get_csv_file_from_folder(self, folder_path: str) -> Path:
        """
        Find the first CSV file inside the given folder.
        Raises a clear error if no CSV is found.
        """
        folder = Path(folder_path)

        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder_path}\n"
                f"Please create the folder and place a CSV file inside it."
            )

        csv_files = list(folder.glob("*.csv"))

        if not csv_files:
            raise FileNotFoundError(
                f"No CSV file found inside: {folder_path}\n"
                f"Please place at least one .csv file in this folder."
            )

        # Use the first CSV found
        return csv_files[0]

    def load_training_data(self) -> Tuple[Dataset, pd.DataFrame]:
        """
        Load data from the training_dataset folder.
        Used for initial model training and as reference data.
        """
        cfg = _load_data_config()
        folder_path = cfg["training_dataset_path"]
        exclude_cols = cfg["exclude_columns"]

        csv_path = self._get_csv_file_from_folder(folder_path)
        logger.info("Loading TRAINING data from: %s", csv_path)

        dataset, df = self.loader.load_csv(relative_path=str(csv_path), name="training")

        if exclude_cols:
            cols_to_drop = [c for c in exclude_cols if c in df.columns]
            if cols_to_drop:
                df = df.drop(columns=cols_to_drop)
                logger.info("Dropped excluded columns: %s", cols_to_drop)

        return dataset, df

    def load_production_data(self) -> Tuple[Dataset, pd.DataFrame]:
        """
        Load data from the production_dataset folder.
        Used for drift detection and for retraining.
        """
        cfg = _load_data_config()
        folder_path = cfg["production_dataset_path"]
        exclude_cols = cfg["exclude_columns"]

        csv_path = self._get_csv_file_from_folder(folder_path)
        logger.info("Loading PRODUCTION data from: %s", csv_path)

        dataset, df = self.loader.load_csv(relative_path=str(csv_path), name="production")

        if exclude_cols:
            cols_to_drop = [c for c in exclude_cols if c in df.columns]
            if cols_to_drop:
                df = df.drop(columns=cols_to_drop)
                logger.info("Dropped excluded columns: %s", cols_to_drop)

        return dataset, df

    def get_target_column(self) -> str:
        """Return the target column name from config."""
        cfg = _load_data_config()
        return cfg["target_column"]