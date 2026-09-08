"""Application service for data-related use cases."""

import logging
from typing import Tuple

import pandas as pd

from driftguard.domain.entities import Dataset
from driftguard.infrastructure.data_loader import DataLoader
from driftguard.config.settings import settings   # ← NEW: we now use settings

logger = logging.getLogger(__name__)


class DataService:
    """Orchestrates loading of reference and production data."""

    def __init__(self, loader: DataLoader | None = None) -> None:
        self.loader = loader or DataLoader()

    def load_reference_data(self) -> Tuple[Dataset, pd.DataFrame]:
        """
        Load the reference dataset defined in configuration.

        ADAPTED:
        - Previously used a hard-coded path from settings.drift.reference_dataset
        - Now uses the new settings.data.dataset_path
        - Also applies exclude_columns from config
        """
        # NEW: read path from the new data config section
        path = settings.data.dataset_path
        logger.info("Loading reference dataset from config: %s", path)

        dataset, df = self.loader.load_csv(relative_path=path, name="reference")

        # NEW: drop unwanted columns if the user listed any in config
        exclude_cols = settings.data.exclude_columns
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

    # NEW helper method – useful for the rest of the system
    def get_target_column(self) -> str:
        """
        Return the target column name from configuration.
        
        This replaces the old hard-coded "target" string that appeared
        in many services.
        """
        return settings.data.target_column