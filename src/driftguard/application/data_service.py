"""Application service for data-related use cases."""

import logging
from typing import Tuple

import pandas as pd

from driftguard.domain.entities import Dataset
from driftguard.infrastructure.data_loader import DataLoader
from driftguard.config.settings import settings

logger = logging.getLogger(__name__)


class DataService:
    """Orchestrates loading of reference and production data."""

    def __init__(self, loader: DataLoader | None = None) -> None:
        self.loader = loader or DataLoader()

    def load_reference_data(self) -> Tuple[Dataset, pd.DataFrame]:
        """Load the reference dataset defined in configuration."""
        path = settings.drift.reference_dataset
        logger.info("Loading reference dataset from config: %s", path)
        return self.loader.load_csv(relative_path=path, name="reference")

    def load_production_data(self, path: str) -> Tuple[Dataset, pd.DataFrame]:
        """Load a production / current dataset from a given path."""
        logger.info("Loading production dataset: %s", path)
        return self.loader.load_csv(relative_path=path, name="production")