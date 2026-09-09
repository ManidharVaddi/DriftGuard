"""Application service for feature engineering."""

import logging
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineeringService:
    """Applies deterministic feature transformations.

    The exact same transformations must be applied to both
    reference and production data.
    """

    def __init__(self) -> None:
        self.feature_names_: List[str] = []

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Basic feature preparation.

        changed: removed all hard-coded feature logic (age, income, score).
        now this service works with any dataset.
        it only prepares the data and records feature names.
        """
        if df.empty:
            logger.warning("Received empty DataFrame for feature engineering")
            return df.copy()

        result = df.copy()

        # get target column from config
        from driftguard.config.settings import settings
        target_col = settings.data.target_column

        # just record which columns are features (everything except target)
        self.feature_names_ = [
            col for col in result.columns if col != target_col
        ]

        logger.info(
            "Feature engineering complete (generic mode) | columns=%d | features=%s",
            result.shape[1],
            self.feature_names_
        )
        return result

    def get_feature_names(self) -> List[str]:
        """Return the list of feature column names after transform."""
        return self.feature_names_