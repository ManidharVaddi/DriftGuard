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
        """Create new features and return a new DataFrame.

        Args:
            df: Cleaned DataFrame (must contain the expected raw columns).

        Returns:
            DataFrame with original columns + engineered features.
        """
        if df.empty:
            logger.warning("Received empty DataFrame for feature engineering")
            return df.copy()

        result = df.copy()

        # Example engineered features (simple and explainable)
        # 1. Income per age (proxy for earning power)
        if "income" in result.columns and "age" in result.columns:
            result["income_per_age"] = result["income"] / result["age"].clip(lower=1)

        # 2. Score binning (low / medium / high)
        if "score" in result.columns:
            result["score_bin"] = pd.cut(
                result["score"],
                bins=[-float("inf"), 0.5, 0.8, float("inf")],
                labels=["low", "medium", "high"]
            ).astype(str)

        # 3. Age group
        if "age" in result.columns:
            result["age_group"] = pd.cut(
                result["age"],
                bins=[0, 25, 40, 60, 100],
                labels=["young", "adult", "middle", "senior"]
            ).astype(str)

        # Record the final feature columns (excluding target if present)
        self.feature_names_ = [
            col for col in result.columns if col != "target"
        ]

        logger.info(
            "Feature engineering complete | original_cols=%d | final_cols=%d | features=%s",
            df.shape[1],
            result.shape[1],
            self.feature_names_
        )
        return result

    def get_feature_names(self) -> List[str]:
        """Return the list of feature column names after transform."""
        return self.feature_names_