"""Application service responsible for data cleaning."""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class CleaningService:
    """Applies deterministic cleaning steps to a DataFrame.

    The same cleaning logic must be used for both reference and production data
    so that drift detection remains fair.
    """

    def __init__(
        self,
        drop_duplicates: bool = True,
        handle_missing: str = "drop",  # options: "drop" | "fill_mean" | "fill_median"
    ) -> None:
        """
        Args:
            drop_duplicates: Whether to remove exact duplicate rows.
            handle_missing: Strategy for missing values.
        """
        if handle_missing not in {"drop", "fill_mean", "fill_median"}:
            raise ValueError(
                f"Unsupported handle_missing strategy: {handle_missing}. "
                "Choose from 'drop', 'fill_mean', 'fill_median'."
            )
        self.drop_duplicates = drop_duplicates
        self.handle_missing = handle_missing

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply cleaning steps and return a new DataFrame.

        Args:
            df: Input DataFrame (should already be validated).

        Returns:
            Cleaned DataFrame (a copy – original is never mutated).
        """
        if df.empty:
            logger.warning("Received empty DataFrame for cleaning")
            return df.copy()

        cleaned = df.copy()
        original_rows = len(cleaned)

        # 1. Remove exact duplicates
        if self.drop_duplicates:
            before = len(cleaned)
            cleaned = cleaned.drop_duplicates()
            removed = before - len(cleaned)
            if removed > 0:
                logger.info("Removed %d duplicate rows", removed)

        # 2. Handle missing values
        if cleaned.isnull().any().any():
            null_counts = cleaned.isnull().sum()
            null_counts = null_counts[null_counts > 0]
            logger.info("Missing values detected:\n%s", null_counts.to_string())

            if self.handle_missing == "drop":
                cleaned = cleaned.dropna()
                logger.info("Dropped rows with any missing values")
            elif self.handle_missing == "fill_mean":
                numeric_cols = cleaned.select_dtypes(include="number").columns
                cleaned[numeric_cols] = cleaned[numeric_cols].fillna(
                    cleaned[numeric_cols].mean()
                )
                logger.info("Filled numeric missing values with column mean")
            elif self.handle_missing == "fill_median":
                numeric_cols = cleaned.select_dtypes(include="number").columns
                cleaned[numeric_cols] = cleaned[numeric_cols].fillna(
                    cleaned[numeric_cols].median()
                )
                logger.info("Filled numeric missing values with column median")

        final_rows = len(cleaned)
        logger.info(
            "Cleaning complete | original_rows=%d | final_rows=%d | rows_removed=%d",
            original_rows,
            final_rows,
            original_rows - final_rows,
        )
        return cleaned