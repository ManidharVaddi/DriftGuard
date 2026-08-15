"""Application service for simulating data drift (improved version).

Important notes:
- Random label flipping is treated as a controlled stress test / label noise.
  It is NOT a faithful general implementation of concept drift.
- Numeric shift is based on standard deviation (more robust than mean × factor).
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DriftSimulationService:
    """Creates a drifted version of a dataset for testing detection logic.

    The original DataFrame is never modified.
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def simulate_data_drift(
        self,
        df: pd.DataFrame,
        features_to_shift: Optional[List[str]] = None,
        shift_magnitude: float = 0.5,
        noise_level: float = 0.05,
        strict: bool = True,
    ) -> pd.DataFrame:
        """
        Apply covariate shift (data drift) to numeric features.

        Shift is defined as:  k × standard_deviation
        This is more robust than mean × factor (especially when mean ≈ 0).

        Args:
            df: Clean reference DataFrame.
            features_to_shift: Which numeric columns to perturb.
                               If None, all numeric columns except target are used.
            shift_magnitude: How many standard deviations to shift the mean (k).
            noise_level: Extra Gaussian noise as fraction of feature std.
            strict: If True, raise error on invalid feature names.
                    If False, only log a warning and skip.

        Returns:
            New DataFrame with drifted features.
        """
        if df.empty:
            raise ValueError("Cannot simulate drift on an empty DataFrame")

        drifted = df.copy()

        # Determine which features to touch
        if features_to_shift is None:
            features_to_shift = [
                col for col in drifted.select_dtypes(include="number").columns
                if col != "target"
            ]

        # Validate requested features
        invalid = [f for f in features_to_shift if f not in drifted.columns]
        if invalid:
            msg = f"Features not found in DataFrame: {invalid}"
            if strict:
                raise ValueError(msg)
            logger.warning(msg)

        features_to_shift = [f for f in features_to_shift if f in drifted.columns]

        for col in features_to_shift:
            if not pd.api.types.is_numeric_dtype(drifted[col]):
                msg = f"Feature '{col}' is not numeric – cannot apply numeric drift"
                if strict:
                    raise ValueError(msg)
                logger.warning(msg)
                continue

            original_mean = drifted[col].mean()
            original_std = drifted[col].std()

            if original_std == 0 or np.isnan(original_std):
                logger.warning(
                    "Feature '%s' has zero or NaN std – skipping drift", col
                )
                continue

            # Robust shift: k × σ
            shift = shift_magnitude * original_std
            drifted[col] = drifted[col] + shift

            # Controlled noise
            noise = self.rng.normal(
                0, original_std * noise_level, size=len(drifted)
            )
            drifted[col] = drifted[col] + noise

            # Basic domain constraint (example: age should stay reasonable)
            if col == "age":
                drifted[col] = drifted[col].clip(lower=0, upper=120)

            logger.info(
                "Applied data drift to '%s' | shift=%.3f (%.1f×σ) | noise_std=%.3f",
                col, shift, shift_magnitude, original_std * noise_level
            )

        return drifted

    def simulate_label_noise(
        self,
        df: pd.DataFrame,
        target_column: str = "target",
        flip_fraction: float = 0.25,
    ) -> pd.DataFrame:
        """
        Controlled label noise / stress test.

        This is useful for testing system robustness, but it is NOT
        a faithful general implementation of concept drift.

        True concept drift means P(Y|X) changes in a structured way.
        Randomly flipping labels mainly injects noise.

        Args:
            df: Input DataFrame.
            target_column: Name of the target column.
            flip_fraction: Fraction of labels to flip (must be between 0 and 1).

        Returns:
            New DataFrame with some labels flipped.
        """
        if df.empty:
            raise ValueError("Cannot simulate label noise on an empty DataFrame")

        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found")

        if not (0.0 <= flip_fraction <= 1.0):
            raise ValueError(
                f"flip_fraction must be between 0 and 1, got {flip_fraction}"
            )

        # Explicit binary check
        unique_targets = set(df[target_column].dropna().unique())
        if unique_targets != {0, 1} and unique_targets != {0.0, 1.0}:
            raise ValueError(
                f"simulate_label_noise currently only supports binary targets {{0, 1}}. "
                f"Found: {unique_targets}"
            )

        drifted = df.copy()
        n_to_flip = int(len(drifted) * flip_fraction)

        if n_to_flip == 0:
            logger.warning(
                "flip_fraction too small for this dataset size – no labels flipped"
            )
            return drifted

        indices = self.rng.choice(drifted.index, size=n_to_flip, replace=False)
        drifted.loc[indices, target_column] = 1 - drifted.loc[indices, target_column]

        logger.info(
            "Applied label noise (stress test) | flipped %d labels (%.1f%%)",
            n_to_flip, flip_fraction * 100
        )
        return drifted

    def create_production_batch(
        self,
        reference_df: pd.DataFrame,
        drift_type: str = "data",
        **kwargs,
    ) -> pd.DataFrame:
        """
        Convenience method to create a production-like batch.

        Args:
            reference_df: Clean reference data.
            drift_type: "data", "label_noise", or "none".
            **kwargs: Extra arguments passed to the specific simulation method.
        """
        if drift_type == "data":
            return self.simulate_data_drift(reference_df, **kwargs)
        elif drift_type == "label_noise":
            return self.simulate_label_noise(reference_df, **kwargs)
        elif drift_type == "none":
            logger.info("No drift applied – returning copy of reference data")
            return reference_df.copy()
        else:
            raise ValueError(
                f"Unknown drift_type '{drift_type}'. "
                "Use 'data', 'label_noise', or 'none'."
            )