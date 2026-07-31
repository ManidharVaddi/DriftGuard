"""Application service responsible for data validation."""

import logging
from typing import List

import pandas as pd

from driftguard.domain.schemas import DatasetSchema, REFERENCE_SCHEMA

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """Raised when data fails validation."""
    pass


class ValidationService:
    """Validates DataFrames against expected schemas."""

    def validate(self, df: pd.DataFrame, schema: DatasetSchema) -> None:
        """Run all validation checks. Raises ValidationError on failure.

        Args:
            df: The DataFrame to validate.
            schema: The expected schema.

        Raises:
            ValidationError: If any check fails.
        """
        errors: List[str] = []

        # 1. Check required columns exist
        missing = set(schema.required_columns()) - set(df.columns)
        if missing:
            errors.append(f"Missing required columns: {sorted(missing)}")

        # 2. Check for unexpected extra columns (optional but useful)
        extra = set(df.columns) - set(schema.column_names())
        if extra:
            logger.warning("Unexpected columns found: %s", sorted(extra))

        # 3. Check data types for columns that exist
        for col in schema.columns:
            if col.name not in df.columns:
                continue
            actual_dtype = str(df[col.name].dtype)
            if actual_dtype != col.dtype:
                # Allow some flexibility (e.g. int32 vs int64)
                if not (col.dtype.startswith("int") and actual_dtype.startswith("int")):
                    if not (col.dtype.startswith("float") and actual_dtype.startswith("float")):
                        errors.append(
                            f"Column '{col.name}' has dtype '{actual_dtype}', expected '{col.dtype}'"
                        )

        # 4. Check for completely empty DataFrame
        if df.empty:
            errors.append("DataFrame is empty")

        # 5. Basic null check on required columns
        for col_name in schema.required_columns():
            if col_name in df.columns and df[col_name].isnull().any():
                null_count = df[col_name].isnull().sum()
                errors.append(f"Column '{col_name}' contains {null_count} null values")

        if errors:
            error_msg = " | ".join(errors)
            logger.error("Validation failed for schema '%s': %s", schema.name, error_msg)
            raise ValidationError(error_msg)

        logger.info("Validation passed for schema '%s' | rows=%d", schema.name, len(df))