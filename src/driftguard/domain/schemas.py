"""Expected data schemas for DriftGuard.

These are pure Python definitions with no external dependencies.
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ColumnSchema:
    """Definition of a single column."""
    name: str
    dtype: str          # e.g. "int64", "float64", "object"
    required: bool = True


@dataclass(frozen=True)
class DatasetSchema:
    """Full schema for a dataset."""
    name: str
    columns: List[ColumnSchema]

    def column_names(self) -> List[str]:
        return [col.name for col in self.columns]

    def required_columns(self) -> List[str]:
        return [col.name for col in self.columns if col.required]


# Example schema for our sample data (we will make this configurable later)
REFERENCE_SCHEMA = DatasetSchema(
    name="reference",
    columns=[
        ColumnSchema(name="age", dtype="int64"),
        ColumnSchema(name="income", dtype="int64"),
        ColumnSchema(name="score", dtype="float64"),
        ColumnSchema(name="target", dtype="int64"),
    ]
)