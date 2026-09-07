import pytest
import pandas as pd
from pathlib import Path


@pytest.fixture
def sample_df():
    """Small deterministic DataFrame used across tests."""
    return pd.DataFrame({
        "age": [25, 32, 45, 28, 35],
        "income": [50000, 62000, 78000, 51000, 67000],
        "score": [0.8, 0.6, 0.9, 0.7, 0.75],
        "target": [0, 1, 0, 1, 0],
    })