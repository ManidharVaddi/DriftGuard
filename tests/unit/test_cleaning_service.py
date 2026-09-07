import pandas as pd
from driftguard.application.cleaning_service import CleaningService


def test_cleaning_removes_duplicates(sample_df):
    df = pd.concat([sample_df, sample_df.iloc[[0]]], ignore_index=True)
    cleaner = CleaningService(drop_duplicates=True, handle_missing="drop")
    cleaned = cleaner.clean(df)
    assert len(cleaned) == len(sample_df)


def test_cleaning_returns_copy(sample_df):
    cleaner = CleaningService()
    cleaned = cleaner.clean(sample_df)
    assert cleaned is not sample_df