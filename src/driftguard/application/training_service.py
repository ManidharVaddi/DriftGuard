"""Application service for model training (classification + regression)."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class TrainingService:
    """Train a model and return metrics for classification or regression."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42) -> None:
        self.test_size = test_size
        self.random_state = random_state
        self.label_encoder: Optional[LabelEncoder] = None
        self.task_type: str = "classification"

    def train(
        self,
        df: pd.DataFrame,
        target_column: str,
        task_type: Optional[str] = None,
    ) -> Tuple[object, Dict[str, float]]:
        """
        Train on df and return (model, metrics).

        task_type:
          - "classification" (default)
          - "regression"
        If task_type is None, inferred from target dtype / cardinality.
        """
        if df is None or df.empty:
            raise ValueError("Training dataframe is empty")

        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found. "
                f"Available columns: {list(df.columns)}"
            )

        data = df.copy()
        data = data.dropna(subset=[target_column])
        if data.empty:
            raise ValueError(
                f"No rows left after dropping NA in target '{target_column}'."
            )

        y_raw = data[target_column]
        X = data.drop(columns=[target_column])

        resolved_task = (task_type or "").strip().lower()
        if resolved_task not in {"classification", "regression"}:
            resolved_task = self._infer_task_type(y_raw)
        self.task_type = resolved_task

        # Features: one-hot + fillna (same for both tasks)
        X = pd.get_dummies(X, drop_first=True)
        X = X.fillna(0)

        if len(X) == 0:
            raise ValueError("Feature matrix is empty after preprocessing")
        if len(X) < 5:
            raise ValueError(
                f"Not enough rows to train (n_samples={len(X)}). Need at least 5."
            )

        if self.task_type == "regression":
            return self._train_regression(X, y_raw)
        return self._train_classification(X, y_raw)

    def _infer_task_type(self, y: pd.Series) -> str:
        """Fallback when task_type is not passed."""
        if not pd.api.types.is_numeric_dtype(y):
            return "classification"
        nunique = int(y.nunique(dropna=True))
        # Many distinct numeric values -> regression
        if nunique > 15:
            return "regression"
        return "classification"

    def _train_classification(
        self, X: pd.DataFrame, y_raw: pd.Series
    ) -> Tuple[object, Dict[str, float]]:
        self.label_encoder = None
        if pd.api.types.is_numeric_dtype(y_raw):
            y = y_raw
        else:
            self.label_encoder = LabelEncoder()
            y = pd.Series(
                self.label_encoder.fit_transform(y_raw.astype(str)),
                index=y_raw.index,
            )

        n_classes = int(pd.Series(y).nunique())
        use_stratify = n_classes > 1 and all(pd.Series(y).value_counts() >= 2)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y if use_stratify else None,
        )

        if len(X_train) == 0 or len(X_test) == 0:
            raise ValueError("Train/test split produced empty set")

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = {
            "task_type": 0.0,  # 0 = classification (numeric-friendly registry)
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_score": float(f1_score(y_test, y_pred, average="weighted")),
            "n_samples": float(len(X)),
            "n_features": float(X.shape[1]),
            "n_classes": float(n_classes),
        }

        logger.info(
            "Classification training finished | accuracy=%.4f | f1=%.4f | n=%d",
            metrics["accuracy"],
            metrics["f1_score"],
            len(X),
        )
        return model, metrics

    def _train_regression(
        self, X: pd.DataFrame, y_raw: pd.Series
    ) -> Tuple[object, Dict[str, float]]:
        y = pd.to_numeric(y_raw, errors="coerce")
        mask = y.notna()
        X = X.loc[mask]
        y = y.loc[mask]

        if len(X) < 5:
            raise ValueError(
                f"Not enough numeric target rows for regression (n={len(X)})."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        if len(X_train) == 0 or len(X_test) == 0:
            raise ValueError("Train/test split produced empty set")

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=self.random_state,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = float(mean_squared_error(y_test, y_pred))
        rmse = mse ** 0.5
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        metrics = {
            "task_type": 1.0,  # 1 = regression
            "rmse": rmse,
            "mae": mae,
            "r2_score": r2,
            "n_samples": float(len(X)),
            "n_features": float(X.shape[1]),
        }

        logger.info(
            "Regression training finished | rmse=%.4f | mae=%.4f | r2=%.4f | n=%d",
            rmse,
            mae,
            r2,
            len(X),
        )
        return model, metrics