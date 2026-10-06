"""Application service for model training."""

import logging
from typing import Dict, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class TrainingService:
    """Train a classification model and return metrics."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42) -> None:
        self.test_size = test_size
        self.random_state = random_state

    def train(
        self,
        df: pd.DataFrame,
        target_column: str,
    ) -> Tuple[object, Dict[str, float]]:
        """
        Train on df and return (model, metrics).

        Supports:
        - numeric targets (0/1, etc.)
        - string targets (Iris species, etc.) via LabelEncoder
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
                f"No rows left after dropping NA in target '{target_column}'. "
                "Check target column name and values."
            )

        y_raw = data[target_column]
        X = data.drop(columns=[target_column])

        # Encode non-numeric labels (Iris species, etc.)
        self.label_encoder = None
        if pd.api.types.is_numeric_dtype(y_raw):
            y = y_raw
        else:
            self.label_encoder = LabelEncoder()
            y = pd.Series(
                self.label_encoder.fit_transform(y_raw.astype(str)),
                index=y_raw.index,
            )

        # Simple feature encoding
        X = pd.get_dummies(X, drop_first=True)
        X = X.fillna(0)

        if len(X) == 0:
            raise ValueError("Feature matrix is empty after preprocessing")

        if len(X) < 5:
            raise ValueError(
                f"Not enough rows to train (n_samples={len(X)}). Need at least 5."
            )

        n_classes = int(pd.Series(y).nunique())
        use_stratify = n_classes > 1 and all(
            pd.Series(y).value_counts() >= 2
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y if use_stratify else None,
        )

        if len(X_train) == 0 or len(X_test) == 0:
            raise ValueError(
                f"Train/test split produced empty set "
                f"(n_samples={len(X)}, test_size={self.test_size})"
            )

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_score": float(f1_score(y_test, y_pred, average="weighted")),
            "n_samples": float(len(X)),
            "n_features": float(X.shape[1]),
            "n_classes": float(n_classes),
        }

        logger.info(
            "Training finished | accuracy=%.4f | f1=%.4f | n_samples=%d | classes=%d",
            metrics["accuracy"],
            metrics["f1_score"],
            len(X),
            n_classes,
        )
        return model, metrics