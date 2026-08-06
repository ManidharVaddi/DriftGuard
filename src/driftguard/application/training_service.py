"""Application service for model training."""

import logging
from typing import Any, Dict, Optional, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

logger = logging.getLogger(__name__)


class TrainingService:
    """Trains classification models on feature-engineered data."""

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        model_type: str = "random_forest",
    ) -> None:
        """
        Args:
            test_size: Fraction of data used for evaluation.
            random_state: Ensures reproducibility.
            model_type: One of "random_forest", "xgboost", "lightgbm".
        """
        self.test_size = test_size
        self.random_state = random_state
        self.model_type = model_type
        self.model: Optional[Any] = None
        self.metrics_: Dict[str, float] = {}

    def _get_model(self):
        """Return an untrained model instance based on model_type."""
        if self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1,
            )
        elif self.model_type == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(
                n_estimators=100,
                random_state=self.random_state,
                eval_metric="logloss",
                use_label_encoder=False,
            )
        elif self.model_type == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(
                n_estimators=100,
                random_state=self.random_state,
            )
        else:
            raise ValueError(
                f"Unsupported model_type: {self.model_type}. "
                "Choose from 'random_forest', 'xgboost', 'lightgbm'."
            )

    def train(
        self,
        df: pd.DataFrame,
        target_column: str = "target",
    ) -> Tuple[Any, Dict[str, float]]:
        """Train a model and return it together with evaluation metrics.

        Args:
            df: Feature-engineered DataFrame that contains the target column.
            target_column: Name of the target column.

        Returns:
            Tuple of (trained_model, metrics_dict)
        """
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in DataFrame")

        X = df.drop(columns=[target_column])
        y = df[target_column]

        # Handle categorical features created in feature engineering (simple approach)
        X = pd.get_dummies(X, drop_first=True)


        # Decide whether we can safely use stratification
        use_stratify = y.nunique() > 1 and len(y) >= y.nunique() * 2

        if not use_stratify:
            logger.warning(
                "Stratification disabled – dataset too small "
                "(rows=%d, classes=%d)", len(y), y.nunique()
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y if use_stratify else None,
        )
        

        model = self._get_model()
        logger.info("Training %s model...", self.model_type)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_score": float(f1_score(y_test, y_pred, average="weighted")),
        }

        self.model = model
        self.metrics_ = metrics

        logger.info(
            "Training complete | model=%s | accuracy=%.4f | f1_score=%.4f",
            self.model_type,
            metrics["accuracy"],
            metrics["f1_score"],
        )
        logger.debug("\n%s", classification_report(y_test, y_pred))

        return model, metrics