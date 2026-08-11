"""Application service for model explainability using SHAP."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


class ExplainabilityService:
    """Generates SHAP explanations for tree-based models."""

    def __init__(self) -> None:
        self.explainer: Optional[shap.TreeExplainer] = None
        self.feature_names: List[str] = []

    def create_explainer(self, model: Any, feature_names: List[str]) -> None:
        """
        Create a TreeExplainer for the given model.

        Args:
            model: Trained tree-based model (RandomForest, XGBoost, LightGBM)
            feature_names: List of feature column names used during training
        """
        self.explainer = shap.TreeExplainer(model)
        self.feature_names = feature_names
        logger.info("SHAP TreeExplainer created for %d features", len(feature_names))

    def explain(self, X: pd.DataFrame, max_samples: int = 100,) -> Tuple[np.ndarray, Dict[str, float]]:
        if self.explainer is None:
           raise RuntimeError("Explainer not created. Call create_explainer() first.")

    # Keep only the features the model expects
        X_explain = X[self.feature_names].copy()

        if len(X_explain) > max_samples:
            X_explain = X_explain.sample(n=max_samples, random_state=42)
            logger.info("Sampled %d rows for SHAP computation", max_samples)

        shap_values = self.explainer.shap_values(X_explain)

    # --- Robust handling of different SHAP output shapes ---
        if isinstance(shap_values, list):
            # List of arrays (one per class) → take positive class
            shap_values = shap_values[1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            # Shape: (n_samples, n_features, n_classes) → take positive class
            shap_values = shap_values[:, :, 1]

        # Now shap_values should be (n_samples, n_features)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)

        # Final safety: force 1D
        mean_abs_shap = np.asarray(mean_abs_shap).flatten()

        if len(mean_abs_shap) != len(self.feature_names):
            raise ValueError(
                f"SHAP values length ({len(mean_abs_shap)}) "
                f"does not match number of features ({len(self.feature_names)})"
            )

        global_importance = {
            name: float(score)
            for name, score in zip(self.feature_names, mean_abs_shap)
        }

        # Sort by importance (highest first)
        global_importance = dict(
            sorted(global_importance.items(), key=lambda x: x[1], reverse=True)
        )

        logger.info(
            "SHAP explanation complete | samples=%d | top_feature=%s",
            len(X_explain),
            next(iter(global_importance)),
        )
        return shap_values, global_importance

    def get_top_features(self, global_importance: Dict[str, float], top_n: int = 5) -> List[str]:
            
            """Return the names of the top-N most important features."""
            return list(global_importance.keys())[:top_n]