"""Load registered artifacts and run inference."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

from src.driftguard.application.model_artifact_service import load_model_artifact
from src.driftguard.infrastructure.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


class PredictionService:
    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or ModelRegistry()

    def predict(
        self,
        dataset: str,
        instances: List[Dict[str, Any]],
        task_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not instances:
            raise ValueError("instances must be a non-empty list")

        current = self.registry.get_current(dataset=dataset)
        if not current:
            raise FileNotFoundError(
                f"No registered model for dataset '{dataset}'. "
                "Train/retrain and ACCEPT a model first."
            )

        art_path = current.get("artifact_path")
        if not art_path:
            # Fallback: conventional path models/{task}/{dataset}/{version}.joblib
            version_id = current.get("version_id") or current.get("id")
            task = task_type or current.get("task_type") or "classification"
            from driftguard.application.model_artifact_service import artifact_path

            candidate = artifact_path(dataset, str(version_id), str(task))
            if candidate.exists():
                art_path = str(candidate)
            else:
                raise FileNotFoundError(
                    f"No artifact_path on registry entry and file missing: {candidate}"
                )

        payload = load_model_artifact(art_path)
        model = payload["model"]
        feature_columns: List[str] = list(payload.get("feature_columns") or [])
        resolved_task = payload.get("task_type") or task_type or "classification"
        label_encoder = payload.get("label_encoder")

        X = pd.DataFrame(instances)
        # Match training preprocessing: get_dummies + align columns
        X = pd.get_dummies(X, drop_first=True)
        X = X.fillna(0)

        if feature_columns:
            for col in feature_columns:
                if col not in X.columns:
                    X[col] = 0
            X = X[feature_columns]
        else:
            # last resort: use model attribute
            names = getattr(model, "feature_names_in_", None)
            if names is not None:
                for col in names:
                    if col not in X.columns:
                        X[col] = 0
                X = X[list(names)]

        preds = model.predict(X)

        if resolved_task == "classification" and label_encoder is not None:
            try:
                labels = label_encoder.inverse_transform(preds)
                predictions: List[Any] = [str(x) for x in labels]
            except Exception:
                predictions = [self._to_jsonable(p) for p in preds]
        else:
            predictions = [self._to_jsonable(p) for p in preds]

        return {
            "dataset": dataset,
            "task_type": resolved_task,
            "model_version": current.get("version_id") or current.get("id"),
            "n_predictions": len(predictions),
            "predictions": predictions,
        }

    @staticmethod
    def _to_jsonable(v: Any) -> Any:
        try:
            if hasattr(v, "item"):
                return v.item()
        except Exception:
            pass
        if isinstance(v, (float, int, str, bool)) or v is None:
            return v
        return float(v) if hasattr(v, "__float__") else str(v)