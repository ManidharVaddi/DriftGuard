"""Infrastructure adapter for MLflow experiment tracking."""

import logging
from typing import Any, Dict, Optional

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

from driftguard.config.settings import settings

logger = logging.getLogger(__name__)


class MLflowTracker:
    """Handles all interaction with MLflow Tracking Server."""

    def __init__(self) -> None:
        mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
        mlflow.set_experiment(settings.mlflow.experiment_name)
        logger.info(
            "MLflow tracker initialized | tracking_uri=%s | experiment=%s",
            settings.mlflow.tracking_uri,
            settings.mlflow.experiment_name,
        )

    def start_run(self, run_name: Optional[str] = None):
        """Context manager style run (use with `with`)."""
        return mlflow.start_run(run_name=run_name)

    def log_training_run(
        self,
        model: Any,
        params: Dict[str, Any],
        metrics: Dict[str, float],
        X_sample: Any = None,
        run_name: Optional[str] = None,
    ) -> str:
        """
        Log a complete training run.

        Returns:
            The MLflow run_id
        """
        with mlflow.start_run(run_name=run_name) as run:
            # 1. Parameters
            for key, value in params.items():
                mlflow.log_param(key, value)

            # 2. Metrics
            for key, value in metrics.items():
                mlflow.log_metric(key, value)

            # 3. Model
            if X_sample is not None:
                signature = infer_signature(X_sample, model.predict(X_sample))
                mlflow.sklearn.log_model(model, "model", signature=signature)
            else:
                mlflow.sklearn.log_model(model, "model")

            run_id = run.info.run_id
            logger.info("Logged training run | run_id=%s | metrics=%s", run_id, metrics)
            return run_id