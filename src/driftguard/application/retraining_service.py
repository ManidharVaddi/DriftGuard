"""Application service for model retraining."""

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

from driftguard.application.training_service import TrainingService
from driftguard.domain.entities import DriftReport

logger = logging.getLogger(__name__)


@dataclass
class RetrainResult:
    triggered: bool
    message: str = ""
    new_metrics: Optional[Dict[str, float]] = None
    model: Any = None
    mlflow_run_id: Optional[str] = None


class RetrainingService:
    """Retrain a model on provided current/production data."""

    def __init__(self) -> None:
        self.trainer = TrainingService()

    def retrain(
        self,
        current_data: pd.DataFrame,
        report: Optional[DriftReport] = None,
        target_column: str = "target",
    ) -> RetrainResult:
        try:
            if current_data is None or current_data.empty:
                return RetrainResult(
                    triggered=False,
                    message="Retraining skipped: current data is empty",
                )

            if target_column not in current_data.columns:
                return RetrainResult(
                    triggered=False,
                    message=(
                        f"Retraining failed: target column '{target_column}' "
                        f"not found. Available: {list(current_data.columns)}"
                    ),
                )

            logger.info(
                "Retraining started | rows=%d | target=%s | columns=%s",
                len(current_data),
                target_column,
                list(current_data.columns),
            )

            model, metrics = self.trainer.train(
                current_data,
                target_column=target_column,
            )

            # Optional MLflow logging (safe if MLflow missing/fails)
            run_id = None
            try:
                import mlflow

                with mlflow.start_run(run_name="retrain") as run:
                    for k, v in metrics.items():
                        mlflow.log_metric(k, float(v))
                    mlflow.log_param("target_column", target_column)
                    mlflow.log_param("n_rows", len(current_data))
                    run_id = run.info.run_id
            except Exception as mlflow_exc:
                logger.warning("MLflow logging skipped: %s", mlflow_exc)

            msg = (
                f"Retraining completed | accuracy={metrics.get('accuracy', 0):.4f} | "
                f"f1={metrics.get('f1_score', 0):.4f}"
            )
            logger.info(msg)

            return RetrainResult(
                triggered=True,
                message=msg,
                new_metrics=metrics,
                model=model,
                mlflow_run_id=run_id,
            )

        except Exception as exc:
            logger.exception("Retraining failed")
            return RetrainResult(
                triggered=True,
                message=f"Retraining failed: {exc}",
                new_metrics=None,
                model=None,
                mlflow_run_id=None,
            )