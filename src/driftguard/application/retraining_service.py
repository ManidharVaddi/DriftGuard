"""Application service for automated model retraining."""

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from driftguard.application.training_service import TrainingService
from driftguard.infrastructure.mlflow_tracker import MLflowTracker
from driftguard.domain.entities import DriftReport

logger = logging.getLogger(__name__)


@dataclass
class RetrainResult:
    """Result of a retraining run."""
    triggered: bool
    reason: str
    new_model: Any = None
    new_metrics: Optional[Dict[str, float]] = None
    mlflow_run_id: Optional[str] = None
    message: str = ""


class RetrainingService:
    """Decides whether to retrain and performs the retraining."""

    def __init__(
        self,
        drift_threshold: float = 0.15,
        model_type: str = "random_forest",
    ) -> None:
        self.drift_threshold = drift_threshold
        self.model_type = model_type
        self.trainer = TrainingService(model_type=model_type)
        self.tracker = MLflowTracker()

    def should_retrain(self, report: DriftReport) -> bool:
        """Simple rule: retrain if drift is detected or score exceeds threshold."""
        return report.drift_detected or report.drift_score >= self.drift_threshold

    def retrain(
        self,
        current_data: pd.DataFrame,
        report: DriftReport,
        target_column: str | None = None,
    ) -> RetrainResult:
        """
        Retrain a model on the current data if drift is significant.

        Args:
            current_data: The newer data (already cleaned + feature-engineered).
            report: The DriftReport that triggered this decision.
            target_column: Name of the target column.

        Returns:
            RetrainResult with details of what happened.
        """

        if target_column is None:
            from driftguard.config.settings import settings
            target_column = settings.data.target_column

        if not self.should_retrain(report):
            msg = (
                f"No retraining needed | drift_score={report.drift_score:.3f} "
                f"< threshold={self.drift_threshold}"
            )
            logger.info(msg)
            return RetrainResult(
                triggered=False,
                reason="Drift below threshold",
                message=msg,
            )

        logger.info(
            "Retraining triggered | drift_score=%.3f | features_drifted=%d",
            report.drift_score, report.n_features_drifted
        )

        try:
            # Train new model on current data
            new_model, new_metrics = self.trainer.train(
                current_data,
                target_column=target_column,
            )

            # Log to MLflow
            X_sample = current_data.drop(columns=[target_column], errors="ignore")
            # Handle categorical columns the same way TrainingService does
            X_sample = pd.get_dummies(X_sample, drop_first=True)

            run_id = self.tracker.log_training_run(
                model=new_model,
                params={
                    "model_type": self.model_type,
                    "trigger": "drift",
                    "drift_score": report.drift_score,
                    "n_features_drifted": report.n_features_drifted,
                    "retrain": True,
                },
                metrics=new_metrics,
                X_sample=X_sample.head(5),
                run_name="retrain_on_drift",
            )

            msg = (
                f"Retraining completed | accuracy={new_metrics.get('accuracy', 0):.4f} "
                f"| f1={new_metrics.get('f1_score', 0):.4f} | run_id={run_id}"
            )
            logger.info(msg)

            return RetrainResult(
                triggered=True,
                reason="Drift above threshold",
                new_model=new_model,
                new_metrics=new_metrics,
                mlflow_run_id=run_id,
                message=msg,
            )

        except Exception as exc:
            logger.exception("Retraining failed")
            return RetrainResult(
                triggered=True,
                reason="Drift above threshold but retraining failed",
                message=f"Retraining failed: {exc}",
            )