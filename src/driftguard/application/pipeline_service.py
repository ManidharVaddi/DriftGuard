"""End-to-end orchestration of the DriftGuard pipeline."""

import logging
from dataclasses import dataclass
from typing import Optional

from driftguard.application.data_service import DataService
from driftguard.application.cleaning_service import CleaningService
from driftguard.application.feature_engineering_service import FeatureEngineeringService
from driftguard.application.drift_detection_service import DriftDetectionService
from driftguard.application.monitoring_service import MonitoringService
from driftguard.application.alert_service import AlertService
from driftguard.domain.entities import DriftReport, Alert

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Structured result of a full pipeline run."""
    success: bool
    drift_report: Optional[DriftReport] = None
    alert: Optional[Alert] = None
    message: str = ""
    reference_shape: Optional[tuple] = None
    current_shape: Optional[tuple] = None


class PipelineService:
    """Orchestrates Drift Detection between training and production data."""

    def __init__(self) -> None:
        self.data_service = DataService()
        self.cleaner = CleaningService()
        self.fe_service = FeatureEngineeringService()
        self.detector = DriftDetectionService()
        self.monitor = MonitoringService()
        self.alerter = AlertService()

    def run_drift_detection(self, generate_report: bool = True) -> PipelineResult:
        """
        Compare training_dataset (reference) vs production_dataset (current).
        This is the main drift detection operation.
        """
        try:
            logger.info("=== Drift Detection Started ===")

            # 1. Load Training data (Reference)
            _, train_raw = self.data_service.load_training_data()
            target_col = self.data_service.get_target_column()

            if target_col not in train_raw.columns:
                raise ValueError(
                    f"Target column '{target_col}' not found in training data.\n"
                    f"Available columns: {list(train_raw.columns)}"
                )

            train_clean = self.cleaner.clean(train_raw)
            reference = self.fe_service.transform(train_clean)
            logger.info("Training (reference) data ready | shape=%s", reference.shape)

            # 2. Load Production data (Current)
            _, prod_raw = self.data_service.load_production_data()

            if target_col not in prod_raw.columns:
                raise ValueError(
                    f"Target column '{target_col}' not found in production data.\n"
                    f"Available columns: {list(prod_raw.columns)}"
                )

            prod_clean = self.cleaner.clean(prod_raw)
            current = self.fe_service.transform(prod_clean)
            logger.info("Production (current) data ready | shape=%s", current.shape)

            # 3. Detect drift
            report = self.detector.detect(
                reference=reference,
                current=current,
                target_column=target_col,
                generate_report=generate_report,
            )
            logger.info("Drift detection finished | %s", report.summary)

            # 4. Record monitoring
            dataset_name = self.data_service.get_selected_dataset()
            self.monitor.record_drift(
                    report,
                    extra={
                        "pipeline_run": True,
                        "mode": "drift_detection",
                        "dataset": dataset_name,
                        "reference_source": "training_datasets",
                        "current_source": "production_datasets",
                    },
                )

            # 5. Raise alert if needed
            alert = self.alerter.evaluate(report)

            logger.info("=== Drift Detection Completed Successfully ===")

            return PipelineResult(
                success=True,
                drift_report=report,
                alert=alert,
                message="Drift detection completed successfully",
                reference_shape=reference.shape,
                current_shape=current.shape,
            )

        except Exception as exc:
            logger.exception("Drift detection failed")
            return PipelineResult(
                success=False,
                message=f"Drift detection failed: {exc}",
            )