"""End-to-end orchestration of the DriftGuard pipeline."""

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

from driftguard.application.data_service import DataService
from driftguard.application.cleaning_service import CleaningService
from driftguard.application.feature_engineering_service import FeatureEngineeringService
from driftguard.application.drift_simulation_service import DriftSimulationService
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
    """Orchestrates the full DriftGuard flow."""

    def __init__(self) -> None:
        self.data_service = DataService()
        self.cleaner = CleaningService()
        self.fe_service = FeatureEngineeringService()
        self.simulator = DriftSimulationService(random_state=42)
        self.detector = DriftDetectionService()
        self.monitor = MonitoringService()
        self.alerter = AlertService()

    def run(
        self,
        drift_type: str = "data",
        shift_magnitude: float = 0.8,
        features_to_shift: Optional[list] = None,
        generate_report: bool = True,
    ) -> PipelineResult:
        """
        Execute the full pipeline:

        Load reference → Validate → Clean → Feature Engineer →
        Simulate production data → Detect drift → Record monitoring → Raise alert
        """
        try:
            logger.info("=== DriftGuard Pipeline Started ===")

                    # 1. Load & prepare reference data
            _, raw_df = self.data_service.load_reference_data()

            # changed: basic validation only
            # we check that the target column from config exists
            # instead of forcing the old hard-coded REFERENCE_SCHEMA
                    # get target column fresh from config
            from driftguard.application.data_service import DataService
            target_col = DataService().get_target_column()

            if target_col not in raw_df.columns:
                raise ValueError(
                    f"Target column '{target_col}' not found in the dataset.\n"
                    f"Available columns: {list(raw_df.columns)}\n"
                    f"Please check the Target Column in the dashboard and click Apply."
                )

            if raw_df.empty:
                raise ValueError("Dataset is empty")

            logger.info("Basic validation passed | target='%s' | columns=%s", target_col, list(raw_df.columns))

            cleaned = self.cleaner.clean(raw_df)
            reference = self.fe_service.transform(cleaned)
            logger.info("Reference data prepared | shape=%s", reference.shape)

            # 2. Create current (production) data
            if features_to_shift is None:
                from driftguard.config.settings import settings
                target_col = settings.data.target_column
                features_to_shift = [
                    col for col in reference.select_dtypes(include="number").columns
                    if col != target_col
                ]
                logger.info("Auto-selected features to shift: %s", features_to_shift)

            current = self.simulator.create_production_batch(
                reference,
                drift_type=drift_type,
                features_to_shift=features_to_shift,
                shift_magnitude=shift_magnitude,
            )
            logger.info("Current data created | shape=%s | drift_type=%s", current.shape, drift_type)

            # 3. Detect drift
            report = self.detector.detect(
                reference=reference,
                current=current,
                generate_report=generate_report,
            )
            logger.info("Drift detection finished | %s", report.summary)

            # 4. Record in monitoring
            self.monitor.record_drift(
                report,
                extra={"pipeline_run": True, "drift_type": drift_type},
            )

            # 5. Evaluate and raise alert if needed
            alert = self.alerter.evaluate(report)

            logger.info("=== DriftGuard Pipeline Completed Successfully ===")

            return PipelineResult(
                success=True,
                drift_report=report,
                alert=alert,
                message="Pipeline completed successfully",
                reference_shape=reference.shape,
                current_shape=current.shape,
            )

        except Exception as exc:
            logger.exception("Pipeline failed")
            return PipelineResult(
                success=False,
                message=f"Pipeline failed: {exc}",
            )