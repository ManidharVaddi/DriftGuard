"""Application service for detecting data drift."""

import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

from driftguard.domain.entities import DriftReport
from driftguard.config.settings import settings

logger = logging.getLogger(__name__)


class DriftDetectionService:
    """Detects data drift between a reference and a current dataset."""

    def __init__(self, threshold: float | None = None) -> None:
        """
        Args:
            threshold: Overall drift threshold. 
                       If None, uses the value from config.
        """
        self.threshold = threshold if threshold is not None else settings.drift.threshold



    def detect(
    self,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    target_column: str | None = None,
    generate_report: bool = True,
    report_output_dir: str = "reports",
) -> DriftReport:

         if target_column is None:
            from driftguard.config.settings import settings
            target_column = settings.data.target_column
    
         if reference.empty or current.empty:
             raise ValueError("Reference and current DataFrames must not be empty")

    # Exclude target from feature drift calculation
         feature_columns = [c for c in reference.columns if c != target_column]

         column_mapping = ColumnMapping()
         column_mapping.target = target_column if target_column in reference.columns else None
         column_mapping.numerical_features = [
            c for c in feature_columns
            if pd.api.types.is_numeric_dtype(reference[c])
        ]
         column_mapping.categorical_features = [
            c for c in feature_columns
            if not pd.api.types.is_numeric_dtype(reference[c])
        ]

         report = Report(metrics=[DataDriftPreset()])
         report.run(
            reference_data=reference,
            current_data=current,
            column_mapping=column_mapping,
        )

         result = report.as_dict()
         metrics = result.get("metrics", [])

    # Defaults
         drift_detected = False
         drift_score = 0.0
         n_features_drifted = 0
         feature_drift_scores: Dict[str, float] = {}

         for metric in metrics:
              metric_name = metric.get("metric")
              result_data = metric.get("result", {})

        # Try to get official overall numbers
              if metric_name in ("DatasetDriftMetric", "DataDriftTable"):
                official_drift = bool(result_data.get("dataset_drift", False))
                official_share = float(result_data.get("share_of_drifted_columns", 0.0))
                official_count = int(result_data.get("number_of_drifted_columns", 0))

                # Keep the strongest signal we find
                if official_drift:
                    drift_detected = True
                if official_share > drift_score:
                    drift_score = official_share
                if official_count > n_features_drifted:
                    n_features_drifted = official_count

            # Always extract per-feature scores
              if metric_name == "DataDriftTable":
                drift_by_columns = result_data.get("drift_by_columns", {})
                for col, col_info in drift_by_columns.items():
                    if col == target_column:
                        continue  # never treat target as a feature
                    score = col_info.get("drift_score")
                    if score is None:
                        score = col_info.get("score", 0.0)
                    feature_drift_scores[col] = float(score)

    # Fallback: if Evidently's aggregate is zero, compute our own reliable numbers
         if feature_drift_scores:
            # Count features with meaningful drift (threshold can be tuned)
            significant_features = {
                col: score for col, score in feature_drift_scores.items()
                if score >= 0.1
            }
            n_features_drifted = max(n_features_drifted, len(significant_features))

            if feature_drift_scores:
                computed_score = sum(feature_drift_scores.values()) / len(feature_drift_scores)
                drift_score = max(drift_score, computed_score)

            # Final decision
            if n_features_drifted > 0 or drift_score >= self.threshold:
                drift_detected = True

    # Optional HTML report
         report_path = None
         if generate_report:
            Path(report_output_dir).mkdir(parents=True, exist_ok=True)
            report_path = str(Path(report_output_dir) / "data_drift_report.html")
            report.save_html(report_path)
            logger.info("Evidently report saved to %s", report_path)

         summary = (
            f"Drift detected: {drift_detected} | "
            f"score={drift_score:.3f} | "
            f"features drifted={n_features_drifted} | "
            f"threshold={self.threshold}"
        )
         logger.info(summary)

         return DriftReport(
        drift_detected=drift_detected,
        drift_score=float(drift_score),
        n_features_drifted=n_features_drifted,
        feature_drift_scores=feature_drift_scores,
        report_path=report_path,
        summary=summary,
    )