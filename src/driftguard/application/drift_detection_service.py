"""Application service for data drift detection using Evidently."""

import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from driftguard.domain.entities import DriftReport
from driftguard.config.settings import settings

logger = logging.getLogger(__name__)


class DriftDetectionService:
    """Compare reference (training) vs current (production) data for drift."""

    def __init__(self, threshold: Optional[float] = None) -> None:
        self.threshold = float(
            threshold if threshold is not None else settings.drift.threshold
        )

    def detect(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        generate_report: bool = True,
        report_output_dir: str = "reports",
        target_column: str | None = None,
    ) -> DriftReport:
        """
        Run data drift detection.

        Final drift decision is True if ANY of these hold:
        1) Evidently overall dataset drift is True
        2) overall drift score >= threshold
        3) drifted feature count >= min_drifted_features
        """
        if reference is None or current is None or reference.empty or current.empty:
            raise ValueError("Reference and current data must be non-empty DataFrames")

        target_col = target_column or settings.data.target_column
        exclude_cols = set(settings.data.exclude_columns or [])
        if target_col:
            exclude_cols.add(target_col)

        ref = reference.copy()
        cur = current.copy()

        common_cols = [c for c in ref.columns if c in cur.columns]
        if not common_cols:
            raise ValueError("No common columns between reference and current data")

        ref = ref[common_cols]
        cur = cur[common_cols]

        feature_cols = [c for c in common_cols if c not in exclude_cols]
        if not feature_cols:
            raise ValueError("No feature columns left after applying excludes/target")

        ref_features = ref[feature_cols]
        cur_features = cur[feature_cols]

        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
        from evidently import ColumnMapping

        column_mapping = ColumnMapping()
        column_mapping.target = None
        column_mapping.prediction = None
        column_mapping.numerical_features = [
            c for c in feature_cols if pd.api.types.is_numeric_dtype(ref_features[c])
        ]
        column_mapping.categorical_features = [
            c for c in feature_cols if c not in column_mapping.numerical_features
        ]

        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=ref_features,
            current_data=cur_features,
            column_mapping=column_mapping,
        )

        result = report.as_dict()
        feature_drift_scores: Dict[str, float] = {}
        evidently_flag = False
        drift_score = 0.0

        metrics = result.get("metrics", []) if isinstance(result, dict) else []
        for metric in metrics:
            metric_result = metric.get("result", {}) if isinstance(metric, dict) else {}

            if "dataset_drift" in metric_result:
                evidently_flag = bool(metric_result.get("dataset_drift", False))

            share = metric_result.get("share_of_drifted_columns")
            if share is not None:
                try:
                    drift_score = max(drift_score, float(share))
                except (TypeError, ValueError):
                    pass

            drift_by_columns = metric_result.get("drift_by_columns") or {}
            if isinstance(drift_by_columns, dict):
                for col_name, col_info in drift_by_columns.items():
                    if not isinstance(col_info, dict):
                        continue
                    score = col_info.get("drift_score")
                    if score is None:
                        score = 1.0 if col_info.get("drift_detected") else 0.0
                    try:
                        feature_drift_scores[str(col_name)] = float(score)
                    except (TypeError, ValueError):
                        continue

        if feature_drift_scores and drift_score <= 0:
            drift_score = sum(feature_drift_scores.values()) / len(feature_drift_scores)

        threshold = float(self.threshold)
        min_feats = int(getattr(settings.drift, "min_drifted_features", 3))

        n_features_drifted = sum(
            1 for s in feature_drift_scores.values() if s >= threshold
        )









        threshold = float(self.threshold)
        min_feats = int(getattr(settings.drift, "min_drifted_features", 3))

        n_features_drifted = sum(
            1 for s in feature_drift_scores.values() if s >= threshold
        )

        # Primary rule: threshold / Evidently
        # Secondary: many features drifted
        drift_detected = bool(
            evidently_flag
            or (drift_score >= threshold)
            or (n_features_drifted >= min_feats)
        )

        # Retrain recommendation is stricter: threshold must be crossed
        # (used by dashboard; detection flag can still warn)
        retrain_recommended = bool(
            evidently_flag or (drift_score >= threshold)
        )

        summary = (
            f"Drift detected: {drift_detected} | "
            f"retrain_recommended: {retrain_recommended} | "
            f"score={drift_score:.3f} | "
            f"features drifted={n_features_drifted} | "
            f"threshold={threshold} | "
            f"evidently={evidently_flag}"
        )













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
            f"threshold={threshold} | "
            f"min_features={min_feats} | "
            f"evidently={evidently_flag}"
        )
        logger.info(summary)

        return DriftReport(
            drift_detected=drift_detected,
            drift_score=float(drift_score),
            n_features_drifted=int(n_features_drifted),
            feature_drift_scores=feature_drift_scores,
            report_path=report_path,
            summary=summary,
        )