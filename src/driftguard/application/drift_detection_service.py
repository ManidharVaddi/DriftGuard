"""Drift detection using Evidently. Dashboard must match the HTML report."""

import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.pipeline.column_mapping import ColumnMapping
from evidently.report import Report

from driftguard.domain.entities import DriftReport
from driftguard.config.settings import settings

logger = logging.getLogger(__name__)


class DriftDetectionService:
    def __init__(self, threshold: Optional[float] = None) -> None:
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
            from driftguard.application.data_service import DataService
            target_column = DataService().get_target_column()

        if reference.empty or current.empty:
            raise ValueError("Reference and current DataFrames must not be empty")

        feature_columns = [c for c in reference.columns if c != target_column]
        if not feature_columns:
            raise ValueError("No feature columns left after excluding the target")

        column_mapping = ColumnMapping()
        column_mapping.target = target_column if target_column in reference.columns else None
        column_mapping.prediction = None
        column_mapping.numerical_features = [
            c for c in feature_columns if pd.api.types.is_numeric_dtype(reference[c])
        ]
        column_mapping.categorical_features = [
            c for c in feature_columns if c not in column_mapping.numerical_features
        ]

        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=reference,
            current_data=current,
            column_mapping=column_mapping,
        )

        payload = report.as_dict()
        drift_detected = False
        drift_score = 0.0
        n_features_drifted = 0
        feature_drift_scores: Dict[str, float] = {}

        for metric in payload.get("metrics", []):
            metric_name = metric.get("metric") or metric.get("metric_name") or ""
            result = metric.get("result") or {}

            if metric_name in ("DatasetDriftMetric", "DataDriftPreset"):
                if "dataset_drift" in result:
                    drift_detected = bool(result.get("dataset_drift"))
                if result.get("share_of_drifted_columns") is not None:
                    drift_score = float(result.get("share_of_drifted_columns") or 0.0)
                if result.get("number_of_drifted_columns") is not None:
                    n_features_drifted = int(result.get("number_of_drifted_columns") or 0)

            drift_by_columns = result.get("drift_by_columns") or {}
            for col, info in drift_by_columns.items():
                if not isinstance(info, dict):
                    continue
                score = info.get("drift_score")
                if score is None:
                    score = info.get("p_value")
                if score is not None:
                    feature_drift_scores[col] = float(score)

        # If DatasetDriftMetric was missing, derive from per-column flags only
        if n_features_drifted == 0 and feature_drift_scores:
            drifted_cols = []
            for metric in payload.get("metrics", []):
                result = metric.get("result") or {}
                for col, info in (result.get("drift_by_columns") or {}).items():
                    if isinstance(info, dict) and info.get("drift_detected"):
                        drifted_cols.append(col)
            if drifted_cols:
                n_features_drifted = len(set(drifted_cols))
                n_total = max(len(feature_columns), 1)
                drift_score = n_features_drifted / n_total
                drift_detected = drift_score >= self.threshold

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
            drift_detected=bool(drift_detected),
            drift_score=float(drift_score),
            n_features_drifted=int(n_features_drifted),
            feature_drift_scores=feature_drift_scores,
            report_path=report_path,
            summary=summary,
        )