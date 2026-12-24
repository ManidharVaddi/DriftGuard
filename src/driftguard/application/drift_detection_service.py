"""Application service for data drift detection using Evidently."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from driftguard.config.settings import settings
from driftguard.domain.entities import DriftReport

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
        target_column: Optional[str] = None,
    ) -> DriftReport:
        if reference is None or current is None:
            raise ValueError("reference and current dataframes are required")

        if reference.empty or current.empty:
            raise ValueError("reference/current dataframe is empty")

        target_col = target_column or getattr(
            getattr(settings, "data", None), "target_column", None
        )

        # ------------------------------------------------------------------
        # Feature frames (drop target if present)
        # ------------------------------------------------------------------
        ref = reference.copy()
        cur = current.copy()

        if target_col and target_col in ref.columns:
            ref = ref.drop(columns=[target_col])
        if target_col and target_col in cur.columns:
            cur = cur.drop(columns=[target_col])

        common_cols = [c for c in ref.columns if c in cur.columns]
        if not common_cols:
            raise ValueError(
                "No common feature columns between reference and current data"
            )

        ref_features = ref[common_cols].copy()
        cur_features = cur[common_cols].copy()

        # Align dtypes (mismatches can create fake drift)
        for col in common_cols:
            if ref_features[col].dtype != cur_features[col].dtype:
                try:
                    cur_features[col] = cur_features[col].astype(
                        ref_features[col].dtype
                    )
                except Exception:
                    ref_features[col] = ref_features[col].astype(str)
                    cur_features[col] = cur_features[col].astype(str)

        ref_features = ref_features.reset_index(drop=True)
        cur_features = cur_features.reset_index(drop=True)

        logger.warning(
            "DRIFT DEBUG | ref_shape=%s | cur_shape=%s | "
            "ref_cols=%s | cur_cols=%s | ref_equals_cur=%s",
            ref_features.shape,
            cur_features.shape,
            list(ref_features.columns),
            list(cur_features.columns),
            ref_features.equals(cur_features),
        )

        # ------------------------------------------------------------------
        # Short-circuit: identical data => no drift
        # ------------------------------------------------------------------
        if ref_features.equals(cur_features):
            summary = (
                "Drift detected: False | retrain_recommended: False | "
                "score=0.000 | features drifted=0 | "
                "reason=reference_equals_current"
            )
            return DriftReport(
                drift_detected=False,
                drift_score=0.0,
                n_features_drifted=0,
                feature_drift_scores={c: 0.0 for c in common_cols},
                summary=summary,
                report_path=None,
            )

        # Near-identical numeric frames
        try:
            num_cols = [
                c
                for c in common_cols
                if pd.api.types.is_numeric_dtype(ref_features[c])
                and pd.api.types.is_numeric_dtype(cur_features[c])
            ]
            if num_cols and len(num_cols) == len(common_cols):
                if np.allclose(
                    ref_features[num_cols].to_numpy(dtype=float, na_value=np.nan),
                    cur_features[num_cols].to_numpy(dtype=float, na_value=np.nan),
                    equal_nan=True,
                ):
                    summary = (
                        "Drift detected: False | retrain_recommended: False | "
                        "score=0.000 | features drifted=0 | "
                        "reason=numeric_frames_allclose"
                    )
                    return DriftReport(
                        drift_detected=False,
                        drift_score=0.0,
                        n_features_drifted=0,
                        feature_drift_scores={c: 0.0 for c in common_cols},
                        summary=summary,
                        report_path=None,
                    )
        except Exception:
            pass

        # ------------------------------------------------------------------
        # Evidently 0.4.x API
        # ------------------------------------------------------------------
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=ref_features,
            current_data=cur_features,
        )

        report_path = None
        if generate_report:
            out_dir = Path(report_output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            report_path = str(out_dir / "data_drift_report.html")
            try:
                report.save_html(report_path)
            except Exception as exc:
                logger.warning("Could not save Evidently HTML: %s", exc)
                report_path = None

        # ------------------------------------------------------------------
        # Parse metrics
        # ------------------------------------------------------------------
        try:
            report_dict = report.as_dict()
        except Exception as exc:
            logger.warning("Could not convert Evidently report to dict: %s", exc)
            report_dict = {}

        metrics = report_dict.get("metrics", [])
        feature_drift_scores: Dict[str, float] = {}
        evidently_flag = False
        share_drifted = None

        for metric in metrics:
            result = metric.get("result") or {}
            if not isinstance(result, dict):
                continue

            if "dataset_drift" in result:
                evidently_flag = bool(result.get("dataset_drift"))
            if "share_of_drifted_columns" in result:
                try:
                    share_drifted = float(result["share_of_drifted_columns"])
                except Exception:
                    pass

            drift_by_columns = result.get("drift_by_columns")
            if isinstance(drift_by_columns, dict):
                for col, info in drift_by_columns.items():
                    if not isinstance(info, dict):
                        continue
                    score = info.get("drift_score")
                    if score is None and "drift_detected" in info:
                        score = 1.0 if info["drift_detected"] else 0.0
                    if score is None:
                        continue
                    try:
                        feature_drift_scores[str(col)] = float(score)
                    except Exception:
                        continue

        for c in common_cols:
            feature_drift_scores.setdefault(c, 0.0)

        # ------------------------------------------------------------------
        # Genuine aggregate score
        # - Primary: mean of per-feature Evidently scores (nuanced, not always 1.0)
        # - Detection: mean / max / share / feature count / Evidently flag
        # ------------------------------------------------------------------
        values = [float(v) for v in feature_drift_scores.values()]
        mean_feature_score = float(np.mean(values)) if values else 0.0
        max_feature_score = float(np.max(values)) if values else 0.0

        threshold = float(self.threshold)
        min_feats = int(getattr(settings.drift, "min_drifted_features", 3))

        n_features_drifted = sum(1 for s in values if s >= threshold)
        n_features_total = max(len(common_cols), 1)
        share_from_columns = float(n_features_drifted) / float(n_features_total)

        share_val = float(share_drifted) if share_drifted is not None else None

        # Display / stored score: mean of column scores (real magnitude)
        # Prefer Evidently share only when it is present AND > 0
        if share_val is not None and share_val > 0:
            drift_score = float(share_val)
        else:
            drift_score = float(mean_feature_score)

        drift_detected = bool(
            evidently_flag
            or (mean_feature_score >= threshold)
            or (max_feature_score >= threshold and n_features_drifted >= 1)
            or (n_features_drifted >= min_feats)
            or (share_from_columns >= threshold)
        )
        retrain_recommended = bool(
            evidently_flag
            or (mean_feature_score >= threshold)
            or (n_features_drifted >= min_feats)
            or (share_from_columns >= threshold)
        )

        logger.info(
            "DRIFT SCORE DETAIL | mean=%.4f max=%.4f share_evidently=%s "
            "share_cols=%.4f n_drifted=%d/%d evidently=%s",
            mean_feature_score,
            max_feature_score,
            share_val,
            share_from_columns,
            n_features_drifted,
            n_features_total,
            evidently_flag,
        )

        summary = (
            f"Drift detected: {drift_detected} | "
            f"retrain_recommended: {retrain_recommended} | "
            f"score={drift_score:.3f} | "
            f"mean={mean_feature_score:.3f} | "
            f"max={max_feature_score:.3f} | "
            f"features drifted={n_features_drifted} | "
            f"threshold={threshold} | "
            f"evidently={evidently_flag}"
        )

        return DriftReport(
            drift_detected=drift_detected,
            drift_score=float(drift_score),
            n_features_drifted=int(n_features_drifted),
            feature_drift_scores=feature_drift_scores,
            summary=summary,
            report_path=report_path,
        )