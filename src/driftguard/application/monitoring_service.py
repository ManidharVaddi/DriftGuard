"""Application service for production monitoring."""

import logging
from typing import Any, Dict, List, Optional

from driftguard.domain.entities import DriftReport
from driftguard.infrastructure.monitoring_store import MonitoringStore

logger = logging.getLogger(__name__)


class MonitoringService:
    """Records drift results and provides history / latest status."""

    def __init__(self, store: MonitoringStore | None = None) -> None:
        self.store = store or MonitoringStore()

    def record_drift(self, report: DriftReport, extra: Optional[Dict[str, Any]] = None) -> None:
        """
        Persist a DriftReport into the monitoring history.

        Args:
            report: The DriftReport produced by DriftDetectionService.
            extra: Optional additional fields (e.g. model_version, run_id).
        """
        record = {
            "drift_detected": report.drift_detected,
            "drift_score": report.drift_score,
            "n_features_drifted": report.n_features_drifted,
            "feature_drift_scores": report.feature_drift_scores,
            "summary": report.summary,
            "report_path": report.report_path,
        }
        if extra:
            record.update(extra)

        self.store.append(record)
        logger.info("Drift result recorded in monitoring history")

    def get_latest_status(self, dataset: str | None = None):
        """Return newest monitoring record. If dataset is given, only that dataset."""
        history = self.get_history(limit=200)
        if dataset:
            history = [r for r in history if r.get("dataset") == dataset]
        return history[0] if history else None

    def get_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return recent monitoring history (newest first)."""
        return self.store.get_history(limit=limit)

    def get_drift_trend(self, limit: int = 10) -> List[float]:
        """Return a simple list of recent drift scores (newest first)."""
        history = self.get_history(limit=limit)
        return [float(r.get("drift_score", 0.0)) for r in history]