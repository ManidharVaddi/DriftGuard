"""Application service for raising alerts based on drift reports."""

import logging
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from driftguard.domain.entities import Alert, DriftReport
from driftguard.config.settings import settings

logger = logging.getLogger(__name__)


class AlertService:
    """Evaluates drift reports and raises alerts when thresholds are breached."""

    def __init__(self, threshold: float | None = None) -> None:
        self.threshold = threshold if threshold is not None else settings.drift.threshold
        self._alerts: List[Alert] = []          # in-memory for now (local demo)

    def evaluate(self, report: DriftReport) -> Optional[Alert]:
        """
        Inspect a DriftReport and raise an alert if necessary.

        Returns:
            The created Alert if one was raised, otherwise None.
        """
        if not report.drift_detected and report.drift_score < self.threshold:
            logger.info("No alert needed | score=%.3f < threshold=%.3f",
                        report.drift_score, self.threshold)
            return None

        # Determine severity
        if report.drift_score >= 0.5 or report.n_features_drifted >= 5:
            severity = "critical"
        elif report.drift_score >= self.threshold:
            severity = "warning"
        else:
            severity = "info"

        alert = Alert(
            alert_id=str(uuid.uuid4()),
            severity=severity,
            title=f"Data Drift Detected ({severity.upper()})",
            message=report.summary,
            drift_score=report.drift_score,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        self._alerts.append(alert)
        self._notify(alert)
        return alert

    def _notify(self, alert: Alert) -> None:
        """Simple local notification (console + log)."""
        logger.warning(
            "ALERT [%s] %s | score=%.3f | %s",
            alert.severity.upper(),
            alert.title,
            alert.drift_score,
            alert.message,
        )
        # In a real system this would call email / Slack / PagerDuty, etc.
        # For DriftGuard we keep it local and visible.

    def get_active_alerts(self) -> List[Alert]:
        """Return all alerts raised in this session (newest last)."""
        return list(self._alerts)

    def clear_alerts(self) -> None:
        """Clear in-memory alerts (useful for testing)."""
        self._alerts.clear()