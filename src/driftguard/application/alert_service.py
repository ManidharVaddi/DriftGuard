"""Application service for raising alerts based on drift reports."""

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from driftguard.domain.entities import Alert, AlertSeverity, DriftReport
from driftguard.config.settings import settings
from driftguard.infrastructure.email_notifier import EmailNotifier

logger = logging.getLogger(__name__)


class AlertService:
    """Evaluates drift reports and raises alerts when thresholds are breached."""

    def __init__(self, storage_dir: str = "data/monitoring") -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.alerts_file = self.storage_dir / "alerts.jsonl"
        self.notifier = EmailNotifier()
        self._alerts: List[Alert] = []
        self._load_alerts()

    def _load_alerts(self) -> None:
        """Load existing alerts from file."""
        if not self.alerts_file.exists():
            return

        try:
            with open(self.alerts_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    alert = Alert(
                        alert_id=data["alert_id"],
                        severity=AlertSeverity(data["severity"]),
                        title=data["title"],
                        message=data["message"],
                        drift_score=data["drift_score"],
                        created_at=data["created_at"],
                        acknowledged=data.get("acknowledged", False),
                        resolved=data.get("resolved", False),
                        )
                    self._alerts.append(alert)
            logger.info("Loaded %d alerts from file", len(self._alerts))
        except Exception as e:
            logger.warning("Could not load alerts: %s", e)

    def _save_alert(self, alert: Alert) -> None:
        """Append one alert to the file."""
        record = {
            "alert_id": alert.alert_id,
            "severity": alert.severity.value,
            "title": alert.title,
            "message": alert.message,
            "drift_score": alert.drift_score,
            "created_at": alert.created_at,
            "acknowledged": alert.acknowledged,
            "resolved": alert.resolved,
        }
        with open(self.alerts_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def evaluate(self, report: DriftReport) -> Optional[Alert]:
        """Inspect a DriftReport and raise an alert if necessary."""
        threshold = settings.drift.threshold
        warning_threshold = settings.drift.warning_threshold
        critical_threshold = settings.drift.critical_threshold
        critical_features = settings.drift.critical_features_drifted

                # Alert only when final drift decision is True
        if not report.drift_detected:
            logger.info(
                "No alert needed | drift_detected=False | score=%.3f",
                report.drift_score,
            )
            return None

        if (report.drift_score >= critical_threshold or
                report.n_features_drifted >= critical_features):
            severity = AlertSeverity.CRITICAL
        elif report.drift_score >= warning_threshold:
            severity = AlertSeverity.WARNING
        else:
            severity = AlertSeverity.INFO

        # Do not create a duplicate alert if an active one already exists
        # for the same severity and similar drift score.
        for existing in self._alerts:
            if existing.acknowledged or existing.resolved:
                continue
            same_severity = existing.severity == severity
            score_close = abs(existing.drift_score - report.drift_score) < 0.05
            if same_severity and score_close:
                logger.info(
                    "Skipping duplicate alert | severity=%s | score=%.3f",
                    severity.value,
                    report.drift_score,
                )
                return existing


        alert = Alert(
            alert_id=str(uuid.uuid4()),
            severity=severity,
            title=f"Data Drift Detected ({severity.value.upper()})",
            message=report.summary,
            drift_score=report.drift_score,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        self._alerts.append(alert)
        self._save_alert(alert)
        self._notify(alert)
        return alert
    
    def _notify(self, alert: Alert) -> None:
        """Local log + optional email notification."""
        logger.warning(
            "ALERT [%s] %s | score=%.3f | %s",
            alert.severity.value.upper(),
            alert.title,
            alert.drift_score,
            alert.message,
        )
        self.notifier.send_alert(alert)

    def get_active_alerts(self) -> List[Alert]:
        """Return all alerts (newest last)."""
        return list(self._alerts)



    def acknowledge_alert(self, alert_id: str) -> bool:
        """
        Mark an alert as acknowledged and update the file.
        Returns True if the alert was found and updated.
        """
        updated = False
        new_alerts = []

        for alert in self._alerts:
            if alert.alert_id == alert_id and not alert.acknowledged:
                # create a new Alert with acknowledged=True
                updated_alert = Alert(
                    alert_id=alert.alert_id,
                    severity=alert.severity,
                    title=alert.title,
                    message=alert.message,
                    drift_score=alert.drift_score,
                    created_at=alert.created_at,
                    acknowledged=True,
                    resolved=alert.resolved,
                )
                new_alerts.append(updated_alert)
                updated = True
            else:
                new_alerts.append(alert)

        if updated:
            self._alerts = new_alerts
            self._rewrite_alerts_file()
            logger.info("Alert acknowledged: %s", alert_id)

        return updated
    
    def resolve_alert(self, alert_id: str) -> bool:
        """Mark an alert as resolved and update the file."""
        updated = False
        new_alerts = []

        for alert in self._alerts:
            if alert.alert_id == alert_id and not alert.resolved:
                updated_alert = Alert(
                    alert_id=alert.alert_id,
                    severity=alert.severity,
                    title=alert.title,
                    message=alert.message,
                    drift_score=alert.drift_score,
                    created_at=alert.created_at,
                    acknowledged=True,
                    resolved=True,
                )
                new_alerts.append(updated_alert)
                updated = True
            else:
                new_alerts.append(alert)

        if updated:
            self._alerts = new_alerts
            self._rewrite_alerts_file()
            logger.info("Alert resolved: %s", alert_id)

        return updated


    def _rewrite_alerts_file(self) -> None:
        """Rewrite the entire alerts file with current state."""
        with open(self.alerts_file, "w", encoding="utf-8") as f:
            for alert in self._alerts:
                record = {
                    "alert_id": alert.alert_id,
                    "severity": alert.severity.value,
                    "title": alert.title,
                    "message": alert.message,
                    "drift_score": alert.drift_score,
                    "created_at": alert.created_at,
                    "acknowledged": alert.acknowledged,
                    "resolved": alert.resolved,
                }
                f.write(json.dumps(record) + "\n")

    def clear_all_alerts(self) -> None:
        """Delete all alerts from memory and from the file."""
        self._alerts = []
        if self.alerts_file.exists():
            self.alerts_file.unlink()
        logger.info("All alerts cleared")

    def clear_alerts(self) -> None:
        """Clear in-memory alerts (file is kept)."""
        self._alerts.clear()