"""Email notifier for DriftGuard alerts."""

import logging
import os
import smtplib
from email.message import EmailMessage
from typing import List

from driftguard.config.settings import settings
from driftguard.domain.entities import Alert

logger = logging.getLogger(__name__)


class EmailNotifier:
    """Send alert emails when enabled; otherwise log only."""

    def send_alert(self, alert: Alert) -> bool:
        recipients: List[str] = list(settings.notifications.to_emails or [])
        subject = f"[DriftGuard] {alert.severity.value.upper()} - {alert.title}"
        body = (
            f"Severity: {alert.severity.value}\n"
            f"Title: {alert.title}\n"
            f"Message: {alert.message}\n"
            f"Drift score: {alert.drift_score:.3f}\n"
            f"Created at: {alert.created_at}\n"
            f"Alert ID: {alert.alert_id}\n"
        )

        # Email off → only log (safe for local / public demo)
        if not settings.notifications.email_enabled:
            logger.warning(
                "EMAIL NOT SENT (disabled) | %s | recipients=%s",
                subject,
                recipients,
            )
            logger.warning("EMAIL BODY:\n%s", body)
            return False

        if not recipients:
            logger.error("Email enabled but to_emails is empty")
            return False

        if not settings.notifications.from_email:
            logger.error("Email enabled but from_email is empty")
            return False

        # Password from environment only (professional)
        smtp_password = os.getenv("DRIFTGUARD_SMTP_PASSWORD", "").strip()
        if not smtp_password:
            logger.error(
                "Email enabled but DRIFTGUARD_SMTP_PASSWORD is not set in environment"
            )
            return False

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = settings.notifications.from_email
        msg["To"] = ", ".join(recipients)
        msg.set_content(body)

        try:
            with smtplib.SMTP(
                settings.notifications.smtp_host,
                settings.notifications.smtp_port,
                timeout=20,
            ) as server:
                server.starttls()
                if settings.notifications.smtp_user:
                    server.login(
                        settings.notifications.smtp_user,
                        smtp_password,
                    )
                server.send_message(msg)

            logger.info(
                "Alert email sent | to=%s | severity=%s",
                recipients,
                alert.severity.value,
            )
            return True
        except Exception as exc:
            logger.exception("Failed to send alert email: %s", exc)
            return False