from driftguard.application.alert_service import AlertService
from driftguard.domain.entities import DriftReport


def test_alert_raised_when_drift_detected():
    report = DriftReport(
        drift_detected=True,
        drift_score=0.64,
        n_features_drifted=6,
        feature_drift_scores={"age": 0.3},
        summary="test drift",
    )
    alerter = AlertService(threshold=0.15)
    alert = alerter.evaluate(report)
    assert alert is not None
    assert alert.severity in ("warning", "critical")


def test_no_alert_when_low_drift():
    report = DriftReport(
        drift_detected=False,
        drift_score=0.05,
        n_features_drifted=0,
        feature_drift_scores={},
        summary="no drift",
    )
    alerter = AlertService(threshold=0.15)
    alert = alerter.evaluate(report)
    assert alert is None