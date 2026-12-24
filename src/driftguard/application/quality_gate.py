"""Quality gate for accepting a newly trained model (classification + regression)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple


def _is_regression(metrics: Dict[str, float]) -> bool:
    if "r2_score" in metrics or "rmse" in metrics or "mae" in metrics:
        return True
    # Optional numeric flag set by TrainingService
    if float(metrics.get("task_type", 0)) >= 0.5:
        return True
    return False


def should_accept_new_model(
    new_metrics: Optional[Dict[str, float]],
    old_metrics_on_same_data: Optional[Dict[str, float]] = None,
    max_drop: float = 0.0,
) -> Tuple[bool, str]:
    """
    Classification:
      Accept if f1/accuracy does not worsen beyond max_drop.

    Regression:
      Prefer higher r2_score; if missing, prefer lower rmse.
      max_drop applies to r2 (absolute points).
    """
    if not new_metrics:
        return False, "Rejected: new model has no metrics"

    if not old_metrics_on_same_data:
        return True, "Accepted: no previous model metrics; first model"

    new_reg = _is_regression(new_metrics)
    old_reg = _is_regression(old_metrics_on_same_data)

    # Different task family → do not compare; accept first comparable policy
    if new_reg != old_reg:
        return True, "Accepted: task type changed; treating as first model for this task"

    if new_reg:
        # Primary: R² (higher is better)
        if "r2_score" in new_metrics and "r2_score" in old_metrics_on_same_data:
            new_r2 = float(new_metrics["r2_score"])
            old_r2 = float(old_metrics_on_same_data["r2_score"])
            if new_r2 + max_drop >= old_r2:
                return True, f"Accepted: r2_score {old_r2:.4f} -> {new_r2:.4f}"
            return False, f"Rejected: r2_score worsened {old_r2:.4f} -> {new_r2:.4f}"

        # Fallback: RMSE (lower is better)
        if "rmse" in new_metrics and "rmse" in old_metrics_on_same_data:
            new_rmse = float(new_metrics["rmse"])
            old_rmse = float(old_metrics_on_same_data["rmse"])
            # Allow small increase in RMSE up to max_drop * scale of old
            tolerance = abs(old_rmse) * max_drop if max_drop > 0 else 0.0
            if new_rmse <= old_rmse + tolerance:
                return True, f"Accepted: rmse {old_rmse:.4f} -> {new_rmse:.4f}"
            return False, f"Rejected: rmse worsened {old_rmse:.4f} -> {new_rmse:.4f}"

        return True, "Accepted: no comparable regression metric; keeping new model"

    # Classification path (unchanged behavior)
    for key in ("f1_score", "accuracy"):
        if key in new_metrics and key in old_metrics_on_same_data:
            new_val = float(new_metrics[key])
            old_val = float(old_metrics_on_same_data[key])
            if new_val + max_drop >= old_val:
                return True, f"Accepted: {key} {old_val:.4f} -> {new_val:.4f}"
            return False, f"Rejected: {key} worsened {old_val:.4f} -> {new_val:.4f}"

    return True, "Accepted: no comparable metric; keeping new model"