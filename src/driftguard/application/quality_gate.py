"""Quality gate for accepting a newly trained model."""

from typing import Dict, Optional, Tuple


def should_accept_new_model(
    new_metrics: Optional[Dict[str, float]],
    old_metrics_on_same_data: Optional[Dict[str, float]] = None,
    max_drop: float = 0.0,
) -> Tuple[bool, str]:
    """
    Accept new model if:
    - it has metrics, and
    - there is no previous model, or
    - new model is not worse than previous model on comparable metrics.
    """
    if not new_metrics:
        return False, "Rejected: new model has no metrics"

    if not old_metrics_on_same_data:
        return True, "Accepted: no previous model metrics; first model"

    for key in ("f1_score", "accuracy"):
        if key in new_metrics and key in old_metrics_on_same_data:
            new_val = float(new_metrics[key])
            old_val = float(old_metrics_on_same_data[key])
            if new_val + max_drop >= old_val:
                return True, f"Accepted: {key} {old_val:.4f} -> {new_val:.4f}"
            return False, f"Rejected: {key} worsened {old_val:.4f} -> {new_val:.4f}"

    return True, "Accepted: no comparable metric; keeping new model"