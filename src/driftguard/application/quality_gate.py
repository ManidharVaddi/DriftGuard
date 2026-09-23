"""Simple quality gate for accepting a newly trained model."""

from typing import Dict, Optional, Tuple


def should_accept_new_model(
    new_metrics: Optional[Dict[str, float]],
    old_metrics: Optional[Dict[str, float]],
    max_drop: float = 0.05,
) -> Tuple[bool, str]:
    """
    Accept the new model unless key metrics drop too much.

    Returns:
        (accepted, reason)
    """
    if not new_metrics:
        return False, "New model has no metrics"

    if not old_metrics:
        return True, "No previous model metrics; accepting new model"

    # Prefer f1_score, then accuracy
    for key in ("f1_score", "accuracy"):
        if key in new_metrics and key in old_metrics:
            old_val = float(old_metrics[key])
            new_val = float(new_metrics[key])
            drop = old_val - new_val
            if drop > max_drop:
                return (
                    False,
                    f"Rejected: {key} dropped from {old_val:.4f} to {new_val:.4f} "
                    f"(drop={drop:.4f} > max_drop={max_drop})",
                )
            return (
                True,
                f"Accepted: {key} {old_val:.4f} -> {new_val:.4f}",
            )

    return True, "Accepted: no comparable metric found; keeping new model"