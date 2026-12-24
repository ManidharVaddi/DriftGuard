"""Save / load trained model artifacts for serving."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

logger = logging.getLogger(__name__)

DEFAULT_MODELS_ROOT = Path("models")


def artifact_path(
    dataset: str,
    version_id: str,
    task_type: str = "classification",
    models_root: Path | str = DEFAULT_MODELS_ROOT,
) -> Path:
    root = Path(models_root)
    return root / task_type / dataset / f"{version_id}.joblib"


def save_model_artifact(
    *,
    model: Any,
    dataset: str,
    version_id: str,
    task_type: str,
    target_column: str,
    feature_columns: List[str],
    label_encoder: Any = None,
    metrics: Optional[Dict[str, float]] = None,
    models_root: Path | str = DEFAULT_MODELS_ROOT,
) -> str:
    """
    Persist model + serving metadata.
    Returns absolute path as string.
    """
    path = artifact_path(dataset, version_id, task_type, models_root)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model,
        "dataset": dataset,
        "version_id": version_id,
        "task_type": task_type,
        "target_column": target_column,
        "feature_columns": list(feature_columns),
        "label_encoder": label_encoder,
        "metrics": metrics or {},
    }
    joblib.dump(payload, path)
    logger.info("Saved model artifact: %s", path.resolve())
    return str(path.resolve())


def load_model_artifact(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"Invalid model artifact format: {path}")
    return payload