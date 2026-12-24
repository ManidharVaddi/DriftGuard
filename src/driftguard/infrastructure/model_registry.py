"""Simple local model version registry (dataset-scoped)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Stores model version metadata in a local JSON file."""

    def __init__(self, storage_path: str = "data/models/model_registry.json") -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.storage_path.exists():
            self._write({"current_by_dataset": {}, "versions": []})
        else:
            # migrate old schema if needed
            data = self._read()
            if "current_by_dataset" not in data:
                data["current_by_dataset"] = {}
                # best-effort: map old global current_version
                current = data.get("current_version")
                if current:
                    for v in data.get("versions", []):
                        if v.get("version_id") == current and v.get("dataset"):
                            data["current_by_dataset"][v["dataset"]] = current
                            break
                self._write(data)

    def _read(self) -> Dict[str, Any]:
        with open(self.storage_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write(self, data: Dict[str, Any]) -> None:
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def register(
        self,
        dataset: str,
        source: str,
        mlflow_run_id: Optional[str] = None,
        metrics: Optional[Dict[str, float]] = None,
        drift_score: Optional[float] = None,
        notes: str = "",
        model_path: Optional[str] = None,
        artifact_path: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Register a new model version and mark it as current for this dataset.

        source: "training" or "retrain"
        artifact_path / model_path: path to joblib (either name is accepted)
        """
        data = self._read()
        versions: List[Dict[str, Any]] = data.get("versions", [])

        # version id global sequence (simple, unique)
        version_number = len(versions) + 1
        version_id = f"v{version_number}"

        path = artifact_path or model_path

        record: Dict[str, Any] = {
            "version_id": version_id,
            "dataset": dataset,
            "task_type": (task_type or "").strip().lower() or None,
            "source": source,
            "mlflow_run_id": mlflow_run_id,
            "metrics": metrics or {},
            "drift_score": drift_score,
            "notes": notes,
            "model_path": path,
            "artifact_path": path,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        versions.append(record)
        data["versions"] = versions

        current_by = data.get("current_by_dataset") or {}
        current_by[dataset] = version_id
        data["current_by_dataset"] = current_by
        # keep legacy field for old readers
        data["current_version"] = version_id

        self._write(data)
        logger.info(
            "Registered model %s | dataset=%s | task=%s | source=%s | artifact=%s",
            version_id,
            dataset,
            record.get("task_type"),
            source,
            path,
        )
        return record

    def update_artifact_path(
        self,
        dataset: str,
        version_id: str,
        artifact_path: str,
    ) -> bool:
        """Attach / update artifact path on an existing version."""
        data = self._read()
        versions: List[Dict[str, Any]] = data.get("versions", [])
        updated = False
        for v in versions:
            if v.get("version_id") == version_id and v.get("dataset") == dataset:
                v["artifact_path"] = artifact_path
                v["model_path"] = artifact_path
                updated = True
                break
        if updated:
            data["versions"] = versions
            self._write(data)
            logger.info(
                "Updated artifact_path for %s/%s -> %s",
                dataset,
                version_id,
                artifact_path,
            )
        return updated

    def get_current(self, dataset: str | None = None) -> dict | None:
        """
        Return current model.
        - If dataset is given: current for that dataset only.
        - If omitted: newest version overall (legacy behavior).
        """
        data = self._read()
        versions: List[Dict[str, Any]] = list(data.get("versions", []))
        if not versions:
            return None

        if dataset:
            current_by = data.get("current_by_dataset") or {}
            version_id = current_by.get(dataset)
            if version_id:
                for v in versions:
                    if v.get("version_id") == version_id and v.get("dataset") == dataset:
                        return v
            # fallback: latest for dataset
            ds_versions = [v for v in versions if v.get("dataset") == dataset]
            if not ds_versions:
                return None
            return ds_versions[-1]

        # no dataset: prefer legacy current_version, else last
        current_id = data.get("current_version")
        if current_id:
            for v in versions:
                if v.get("version_id") == current_id:
                    return v
        return versions[-1]

    def list_versions(self, dataset: str | None = None) -> List[Dict[str, Any]]:
        data = self._read()
        versions = list(data.get("versions", []))
        if dataset:
            versions = [v for v in versions if v.get("dataset") == dataset]
        return versions