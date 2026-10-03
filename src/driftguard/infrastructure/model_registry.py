"""Simple local model version registry."""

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
            self._write({"current_version": None, "versions": []})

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
    ) -> Dict[str, Any]:
        """
        Register a new model version and mark it as current.

        source: "training" or "retrain"
        """
        data = self._read()
        versions: List[Dict[str, Any]] = data.get("versions", [])

        version_number = len(versions) + 1
        version_id = f"v{version_number}"

        record = {
            "version_id": version_id,
            "dataset": dataset,
            "source": source,
            "mlflow_run_id": mlflow_run_id,
            "metrics": metrics or {},
            "drift_score": drift_score,
            "notes": notes,
            "model_path": model_path,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        versions.append(record)
        data["versions"] = versions
        data["current_version"] = version_id
        self._write(data)

        logger.info("Registered model %s | dataset=%s | source=%s", version_id, dataset, source)
        return record

    def get_current(self) -> Optional[Dict[str, Any]]:
        data = self._read()
        current_id = data.get("current_version")
        if not current_id:
            return None
        for item in data.get("versions", []):
            if item.get("version_id") == current_id:
                return item
        return None

    def list_versions(self) -> List[Dict[str, Any]]:
        data = self._read()
        return list(data.get("versions", []))