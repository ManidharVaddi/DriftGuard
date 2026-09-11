"""Simple file-based store for monitoring history."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class MonitoringStore:
    """Persists monitoring records as JSON lines."""

    def __init__(self, storage_dir: str = "data/monitoring", max_records: int = 200) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.history_file = self.storage_dir / "drift_history.jsonl"
        self.max_records = max_records

    def append(self, record: Dict[str, Any]) -> None:
        """Append one monitoring record and apply retention."""
        record = dict(record)
        record["recorded_at"] = datetime.now(timezone.utc).isoformat()

        with open(self.history_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        # keep only the latest max_records
        self._apply_retention()

        logger.info(
            "Monitoring record appended | drift_detected=%s | score=%.3f",
            record.get("drift_detected"),
            record.get("drift_score", 0.0),
        )

    def _apply_retention(self) -> None:
        """Keep only the most recent records."""
        if not self.history_file.exists():
            return

        with open(self.history_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        if len(lines) > self.max_records:
            # keep only the last max_records
            lines = lines[-self.max_records:]
            with open(self.history_file, "w", encoding="utf-8") as f:
                f.writelines(lines)
            logger.info("Monitoring history trimmed to %d records", self.max_records)

    def get_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent records (newest first)."""
        if not self.history_file.exists():
            return []

        records = []
        with open(self.history_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        records.reverse()
        return records[:limit]

    def get_latest(self) -> Dict[str, Any] | None:
        """Return the single most recent record or None."""
        history = self.get_history(limit=1)
        return history[0] if history else None