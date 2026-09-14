"""Store for user retraining decisions."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class DecisionStore:
    """Keeps track of the latest retraining decision."""

    def __init__(self, storage_path: str = "data/monitoring/last_decision.json") -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)

    def save_decision(self, decision: str, drift_score: float = 0.0, extra: Optional[Dict] = None) -> None:
        """
        Save a user decision.
        decision: "retrain" or "skip"
        """
        record = {
            "decision": decision,
            "drift_score": drift_score,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "extra": extra or {},
        }

        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

        logger.info("Saved decision: %s", decision)

    def get_last_decision(self) -> Optional[Dict[str, Any]]:
        """Return the last recorded decision or None."""
        if not self.storage_path.exists():
            return None

        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Could not read last decision: %s", e)
            return None