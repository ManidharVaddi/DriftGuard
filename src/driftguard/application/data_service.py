"""Application service for hierarchical training/production datasets."""

import logging
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import yaml

from src.driftguard.domain.entities import Dataset
from src.driftguard.infrastructure.data_loader import DataLoader

logger = logging.getLogger(__name__)


def _load_data_config() -> dict:
    config_file = Path("config/config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    data = config.get("data", {})
    return {
        "training_datasets_root": data.get("training_datasets_root", "data/training_datasets"),
        "production_datasets_root": data.get("production_datasets_root", "data/production_datasets"),
        "selected_task_type": data.get("selected_task_type", "classification"),
        "selected_dataset": data.get("selected_dataset", ""),
        "target_column": data.get("target_column", "target"),
        "exclude_columns": data.get("exclude_columns", []),
        "dataset_targets": data.get("dataset_targets", {}) or {},
    }


class DataService:
    """Loads data from data/<split>/<task_type>/<dataset_name>/."""

    def __init__(self, loader: DataLoader | None = None) -> None:
        self.loader = loader or DataLoader()

    def list_task_types(self) -> List[str]:
        return ["classification", "regression"]

    def list_datasets(self, task_type: str | None = None) -> List[str]:
        cfg = _load_data_config()
        task = task_type or cfg["selected_task_type"]
        root = Path(cfg["training_datasets_root"]) / task
        if not root.exists():
            return []
        names = [p.name for p in root.iterdir() if p.is_dir()]
        names.sort()
        return names

    def get_selected_task_type(self) -> str:
        cfg = _load_data_config()
        task = (cfg["selected_task_type"] or "classification").strip().lower()
        if task not in {"classification", "regression"}:
            return "classification"
        return task

    def get_selected_dataset(self) -> str:
        cfg = _load_data_config()
        selected = (cfg["selected_dataset"] or "").strip()
        if selected:
            return selected
        available = self.list_datasets(self.get_selected_task_type())
        if not available:
            raise FileNotFoundError(
                "No dataset folders found. Expected data/training_datasets/<task_type>/<dataset_name>/"
            )
        return available[0]

    def get_dataset_paths(self, task_type: str | None = None, dataset_name: str | None = None) -> dict:
        cfg = _load_data_config()
        task = task_type or self.get_selected_task_type()
        name = dataset_name or self.get_selected_dataset()
        return {
            "task_type": task,
            "dataset": name,
            "training_path": str(Path(cfg["training_datasets_root"]) / task / name),
            "production_path": str(Path(cfg["production_datasets_root"]) / task / name),
        }

    def get_target_column(self, task_type: str | None = None, dataset_name: str | None = None) -> str:
        cfg = _load_data_config()
        task = task_type or self.get_selected_task_type()
        name = dataset_name or self.get_selected_dataset()
        mapping = cfg.get("dataset_targets") or {}
        if isinstance(mapping.get(task), dict) and mapping[task].get(name):
            return str(mapping[task][name])
        return cfg["target_column"]



    

    def _get_csv_file_from_folder(self, folder_path: Path) -> Path:
        if not folder_path.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder_path}\n"
                "Create the folder and place a CSV file inside it."
            )

        # Prefer a stable current file if present
        preferred = folder_path / "current.csv"
        if preferred.exists() and preferred.is_file():
            return preferred

        # Only top-level CSVs (ignore archive/)
        csv_files = sorted(
            [
                p
                for p in folder_path.iterdir()
                if p.is_file() and p.suffix.lower() == ".csv"
            ],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV file found inside: {folder_path}\n"
                "Place the current dataset CSV here (not only under archive/)."
            )
        return csv_files[0]





    def _apply_excludes(self, df: pd.DataFrame, exclude_cols: list) -> pd.DataFrame:
        if not exclude_cols:
            return df
        cols_to_drop = [c for c in exclude_cols if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            logger.info("Dropped excluded columns: %s", cols_to_drop)
        return df

    def load_training_data(
        self, task_type: str | None = None, dataset_name: str | None = None
    ) -> Tuple[Dataset, pd.DataFrame]:
        cfg = _load_data_config()
        task = task_type or self.get_selected_task_type()
        name = dataset_name or self.get_selected_dataset()
        folder = Path(cfg["training_datasets_root"]) / task / name
        csv_path = self._get_csv_file_from_folder(folder)
        logger.info("Loading TRAINING data [%s/%s] from: %s", task, name, csv_path)

        dataset, df = self.loader.load_csv(
            relative_path=str(csv_path), name=f"training_{task}_{name}"
        )
        df = self._apply_excludes(df, cfg["exclude_columns"])
        return dataset, df

    def load_production_data(
        self, task_type: str | None = None, dataset_name: str | None = None
    ) -> Tuple[Dataset, pd.DataFrame]:
        cfg = _load_data_config()
        task = task_type or self.get_selected_task_type()
        name = dataset_name or self.get_selected_dataset()
        folder = Path(cfg["production_datasets_root"]) / task / name
        csv_path = self._get_csv_file_from_folder(folder)
        logger.info("Loading PRODUCTION data [%s/%s] from: %s", task, name, csv_path)

        dataset, df = self.loader.load_csv(
            relative_path=str(csv_path), name=f"production_{task}_{name}"
        )
        df = self._apply_excludes(df, cfg["exclude_columns"])
        return dataset, df

    def promote_production_to_training(
        self, task_type: str | None = None, dataset_name: str | None = None
    ) -> str:
        import shutil
        from datetime import datetime, timezone

        cfg = _load_data_config()
        task = task_type or self.get_selected_task_type()
        name = dataset_name or self.get_selected_dataset()

        train_folder = Path(cfg["training_datasets_root"]) / task / name
        prod_folder = Path(cfg["production_datasets_root"]) / task / name
        train_folder.mkdir(parents=True, exist_ok=True)

        prod_csv = self._get_csv_file_from_folder(prod_folder)

        # Archive every existing top-level training CSV
        archive_dir = train_folder / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        for old in list(train_folder.glob("*.csv")):
            if old.is_file():
                archived = archive_dir / f"{old.stem}_{stamp}{old.suffix}"
                shutil.move(str(old), str(archived))
                logger.info("Archived training file: %s", archived)

        # Always write a stable current training baseline
        destination = train_folder / "current.csv"
        shutil.copy2(prod_csv, destination)

        # Verify files match in size
        if destination.stat().st_size != prod_csv.stat().st_size:
            raise RuntimeError(
                "Promote verification failed: training current.csv size "
                "does not match production CSV size"
            )

        logger.info(
            "Promoted production -> training | %s/%s | src=%s | dest=%s",
            task,
            name,
            prod_csv,
            destination,
        )
        return str(destination)