"""Application service for data-related use cases."""

import logging
from pathlib import Path
from typing import Tuple, List

import pandas as pd
import yaml

from driftguard.domain.entities import Dataset
from driftguard.infrastructure.data_loader import DataLoader

logger = logging.getLogger(__name__)


def _load_data_config() -> dict:
    """Always read the latest data settings from config.yaml."""
    config_file = Path("config/config.yaml")
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    data = config.get("data", {})
    return {
        "training_datasets_root": data.get("training_datasets_root", "data/training_datasets"),
        "production_datasets_root": data.get("production_datasets_root", "data/production_datasets"),
        "selected_dataset": data.get("selected_dataset", ""),
        "target_column": data.get("target_column", "target"),
        "exclude_columns": data.get("exclude_columns", []),
        "dataset_targets": data.get("dataset_targets", {}) or {},
    }


class DataService:
    """Loads training and production CSVs from named dataset folders."""

    def __init__(self, loader: DataLoader | None = None) -> None:
        self.loader = loader or DataLoader()

    def list_datasets(self) -> List[str]:
        """Return dataset folder names that exist under training_datasets."""
        cfg = _load_data_config()
        root = Path(cfg["training_datasets_root"])
        if not root.exists():
            return []
        names = [p.name for p in root.iterdir() if p.is_dir()]
        names.sort()
        return names

    def get_selected_dataset(self) -> str:
        cfg = _load_data_config()
        selected = (cfg["selected_dataset"] or "").strip()
        if selected:
            return selected
        available = self.list_datasets()
        if not available:
            raise FileNotFoundError(
                "No dataset folders found under training_datasets. "
                "Create a folder like training_datasets/titanic_dataset/"
            )
        return available[0]

    def get_target_column(self, dataset_name: str | None = None) -> str:
        cfg = _load_data_config()
        name = dataset_name or self.get_selected_dataset()
        mapping = cfg.get("dataset_targets") or {}
        if name in mapping and mapping[name]:
            return str(mapping[name])
        return cfg["target_column"]

    def _get_csv_file_from_folder(self, folder_path: Path) -> Path:
        if not folder_path.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder_path}\n"
                "Create the folder and place a CSV file inside it."
            )

        csv_files = sorted(folder_path.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV file found inside: {folder_path}\n"
                "Place at least one .csv file in this folder."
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

    def load_training_data(self, dataset_name: str | None = None) -> Tuple[Dataset, pd.DataFrame]:
        """Load CSV from training_datasets/<dataset_name>/."""
        cfg = _load_data_config()
        name = dataset_name or self.get_selected_dataset()
        folder = Path(cfg["training_datasets_root"]) / name
        csv_path = self._get_csv_file_from_folder(folder)
        logger.info("Loading TRAINING data [%s] from: %s", name, csv_path)

        dataset, df = self.loader.load_csv(relative_path=str(csv_path), name=f"training_{name}")
        df = self._apply_excludes(df, cfg["exclude_columns"])
        return dataset, df

    def load_production_data(self, dataset_name: str | None = None) -> Tuple[Dataset, pd.DataFrame]:
        """Load CSV from production_datasets/<dataset_name>/."""
        cfg = _load_data_config()
        name = dataset_name or self.get_selected_dataset()
        folder = Path(cfg["production_datasets_root"]) / name
        csv_path = self._get_csv_file_from_folder(folder)
        logger.info("Loading PRODUCTION data [%s] from: %s", name, csv_path)
        dataset, df = self.loader.load_csv(relative_path=str(csv_path), name=f"production_{name}")
        df = self._apply_excludes(df, cfg["exclude_columns"])
        return dataset, df
        

    def promote_production_to_training(self, dataset_name: str | None = None) -> str:
                """After retraining, production CSV becomes the new training CSV."""
                import shutil
                from datetime import datetime, timezone

                cfg = _load_data_config()
                name = dataset_name or self.get_selected_dataset()

                train_folder = Path(cfg["training_datasets_root"]) / name
                prod_folder = Path(cfg["production_datasets_root"]) / name

                train_csv = self._get_csv_file_from_folder(train_folder)
                prod_csv = self._get_csv_file_from_folder(prod_folder)

                archive_dir = train_folder / "archive"
                archive_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                archived = archive_dir / f"{train_csv.stem}_{stamp}{train_csv.suffix}"
                shutil.copy2(train_csv, archived)

                destination = train_folder / prod_csv.name
                if train_csv.exists() and train_csv.name != prod_csv.name:
                    train_csv.unlink()
                shutil.copy2(prod_csv, destination)

                logger.info(
                    "Promoted production to training | dataset=%s | archived=%s | new_training=%s",
                    name, archived, destination
                )
                return str(destination)
                
           