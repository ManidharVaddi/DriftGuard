"""Critical lifecycle tests for DriftGuard."""

import json
from pathlib import Path

import pandas as pd
import pytest

from driftguard.application.data_service import DataService
from driftguard.application.drift_detection_service import DriftDetectionService
from driftguard.application.monitoring_service import MonitoringService
from driftguard.domain.entities import DriftReport


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture()
def temp_dataset_layout(tmp_path, monkeypatch):
    """
    Create a temporary training/production folder layout
    and point config paths to it.
    """
    train_root = tmp_path / "training_datasets"
    prod_root = tmp_path / "production_datasets"
    name = "demo_dataset"

    train_csv = train_root / name / "train.csv"
    prod_csv = prod_root / name / "prod.csv"

    rows = [
        {"age": 20, "income": 30000, "score": 0.4, "target": 0},
        {"age": 30, "income": 45000, "score": 0.6, "target": 1},
        {"age": 40, "income": 55000, "score": 0.7, "target": 0},
        {"age": 50, "income": 65000, "score": 0.8, "target": 1},
    ]
    _write_csv(train_csv, rows)
    _write_csv(prod_csv, rows)  # identical on purpose

    # Point DataService config reader to temp folders
    fake_config = {
        "data": {
            "training_datasets_root": str(train_root),
            "production_datasets_root": str(prod_root),
            "selected_dataset": name,
            "target_column": "target",
            "exclude_columns": [],
            "dataset_targets": {name: "target"},
        },
        "drift": {"threshold": 0.15},
    }

    config_file = tmp_path / "config.yaml"
    import yaml

    with open(config_file, "w", encoding="utf-8") as f:
        yaml.dump(fake_config, f)

    # Make DataService read this config
    import driftguard.application.data_service as data_module

    def _fake_load_config():
        with open(config_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        section = data.get("data", {})
        return {
            "training_datasets_root": section.get("training_datasets_root"),
            "production_datasets_root": section.get("production_datasets_root"),
            "selected_dataset": section.get("selected_dataset"),
            "target_column": section.get("target_column", "target"),
            "exclude_columns": section.get("exclude_columns", []),
            "dataset_targets": section.get("dataset_targets", {}) or {},
        }

    monkeypatch.setattr(data_module, "_load_data_config", _fake_load_config)

    return {
        "name": name,
        "train_root": train_root,
        "prod_root": prod_root,
        "train_csv": train_csv,
        "prod_csv": prod_csv,
        "rows": rows,
    }


def test_identical_data_has_no_drift(temp_dataset_layout):
    """If training and production are the same, drift must be False."""
    service = DataService()
    _, train_df = service.load_training_data()
    _, prod_df = service.load_production_data()

    detector = DriftDetectionService(threshold=0.15)
    report = detector.detect(
        reference=train_df,
        current=prod_df,
        target_column="target",
        generate_report=False,
    )

    assert report.drift_detected is False
    assert report.n_features_drifted == 0
    assert report.drift_score == 0.0 or report.drift_score < 0.15


def test_promote_production_to_training(temp_dataset_layout):
    """After promote, training CSV content must match production content."""
    layout = temp_dataset_layout

    # Change production so it is different from training
    new_rows = [
        {"age": 99, "income": 1000, "score": 0.1, "target": 0},
        {"age": 98, "income": 1100, "score": 0.2, "target": 1},
        {"age": 97, "income": 1200, "score": 0.3, "target": 0},
        {"age": 96, "income": 1300, "score": 0.4, "target": 1},
    ]
    _write_csv(layout["prod_csv"], new_rows)

    service = DataService()
    new_path = service.promote_production_to_training(layout["name"])

    promoted = pd.read_csv(new_path)
    expected = pd.DataFrame(new_rows)

    pd.testing.assert_frame_equal(
        promoted.reset_index(drop=True),
        expected.reset_index(drop=True),
    )

    # Old training should be archived
    archive_dir = layout["train_root"] / layout["name"] / "archive"
    assert archive_dir.exists()
    assert any(archive_dir.glob("*.csv"))


def test_latest_status_filters_by_dataset(tmp_path, monkeypatch):
    """Latest status for dataset A must not return dataset B records."""
    storage = tmp_path / "monitoring"
    storage.mkdir(parents=True)

    history_file = storage / "drift_history.jsonl"
    records = [
        {
            "drift_detected": True,
            "drift_score": 0.9,
            "n_features_drifted": 3,
            "dataset": "titanic_dataset",
            "summary": "titanic",
        },
        {
            "drift_detected": False,
            "drift_score": 0.0,
            "n_features_drifted": 0,
            "dataset": "loan_dataset",
            "summary": "loan",
        },
    ]
    with open(history_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    from driftguard.infrastructure.monitoring_store import MonitoringStore
    from driftguard.application.monitoring_service import MonitoringService

    store = MonitoringStore(storage_dir=str(storage))
    monitor = MonitoringService()
    # Force service to use our temp store if constructor supports it;
    # otherwise patch the store attribute.
    if hasattr(monitor, "store"):
        monitor.store = store
    else:
        monkeypatch.setattr(monitor, "store", store, raising=False)
        # Fallback: if service reads path internally, patch get_history
        def _fake_history(limit=50):
            data = []
            with open(history_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
            data.reverse()
            return data[:limit]

        monkeypatch.setattr(monitor, "get_history", _fake_history)

    latest_loan = monitor.get_latest_status(dataset="loan_dataset")
    latest_titanic = monitor.get_latest_status(dataset="titanic_dataset")

    assert latest_loan is not None
    assert latest_loan["dataset"] == "loan_dataset"
    assert latest_loan["drift_detected"] is False

    assert latest_titanic is not None
    assert latest_titanic["dataset"] == "titanic_dataset"
    assert latest_titanic["drift_detected"] is True