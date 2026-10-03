"""Configuration settings using Pydantic for type safety and validation."""

from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml


class AppConfig(BaseModel):
    name: str = "DriftGuard"
    version: str = "0.1.0"
    environment: str = "development"


class PathsConfig(BaseModel):
    data_raw: str = "data/raw"
    data_processed: str = "data/processed"
    models: str = "models"
    mlruns: str = "mlruns"


class MLflowConfig(BaseModel):
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "driftguard_experiments"


class DriftConfig(BaseModel):
    threshold: float = Field(0.15, ge=0.0, le=1.0)
    min_drifted_features: int = 3
    warning_threshold: float = Field(0.30, ge=0.0, le=1.0)
    critical_threshold: float = Field(0.50, ge=0.0, le=1.0)
    critical_features_drifted: int = Field(5, ge=1)


class DataConfig(BaseModel):
    training_datasets_root: str = "data/training_datasets"
    production_datasets_root: str = "data/production_datasets"
    selected_task_type: str = "classification"
    selected_dataset: str = "iris"
    target_column: str = "species"
    exclude_columns: List[str] = Field(default_factory=list)
    dataset_targets: dict = Field(default_factory=dict)


class NotificationConfig(BaseModel):
    email_enabled: bool = False
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    from_email: str = ""
    to_emails: List[str] = Field(default_factory=list)

class Settings(BaseSettings):
    app: AppConfig = Field(default_factory=AppConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    notifications: NotificationConfig = Field(default_factory=NotificationConfig)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
    )

    @classmethod
    def from_yaml(cls, config_path: str = "config/config.yaml") -> "Settings":
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            yaml_config = yaml.safe_load(f) or {}

        return cls.model_validate(yaml_config)


# Global settings instance
settings = Settings.from_yaml()