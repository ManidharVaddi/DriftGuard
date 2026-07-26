"""Configuration settings using Pydantic for type safety and validation."""
from pathlib import Path
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml
from typing import Any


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
    tracking_uri: str = "http://127.0.0.1:5000"
    experiment_name: str = "driftguard_experiments"


class DriftConfig(BaseModel):
    threshold: float = Field(0.15, ge=0.0, le=1.0)
    reference_dataset: str = "data/reference/reference.csv"


class Settings(BaseSettings):
    app: AppConfig = Field(default_factory=AppConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore"
    )

    @classmethod
    def from_yaml(cls, config_path: str = "config/config.yaml") -> "Settings":
        """Load settings from YAML file."""
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, "r", encoding="utf-8") as f:
            yaml_config = yaml.safe_load(f) or {}
        
        # Convert nested dict to Settings
        return cls.model_validate(yaml_config)


# Global settings instance
settings = Settings.from_yaml()