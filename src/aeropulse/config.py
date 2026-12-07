"""Configuration management for AERO-PULSE."""

import os
from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global settings for AERO-PULSE."""

    # Paths
    project_root: Path = Field(default_factory=lambda: Path(__file__).parent.parent.parent)
    data_dir: Path = Field(default_factory=lambda: Path("data"))
    models_dir: Path = Field(default_factory=lambda: Path("models"))
    logs_dir: Path = Field(default_factory=lambda: Path("logs"))
    reports_dir: Path = Field(default_factory=lambda: Path("reports"))
    configs_dir: Path = Field(default_factory=lambda: Path("configs"))

    # MLflow
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment_name: str = "aeropulse"

    # Random seed
    seed: int = 42

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Dashboard
    dashboard_port: int = 8501

    # CMMS
    cmms_adapter: str = "sqlite"
    cmms_db_path: str = "aeropulse_cmms.db"

    # Logging
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


def load_config(config_name: str = "default") -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_name: Name of config file (without .yaml extension)

    Returns:
        Configuration dictionary
    """
    settings = Settings()
    config_path = settings.project_root / settings.configs_dir / f"{config_name}.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    return config


def merge_configs(*config_names: str) -> Dict[str, Any]:
    """Merge multiple configuration files.

    Later configs override earlier ones.

    Args:
        *config_names: Names of config files to merge

    Returns:
        Merged configuration dictionary
    """
    merged = {}
    for name in config_names:
        config = load_config(name)
        merged.update(config)
    return merged


# Global settings instance
settings = Settings()
