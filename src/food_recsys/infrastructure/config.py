"""Centralized typed application settings loaded from environment / .env."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Runtime configuration for storage, feature store, and ML artifacts."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://recsys:recsys@localhost:5432/food_recsys"
    redis_url: str = "redis://localhost:6379/0"
    feature_ttl_seconds: int = 3600
    artifacts_dir: Path = Path("artifacts")
    data_dir: Path = Path("data")
    random_seed: int = 42
