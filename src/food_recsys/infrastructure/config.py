"""Centralized typed application settings loaded from environment / .env."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Runtime configuration for storage, feature store, security, and ML artifacts."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://recsys:recsys@localhost:5433/food_recsys"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_pool_timeout: int = 30
    redis_url: str = "redis://localhost:6380/0"
    feature_ttl_seconds: int = 3600
    api_key: str = "dev-recsys-key"
    rate_limit_per_minute: int = 120
    cors_origins: str = "http://localhost:5173,http://localhost:3000"
    artifacts_dir: Path = Path("artifacts")
    data_dir: Path = Path("data")
    random_seed: int = 42
