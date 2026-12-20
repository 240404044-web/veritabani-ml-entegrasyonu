"""Uygulama yapılandırma ayarları."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Ortam değişkenlerinden okunan uygulama ayarları."""

    database_url: str = "postgresql://postgres:postgres123@localhost:5432/churn_db"
    redis_url: str = "redis://localhost:6379/0"
    artifact_dir: Path = Path("/app/artifacts")
    auto_seed_on_startup: bool = True
    auto_train_on_startup: bool = True
    seed_customer_count: int = 3000
    cache_ttl_seconds: int = 60

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
