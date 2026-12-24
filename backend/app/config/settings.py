"""Centralized, environment-driven application settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded from environment variables and an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "TylerByrnes"
    app_version: str = "0.1.0"
    app_env: Literal["development", "testing", "staging", "production"] = "development"
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"

    # Local model runtime.
    local_ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_executable_path: Path = Path("ollama")
    ollama_models_path: Path = Path("models/ollama")
    ollama_startup_timeout_seconds: int = Field(default=30, ge=1, le=300)

    # GPU memory safety and runtime configuration.
    gpu_vram_reserve_mb: int = Field(default=512, ge=0)
    gpu_runtime_overhead_mb: int = Field(default=512, ge=0)

    # Database
    database_enabled: bool = False

    db_host: str = "127.0.0.1"
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = "tylerbyrnes"

    # Normal application database account
    db_app_username: str = "tylerbyrnes_app"
    db_app_password: SecretStr = SecretStr("")

    # Separate database migration account
    db_migrator_username: str = "tylerbyrnes_migrator"
    db_migrator_password: SecretStr = SecretStr("")

    @model_validator(mode="after")
    def validate_configuration(self) -> "Settings":
        """Validate runtime URL and database configuration."""

        parsed_runtime_url = urlsplit(self.local_ollama_base_url)
        if (
            parsed_runtime_url.scheme != "http"
            or parsed_runtime_url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed_runtime_url.username is not None
            or parsed_runtime_url.password is not None
            or parsed_runtime_url.query
            or parsed_runtime_url.fragment
        ):
            raise ValueError(
                "LOCAL_OLLAMA_BASE_URL must be an HTTP URL on localhost/loopback."
            )

        if self.database_enabled:
            required_values = {
                "DB_HOST": self.db_host,
                "DB_NAME": self.db_name,
                "DB_APP_USERNAME": self.db_app_username,
                "DB_MIGRATOR_USERNAME": self.db_migrator_username,
            }

            missing = [
                name for name, value in required_values.items() if not value.strip()
            ]

            if not self.db_app_password.get_secret_value():
                missing.append("DB_APP_PASSWORD")

            if not self.db_migrator_password.get_secret_value():
                missing.append("DB_MIGRATOR_PASSWORD")

            if missing:
                raise ValueError(
                    "Database is enabled, but required settings are missing: "
                    + ", ".join(missing)
                )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings instance."""

    return Settings()
