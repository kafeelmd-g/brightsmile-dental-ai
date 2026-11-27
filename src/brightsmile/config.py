"""Typed application configuration for the BrightSmile Dental AI Suite."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-driven settings supporting keyless local/CI runs and live Gemini opt-in."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        populate_by_name=True,
        extra="ignore",
    )

    llm_provider: Literal["replay_stub", "gemini"] = Field(
        default="replay_stub",
        alias="LLM_PROVIDER",
    )
    gemini_api_key: str | None = Field(
        default=None,
        alias="GEMINI_API_KEY",
    )
    gemini_model: str = Field(
        default="gemini-2.5-flash",
        alias="GEMINI_MODEL",
    )
    data_dir: Path = Field(
        default=Path("./data/runtime"),
        alias="BRIGHTSMILE_DATA_DIR",
    )
    handbook_dir: Path = Field(
        default=Path("./data/handbook"),
        alias="BRIGHTSMILE_HANDBOOK_DIR",
    )
    auth_secret: str = Field(
        default="brightsmile-dev-keyless-hmac-secret-do-not-use-in-prod",
        alias="BRIGHTSMILE_AUTH_SECRET",
    )
    memory_backend: Literal["in_memory", "sqlite", "vertex_ai"] = Field(
        default="in_memory",
        alias="BRIGHTSMILE_MEMORY_BACKEND",
    )
    vertex_ai_project: str = Field(
        default="brightsmile-demo-project",
        alias="VERTEX_AI_PROJECT",
    )
    vertex_ai_location: str = Field(
        default="us-central1",
        alias="VERTEX_AI_LOCATION",
    )
    vertex_ai_memory_bank_id: str = Field(
        default="brightsmile-patient-memory-bank",
        alias="VERTEX_AI_MEMORY_BANK_ID",
    )
    mcp_chaos_mode: Literal["none", "timeout", "conflict", "prompt_injection"] = Field(
        default="none",
        alias="MCP_CHAOS_MODE",
    )
    trace_file: Path = Field(
        default=Path("logs/traces.jsonl"),
        alias="BRIGHTSMILE_TRACE_FILE",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        alias="BRIGHTSMILE_LOG_LEVEL",
    )

    @property
    def calendar_db_path(self) -> Path:
        return self.data_dir / "calendar.db"

    @property
    def clinical_db_path(self) -> Path:
        return self.data_dir / "clinical.db"

    @property
    def billing_db_path(self) -> Path:
        return self.data_dir / "billing.db"

    @property
    def messaging_db_path(self) -> Path:
        return self.data_dir / "messaging.db"

    def require_gemini_key(self) -> str:
        """Return configured Gemini API key or raise ValueError if missing."""
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return self.gemini_api_key
