"""ADK Web playground entrypoint exposing ``root_agent`` and ``app`` for ``make playground``."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.apps import App

from brightsmile.agents.orchestrator import ClinicConciergeOrchestrator
from brightsmile.config import Settings

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class BrightSmilePlaygroundFactory:
    """Builds the ADK Web discoverable ``App`` backed by synthetic clinic fixtures."""

    @staticmethod
    def load_local_env(project_root: Path = _PROJECT_ROOT) -> Settings:
        """Load repository ``.env`` into ``os.environ`` (without overwriting explicit env vars)."""
        env_path = project_root / ".env"
        if env_path.is_file():
            load_dotenv(env_path, override=False)

        settings = Settings()
        resolved_key = settings.resolved_gemini_api_key
        if resolved_key:
            os.environ.setdefault("GEMINI_API_KEY", resolved_key)
            os.environ.setdefault("GOOGLE_API_KEY", resolved_key)
        if settings.google_genai_use_vertexai:
            os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
            if settings.google_cloud_project:
                os.environ.setdefault("GOOGLE_CLOUD_PROJECT", settings.google_cloud_project)
            os.environ.setdefault("GOOGLE_CLOUD_LOCATION", settings.google_cloud_location)
        return settings

    @classmethod
    def build(cls) -> tuple[ClinicConciergeOrchestrator, App]:
        """Instantiate a seeded orchestrator and ADK ``App`` named ``app``."""
        settings = cls.load_local_env()
        orchestrator = ClinicConciergeOrchestrator.from_settings(
            settings,
            seed=True,
            retain_logs=True,
        )
        adk_app = App(
            name="app",
            root_agent=orchestrator.adk_app.root_agent,
            resumability_config=orchestrator.resumability_config,
            events_compaction_config=orchestrator.events_compaction_config,
        )
        return orchestrator, adk_app


_orchestrator, app = BrightSmilePlaygroundFactory.build()
root_agent = app.root_agent
