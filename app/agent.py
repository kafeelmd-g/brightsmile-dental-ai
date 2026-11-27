"""ADK Web playground entrypoint exposing ``root_agent`` and ``app`` for ``make playground``."""

from __future__ import annotations

from google.adk.apps import App

from brightsmile.agents.orchestrator import ClinicConciergeOrchestrator
from brightsmile.config import Settings


class BrightSmilePlaygroundFactory:
    """Builds the ADK Web discoverable ``App`` backed by synthetic clinic fixtures."""

    @staticmethod
    def build() -> tuple[ClinicConciergeOrchestrator, App]:
        """Instantiate a seeded orchestrator and ADK ``App`` named ``app``."""
        settings = Settings()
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
