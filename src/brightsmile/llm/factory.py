"""Factory and ADK LLMRegistry registration for BrightSmile LLM backends."""

from __future__ import annotations

from collections.abc import Mapping

from google.adk.models.registry import LLMRegistry

from brightsmile.config import Settings
from brightsmile.llm.base import LLMBackend
from brightsmile.llm.gemini_backend import GeminiLLMBackend
from brightsmile.llm.replay_backend import DeterministicReplayBackend, ReplayAdkLlm
from brightsmile.security.injection import PromptInjectionGuard
from brightsmile.security.pii import PIIRedactor


def register_brightsmile_llms() -> None:
    """Register BrightSmile's ReplayAdkLlm with Google ADK's LLMRegistry."""
    LLMRegistry.register(ReplayAdkLlm)
    LLMRegistry.resolve.cache_clear()


class LLMBackendFactory:
    """Constructs the configured LLMBackend from Settings (default: keyless replay_stub)."""

    @classmethod
    def create(
        cls,
        settings: Settings | None = None,
        *,
        pii_redactor: PIIRedactor | None = None,
        prompt_guard: PromptInjectionGuard | None = None,
        scripted_responses: Mapping[str, str] | None = None,
    ) -> LLMBackend:
        """Create and return an LLMBackend matching Settings.llm_provider."""
        resolved = settings or Settings(_env_file=None)
        register_brightsmile_llms()

        if resolved.llm_provider == "replay_stub":
            return DeterministicReplayBackend(
                pii_redactor=pii_redactor,
                prompt_guard=prompt_guard,
                scripted_responses=scripted_responses,
            )

        if resolved.llm_provider == "gemini":
            api_key = resolved.require_gemini_key()
            return GeminiLLMBackend(
                api_key=api_key,
                model=resolved.gemini_model,
                pii_redactor=pii_redactor,
                prompt_guard=prompt_guard,
            )

        raise ValueError(f"Unsupported llm_provider: {resolved.llm_provider}")


def create_llm_backend(
    settings: Settings | None = None,
    *,
    pii_redactor: PIIRedactor | None = None,
    prompt_guard: PromptInjectionGuard | None = None,
    scripted_responses: Mapping[str, str] | None = None,
) -> LLMBackend:
    """Convenience wrapper around LLMBackendFactory.create."""
    return LLMBackendFactory.create(
        settings=settings,
        pii_redactor=pii_redactor,
        prompt_guard=prompt_guard,
        scripted_responses=scripted_responses,
    )
