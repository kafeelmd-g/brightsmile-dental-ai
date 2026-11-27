"""Pluggable keyless LLM package for the BrightSmile Dental AI Suite."""

from __future__ import annotations

from brightsmile.llm.base import (
    LLMBackend,
    LLMCompletionResult,
    LLMMessage,
    run_coroutine_sync,
    scrub_llm_request,
)
from brightsmile.llm.factory import (
    LLMBackendFactory,
    create_llm_backend,
    register_brightsmile_llms,
)
from brightsmile.llm.gemini_backend import GeminiLLMBackend, RedactingGeminiAdkLlm
from brightsmile.llm.replay_backend import (
    REPLAY_MODEL_NAME,
    DeterministicReplayBackend,
    ReplayAdkLlm,
)
from brightsmile.llm.router import ModelRouteDecision, ModelRouter, ModelTier

__all__ = [
    "REPLAY_MODEL_NAME",
    "DeterministicReplayBackend",
    "GeminiLLMBackend",
    "LLMBackend",
    "LLMBackendFactory",
    "LLMCompletionResult",
    "LLMMessage",
    "ModelRouteDecision",
    "ModelRouter",
    "ModelTier",
    "RedactingGeminiAdkLlm",
    "ReplayAdkLlm",
    "create_llm_backend",
    "register_brightsmile_llms",
    "run_coroutine_sync",
    "scrub_llm_request",
]
