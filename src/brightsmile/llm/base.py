"""Pluggable LLM backend abstraction with Surface 1 PII redaction and ADK BaseLlm helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Coroutine, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, TypeVar

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.genai import types
from pydantic import BaseModel, Field

from brightsmile.models.auth import PromptInjectionError
from brightsmile.security.injection import PromptInjectionGuard
from brightsmile.security.pii import PIIRedactor

_T = TypeVar("_T")


def run_coroutine_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Execute an async coroutine safely from synchronous code, even inside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class LLMMessage(BaseModel):
    """Single role-annotated chat message for structured LLM interactions."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class LLMCompletionResult(BaseModel):
    """Normalized completion result returned by any BrightSmile LLMBackend."""

    text: str
    provider: Literal["replay_stub", "gemini"]
    model: str
    redacted_prompt: str
    prompt_pii_redacted: bool = False
    usage: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


def scrub_llm_request(
    llm_request: LlmRequest,
    pii_redactor: PIIRedactor,
) -> tuple[LlmRequest, list[str]]:
    """Deep-copy an ADK LlmRequest and apply Surface 1 PII redaction to all text parts."""
    scrubbed = llm_request.model_copy(deep=True)
    extracted_texts: list[str] = []

    if scrubbed.contents:
        for content in scrubbed.contents:
            if not content.parts:
                continue
            for part in content.parts:
                if part.text is not None:
                    redacted = pii_redactor.redact_prompt(part.text)
                    part.text = redacted
                    extracted_texts.append(redacted)

    if scrubbed.config is not None and scrubbed.config.system_instruction is not None:
        sys_inst = scrubbed.config.system_instruction
        if isinstance(sys_inst, str):
            scrubbed.config.system_instruction = pii_redactor.redact_prompt(sys_inst)
        elif isinstance(sys_inst, types.Content) and sys_inst.parts:
            for part in sys_inst.parts:
                if part.text is not None:
                    part.text = pii_redactor.redact_prompt(part.text)
        elif isinstance(sys_inst, list):
            new_list: list[Any] = []
            for item in sys_inst:
                if isinstance(item, str):
                    new_list.append(pii_redactor.redact_prompt(item))
                elif isinstance(item, types.Part) and item.text is not None:
                    copied_part = item.model_copy(deep=True)
                    copied_part.text = pii_redactor.redact_prompt(item.text)
                    new_list.append(copied_part)
                else:
                    new_list.append(item)
            scrubbed.config.system_instruction = new_list

    return scrubbed, extracted_texts


class LLMBackend(ABC):
    """Abstract base class for pluggable BrightSmile LLM backends with Surface 1 PII scrubbing."""

    def __init__(
        self,
        *,
        model: str,
        pii_redactor: PIIRedactor | None = None,
        prompt_guard: PromptInjectionGuard | None = None,
    ) -> None:
        self._model = model
        self._pii = pii_redactor or PIIRedactor()
        self._prompt_guard = prompt_guard or PromptInjectionGuard()
        self._recorded_prompts: list[str] = []

    @property
    @abstractmethod
    def provider_name(self) -> Literal["replay_stub", "gemini"]:
        """Return the provider identifier ('replay_stub' or 'gemini')."""

    @property
    def model_name(self) -> str:
        """Return the configured model identifier."""
        return self._model

    @property
    def recorded_prompts(self) -> list[str]:
        """Return a shallow copy of all PII-redacted prompts dispatched through this backend."""
        return list(self._recorded_prompts)

    def prepare_prompt(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        enforce_injection_guard: bool = False,
    ) -> tuple[str, str | None, bool]:
        """Inspect optional prompt injection and apply Surface 1 PII redaction."""
        if enforce_injection_guard:
            inspection = self._prompt_guard.inspect(prompt, source="llm_prompt")
            if inspection.blocked:
                raise PromptInjectionError(
                    f"Prompt injection blocked before LLM dispatch: "
                    f"{', '.join(inspection.matched_rules)}",
                    {"source": "llm_prompt", "matched_rules": inspection.matched_rules},
                )

        redacted_prompt = self._pii.redact_prompt(prompt)
        redacted_sys = (
            self._pii.redact_prompt(system_instruction)
            if system_instruction is not None
            else None
        )
        was_redacted = (redacted_prompt != prompt) or (
            system_instruction is not None and redacted_sys != system_instruction
        )
        return redacted_prompt, redacted_sys, was_redacted

    async def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        context: Mapping[str, Any] | None = None,
        enforce_injection_guard: bool = False,
    ) -> LLMCompletionResult:
        """Scrub outbound prompt/context for PII and generate a completion asynchronously."""
        redacted_prompt, redacted_sys, was_redacted = self.prepare_prompt(
            prompt,
            system_instruction=system_instruction,
            enforce_injection_guard=enforce_injection_guard,
        )
        redacted_ctx = (
            self._pii.redact_mapping(dict(context)) if context is not None else None
        )
        self._recorded_prompts.append(redacted_prompt)
        result = await self._complete_async(
            redacted_prompt,
            system_instruction=redacted_sys,
            context=redacted_ctx,
        )
        if was_redacted and not result.prompt_pii_redacted:
            return result.model_copy(update={"prompt_pii_redacted": True})
        return result

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        context: Mapping[str, Any] | None = None,
        enforce_injection_guard: bool = False,
    ) -> LLMCompletionResult:
        """Alias for generate_text_sync."""
        return self.generate_text_sync(
            prompt,
            system_instruction=system_instruction,
            context=context,
            enforce_injection_guard=enforce_injection_guard,
        )

    def generate_text_sync(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        context: Mapping[str, Any] | None = None,
        enforce_injection_guard: bool = False,
    ) -> LLMCompletionResult:
        """Synchronous convenience wrapper around generate_text."""
        return run_coroutine_sync(
            self.generate_text(
                prompt,
                system_instruction=system_instruction,
                context=context,
                enforce_injection_guard=enforce_injection_guard,
            )
        )

    @abstractmethod
    async def _complete_async(
        self,
        redacted_prompt: str,
        *,
        system_instruction: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> LLMCompletionResult:
        """Execute provider-specific completion on an already PII-redacted prompt."""

    @abstractmethod
    def as_adk_llm(self) -> BaseLlm:
        """Return a Google ADK BaseLlm instance backed by this provider."""
