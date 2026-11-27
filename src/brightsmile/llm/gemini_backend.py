"""Live Gemini LLM backend with fail-fast API key validation and Surface 1 PII redaction."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from functools import cached_property
from typing import Any, Literal

from google import genai
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from brightsmile.llm.base import LLMBackend, LLMCompletionResult, scrub_llm_request
from brightsmile.security.injection import PromptInjectionGuard
from brightsmile.security.pii import PIIRedactor


class RedactingGeminiAdkLlm(Gemini):
    """ADK Gemini adapter that scrubs outbound LlmRequest text via PIIRedactor before dispatch."""

    _api_key: str = PrivateAttr(default="")
    _pii: PIIRedactor = PrivateAttr(default_factory=PIIRedactor)
    _recorded_prompts: list[str] = PrivateAttr(default_factory=list)

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        pii_redactor: PIIRedactor | None = None,
        recorded_prompts: list[str] | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        super().__init__(model=model)
        self._api_key = api_key
        self._pii = pii_redactor or PIIRedactor()
        self._recorded_prompts = recorded_prompts if recorded_prompts is not None else []

    @cached_property
    def api_client(self) -> genai.Client:
        """Instantiate google.genai.Client using the configured API key."""
        return genai.Client(api_key=self._api_key)

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        """Scrub outbound request with Surface 1 PII redaction before delegating to Gemini."""
        scrubbed_req, redacted_texts = scrub_llm_request(llm_request, self._pii)
        self._recorded_prompts.append("\n".join(redacted_texts))
        async for response in super().generate_content_async(scrubbed_req, stream=stream):
            yield response


class GeminiLLMBackend(LLMBackend):
    """Live Gemini LLM backend requiring GEMINI_API_KEY (or an injected test client)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        settings: Any | None = None,
        pii_redactor: PIIRedactor | None = None,
        prompt_guard: PromptInjectionGuard | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_key = (
            api_key
            if api_key is not None
            else (getattr(settings, "gemini_api_key", None) if settings is not None else None)
        )
        if client is None and (not resolved_key or not str(resolved_key).strip()):
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        super().__init__(
            model=model,
            pii_redactor=pii_redactor,
            prompt_guard=prompt_guard,
        )
        self._api_key: str = str(resolved_key).strip() if resolved_key else ""
        self._client: Any | None = client

    def __repr__(self) -> str:
        return f"GeminiLLMBackend(model={self.model_name!r}, configured={bool(self._api_key)})"

    @property
    def provider_name(self) -> Literal["replay_stub", "gemini"]:
        return "gemini"

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def _complete_async(
        self,
        redacted_prompt: str,
        *,
        system_instruction: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> LLMCompletionResult:
        client = self._get_client()
        config = (
            types.GenerateContentConfig(system_instruction=system_instruction)
            if system_instruction is not None
            else None
        )
        response = await client.aio.models.generate_content(
            model=self.model_name,
            contents=redacted_prompt,
            config=config,
        )
        reply_text = getattr(response, "text", None) or ""
        usage: dict[str, int] = {}
        usage_meta = getattr(response, "usage_metadata", None)
        if usage_meta is not None:
            prompt_tokens = getattr(usage_meta, "prompt_token_count", None)
            cand_tokens = getattr(usage_meta, "candidates_token_count", None)
            if isinstance(prompt_tokens, int):
                usage["prompt_tokens"] = prompt_tokens
            if isinstance(cand_tokens, int):
                usage["completion_tokens"] = cand_tokens

        return LLMCompletionResult(
            text=reply_text,
            provider="gemini",
            model=self.model_name,
            redacted_prompt=redacted_prompt,
            prompt_pii_redacted=False,
            usage=usage,
            metadata={"context_keys": sorted(context.keys()) if context else []},
        )

    def as_adk_llm(self) -> RedactingGeminiAdkLlm:
        """Return a RedactingGeminiAdkLlm bound to this backend's key and PII redactor."""
        return RedactingGeminiAdkLlm(
            api_key=self._api_key,
            model=self.model_name,
            pii_redactor=self._pii,
            recorded_prompts=self._recorded_prompts,
        )
