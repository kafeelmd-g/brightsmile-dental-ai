"""Deterministic keyless replay LLM backend and ADK BaseLlm adapter."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from typing import Any, Literal

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from brightsmile.llm.base import LLMBackend, LLMCompletionResult, scrub_llm_request
from brightsmile.security.injection import PromptInjectionGuard
from brightsmile.security.pii import PIIRedactor

REPLAY_MODEL_NAME = "replay-stub-brightsmile-v1"

_DEFAULT_CLINIC_REPLY = (
    "I have processed your BrightSmile Dental Studio request using our synthetic clinic "
    "workflows. Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."
)


def _select_deterministic_reply(
    redacted_prompt: str,
    scripted_responses: Mapping[str, str],
    default_response: str,
) -> str:
    """Resolve a deterministic reply from scripted overrides or BrightSmile intent rules."""
    lowered = redacted_prompt.lower()
    for trigger, response in scripted_responses.items():
        if trigger.lower() in lowered:
            return response

    if any(kw in lowered for kw in ("urgent-triage", "red-flag", "facial swelling", "hb-sec-01")):
        return (
            "Urgent triage alert (HB-SEC-01): please seek immediate emergency evaluation "
            "or contact the BrightSmile urgent triage hotline at (555) 010-9111. "
            "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."
        )
    if any(kw in lowered for kw in ("morning huddle", "huddle", "daily schedule")):
        return (
            "Your morning huddle board is ready with patient allergy, anxiety buffer, "
            "and remaining insurance benefit alerts. "
            "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."
        )
    if any(kw in lowered for kw in ("approval", "hitl", "dentist-approval", "pending_approval")):
        return (
            "A handbook-grounded treatment plan draft is ready for your clinical review "
            "and approval before any patient summary is dispatched. "
            "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."
        )
    if any(kw in lowered for kw in ("split_benefit_year", "annual max", "quote", "self_pay")):
        return (
            "Your itemized dental quote has been calculated in exact cents with benefit-cap "
            "and pre-authorization guidance. "
            "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."
        )
    if any(kw in lowered for kw in ("reschedule", "cancel", "follow-up", "followup")):
        return (
            "Your appointment schedule and follow-up reminders have been synchronized. "
            "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."
        )
    if any(kw in lowered for kw in ("book", "slot", "appointment", "sensitivity", "cleaning")):
        return (
            "Here are conflict-free appointment slots matched to clinic requirements and "
            "patient comfort preferences. "
            "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."
        )
    return default_response


class ReplayAdkLlm(BaseLlm):
    """Google ADK BaseLlm implementation for keyless deterministic replay execution."""

    model: str = REPLAY_MODEL_NAME

    _pii: PIIRedactor = PrivateAttr(default_factory=PIIRedactor)
    _scripted_responses: dict[str, str] = PrivateAttr(default_factory=dict)
    _recorded_prompts: list[str] = PrivateAttr(default_factory=list)
    _default_response: str = PrivateAttr(default=_DEFAULT_CLINIC_REPLY)

    def __init__(
        self,
        *,
        model: str = REPLAY_MODEL_NAME,
        pii_redactor: PIIRedactor | None = None,
        scripted_responses: Mapping[str, str] | None = None,
        recorded_prompts: list[str] | None = None,
        default_response: str = _DEFAULT_CLINIC_REPLY,
    ) -> None:
        super().__init__(model=model)
        self._pii = pii_redactor or PIIRedactor()
        self._scripted_responses = dict(scripted_responses or {})
        self._recorded_prompts = recorded_prompts if recorded_prompts is not None else []
        self._default_response = default_response

    @classmethod
    def supported_models(cls) -> list[str]:
        """Return regex patterns matched by ADK LLMRegistry."""
        return [r"replay-stub.*", r"brightsmile-replay.*"]

    @property
    def recorded_prompts(self) -> list[str]:
        """Return a shallow copy of PII-scrubbed prompts received via ADK calls."""
        return list(self._recorded_prompts)

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        """Scrub outbound ADK LlmRequest for PII and yield a deterministic LlmResponse."""
        _ = stream
        _, redacted_texts = scrub_llm_request(llm_request, self._pii)
        joined_prompt = "\n".join(redacted_texts)
        self._recorded_prompts.append(joined_prompt)

        reply = _select_deterministic_reply(
            joined_prompt,
            self._scripted_responses,
            self._default_response,
        )
        yield LlmResponse(
            model_version=self.model,
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=reply)],
            ),
            partial=False,
            turn_complete=True,
        )


class DeterministicReplayBackend(LLMBackend):
    """Keyless, network-free deterministic LLM backend for local runs and CI."""

    def __init__(
        self,
        *,
        model: str = REPLAY_MODEL_NAME,
        pii_redactor: PIIRedactor | None = None,
        prompt_guard: PromptInjectionGuard | None = None,
        scripted_responses: Mapping[str, str] | None = None,
        default_response: str | None = None,
    ) -> None:
        super().__init__(
            model=model,
            pii_redactor=pii_redactor,
            prompt_guard=prompt_guard,
        )
        self._scripted_responses: dict[str, str] = dict(scripted_responses or {})
        self._default_response: str = default_response or _DEFAULT_CLINIC_REPLY

    @property
    def provider_name(self) -> Literal["replay_stub", "gemini"]:
        return "replay_stub"

    async def _complete_async(
        self,
        redacted_prompt: str,
        *,
        system_instruction: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> LLMCompletionResult:
        _ = system_instruction
        reply = _select_deterministic_reply(
            redacted_prompt,
            self._scripted_responses,
            self._default_response,
        )
        return LLMCompletionResult(
            text=reply,
            provider="replay_stub",
            model=self.model_name,
            redacted_prompt=redacted_prompt,
            prompt_pii_redacted=False,
            usage={
                "prompt_tokens": len(redacted_prompt.split()),
                "completion_tokens": len(reply.split()),
            },
            metadata={"context_keys": sorted(context.keys()) if context else []},
        )

    def as_adk_llm(self) -> ReplayAdkLlm:
        """Return a ReplayAdkLlm sharing this backend's PII redactor and prompt log."""
        return ReplayAdkLlm(
            model=self.model_name,
            pii_redactor=self._pii,
            scripted_responses=self._scripted_responses,
            recorded_prompts=self._recorded_prompts,
            default_response=self._default_response,
        )
