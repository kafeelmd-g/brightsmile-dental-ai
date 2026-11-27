"""Unit tests verifying rubric-hardening upgrades across all 4 architecture dimensions."""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from typing import get_type_hints

import pytest

from brightsmile.agents.orchestrator import ClinicConciergeOrchestrator
from brightsmile.config import Settings
from brightsmile.llm.router import ModelRouter, ModelTier
from brightsmile.memory.manager import BrightSmileMemoryManager
from brightsmile.models.tool_schemas import (
    AvailableSlotsResponse,
    QuoteCalculationResponse,
    ToolErrorResponse,
)
from brightsmile.storage.database import ClinicStorageBundle
from brightsmile.storage.handbook_rag import HandbookRAGService
from brightsmile.storage.seeder import ClinicSeeder
from brightsmile.tools.billing_tools import BillingToolset
from brightsmile.tools.calendar_tools import CalendarToolset
from brightsmile.tools.clinical_tools import ClinicalKBToolset
from brightsmile.tools.messaging_tools import MessagingToolset


class TestToolAndInterfaceDesign:
    """Verify strict Pydantic schemas, parameter docstrings, and graceful error handling."""

    def test_all_17_adk_tools_have_parameter_docstrings_and_pydantic_return_types(
        self, tmp_path: Path
    ) -> None:
        storage = ClinicStorageBundle(tmp_path)
        ClinicSeeder(seed=42).seed_all(storage)
        rag = HandbookRAGService(Path("data/handbook"))

        all_tools = [
            *CalendarToolset(
                storage.calendar, storage.billing, messaging_repo=storage.messaging
            ).as_adk_tools(),
            *ClinicalKBToolset(storage.clinical, rag).as_adk_tools(),
            *BillingToolset(storage.billing).as_adk_tools(),
            *MessagingToolset(storage.messaging, storage.clinical).as_adk_tools(),
        ]
        assert len(all_tools) == 17

        for tool in all_tools:
            func = tool.func
            doc = inspect.getdoc(func) or ""
            assert "Args:" in doc, f"Tool '{func.__name__}' missing Args section in docstring"
            assert "Returns:" in doc, f"Tool '{func.__name__}' missing Returns section in docstring"
            sig = inspect.signature(func)
            for param_name in sig.parameters:
                assert f"{param_name}:" in doc, (
                    f"Tool '{func.__name__}' docstring missing param '{param_name}'"
                )
            hints = get_type_hints(func)
            assert "return" in hints
            assert "ToolErrorResponse" in str(hints["return"])

        storage.close()

    def test_adk_tools_return_pydantic_models_and_graceful_errors(self, tmp_path: Path) -> None:
        storage = ClinicStorageBundle(tmp_path)
        ClinicSeeder(seed=42).seed_all(storage)

        cal_tools = {
            t.func.__name__: t.func
            for t in CalendarToolset(
                storage.calendar, storage.billing, messaging_repo=storage.messaging
            ).as_adk_tools()
        }
        bill_tools = {
            t.func.__name__: t.func for t in BillingToolset(storage.billing).as_adk_tools()
        }

        # Happy path returns strict Pydantic model
        slots_res = cal_tools["find_available_slots"](
            procedure_code="BS-110",
            date_from="2026-12-03",
            date_to="2026-12-03",
            duration_min=30,
        )
        assert isinstance(slots_res, AvailableSlotsResponse)
        assert slots_res.status == "ok"

        quote_res = bill_tools["calculate_quote"](
            patient_id="pat_maya",
            procedure_codes=["BS-110"],
            mode="insurance",
        )
        assert isinstance(quote_res, QuoteCalculationResponse)
        assert quote_res.status == "ok"

        # Error paths return graceful ToolErrorResponse instead of raising exceptions
        err_discount = bill_tools["calculate_quote"](
            patient_id="pat_maya",
            procedure_codes=["BS-320"],
            mode="self_pay",
            self_pay_discount_pct=100,
        )
        assert isinstance(err_discount, ToolErrorResponse)
        assert err_discount.status == "error"
        assert err_discount.error_code == "ERR_DISCOUNT_POLICY_VIOLATION"
        assert err_discount.suggested_action != ""

        err_duration = cal_tools["find_available_slots"](
            procedure_code="BS-310",
            date_from="2026-12-03",
            date_to="2026-12-03",
            duration_min=10,
        )
        assert isinstance(err_duration, ToolErrorResponse)
        assert err_duration.error_code == "ERR_DURATION_TOO_SHORT"

        storage.close()


class TestStrategicModelRouting:
    """Verify ModelRouter selects fast, standard, and reasoning tiers dynamically."""

    def test_live_gemini_routes_across_three_tiers(self) -> None:
        settings = Settings(
            _env_file=None,
            LLM_PROVIDER="gemini",
            GEMINI_API_KEY="synthetic-test-key",
            GEMINI_FAST_MODEL="gemini-2.5-flash-lite",
            GEMINI_MODEL="gemini-2.5-flash",
            GEMINI_REASONING_MODEL="gemini-2.5-pro",
        )
        router = ModelRouter(settings)

        fast_route = router.select_model("slot_discovery")
        std_route = router.select_model("booking_concierge")
        reason_route = router.select_model("clinical_plan_drafting")

        assert fast_route.tier == ModelTier.FAST
        assert fast_route.model_name == "gemini-2.5-flash-lite"
        assert std_route.tier == ModelTier.STANDARD
        assert std_route.model_name == "gemini-2.5-flash"
        assert reason_route.tier == ModelTier.REASONING
        assert reason_route.model_name == "gemini-2.5-pro"

    def test_keyless_replay_mode_preserves_tier_labels(self) -> None:
        router = ModelRouter(Settings(_env_file=None, LLM_PROVIDER="replay_stub"))
        assert router.select_model("followup_formatting").model_name == "replay-stub-fast"
        assert router.select_model("quote_optimization").model_name == "replay-stub-standard"
        assert router.select_model("clinical_plan_drafting").model_name == "replay-stub-reasoning"


class TestAsyncBackgroundMemory:
    """Verify non-blocking background memory writes in both async and sync contexts."""

    @pytest.mark.asyncio
    async def test_schedule_background_memory_uses_asyncio_task_without_blocking(
        self, tmp_path: Path
    ) -> None:
        manager = BrightSmileMemoryManager(backend_name="sqlite", data_dir=tmp_path)
        try:
            task = manager.schedule_background_memory(
                user_id="pat_maya",
                session_id="sess_bg_async",
                text="Maya Lin prefers Thursday mornings via SMS.",
                category="patient_preference",
            )
            assert isinstance(task, asyncio.Task)
            recalled = await manager.recall(user_id="pat_maya", query="morning SMS")
            assert len(recalled) >= 1
            assert "Maya Lin" not in recalled[0].text
            assert "[REDACTED_NAME]" in recalled[0].text
        finally:
            manager.close()


class TestPreExecutionIntentObservability:
    """Verify agents explicitly log and trace intended actions prior to execution."""

    def test_orchestrator_and_specialists_emit_pre_execution_intent_events(
        self, tmp_path: Path
    ) -> None:
        settings = Settings(
            _env_file=None,
            BRIGHTSMILE_DATA_DIR=tmp_path,
            BRIGHTSMILE_TRACE_FILE=tmp_path / "traces.jsonl",
        )
        orch = ClinicConciergeOrchestrator.from_settings(settings, seed=True, retain_logs=True)
        try:
            token = orch.security.auth.issue_user_token(
                sub="pat_maya",
                role="patient",
                scopes=["patient:read", "patient:book", "patient:quote"],
            )
            resp = orch.handle_turn(
                user_token=token,
                message="I have cold sensitivity on my lower right molar, Thursday morning?",
                session_id="sess_intent_test",
            )
            assert resp.status == "completed"

            records = orch.logger.records
            intent_records = [r for r in records if r["event"] == "agent_action_intended"]
            completed_idx = next(
                i for i, r in enumerate(records) if r["event"] == "orchestrator_turn_completed"
            )
            first_intent_idx = next(
                i for i, r in enumerate(records) if r["event"] == "agent_action_intended"
            )

            assert len(intent_records) >= 2
            assert first_intent_idx < completed_idx
            assert any(
                r["details"].get("target_agent") == "scheduling_agent"
                and r["details"].get("model_tier") == "fast"
                for r in intent_records
            )
            assert any(
                r["details"].get("tool_name") == "find_available_slots" for r in intent_records
            )
        finally:
            orch.close()
