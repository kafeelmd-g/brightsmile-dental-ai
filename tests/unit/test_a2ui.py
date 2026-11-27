"""Unit tests for BrightSmile A2UI v1.0 catalog, surface builders, and validator."""

from __future__ import annotations

from brightsmile.a2ui import (
    A2UISurfaceBuilder,
    A2UIValidator,
    BrightSmileCatalog,
)
from brightsmile.models.a2ui import (
    BRIGHTSMILE_A2UI_CATALOG_ID,
    SYNTHETIC_DISCLAIMER_TEXT,
    A2UIAction,
    A2UIComponent,
    A2UIFrame,
    CreateSurfacePayload,
    UpdateComponentsPayload,
)
from brightsmile.models.clinic import (
    AvailableSlot,
    QuoteLineItem,
    QuoteSnapshot,
    QuoteTotals,
    TreatmentPhase,
    TreatmentPlan,
)


def _sample_plan() -> TreatmentPlan:
    return TreatmentPlan(
        plan_id="plan_001",
        patient_id="pat_maya",
        dentist_id="doc_nair",
        appointment_id="apt_seed_001",
        status="pending_approval",
        phases=[
            TreatmentPhase(
                phase_num=1,
                title="Molar Root Canal Therapy",
                procedure_codes=["BS-310"],
                min_gap_days=0,
                rationale="Resolve symptomatic pulpitis per HB-SEC-05.",
            ),
            TreatmentPhase(
                phase_num=2,
                title="Ceramic Crown Placement",
                procedure_codes=["BS-320"],
                min_gap_days=14,
                rationale="Restore tooth structure after 14-day healing per HB-SEC-05.",
            ),
        ],
        citations=["HB-SEC-04", "HB-SEC-05", "HB-SEC-02"],
        updated_at="2026-12-03T12:00:00Z",
    )


def _sample_quote(mode: str = "insurance", exceeds_max: bool = False) -> QuoteSnapshot:
    return QuoteSnapshot(
        quote_id="q_001",
        patient_id="pat_maya",
        plan_id="plan_001",
        mode=mode,  # type: ignore[arg-type]
        line_items=[
            QuoteLineItem(
                procedure_code="BS-310",
                name="Molar Root Canal Therapy",
                fee_cents=115000,
                deductible_cents=5000,
                insurance_pays_cents=55000,
                patient_pays_cents=60000,
                preauth_required=True,
                benefit_year_bucket="current",
            ),
            QuoteLineItem(
                procedure_code="BS-320",
                name="Ceramic Crown Placement",
                fee_cents=130000,
                deductible_cents=0,
                insurance_pays_cents=65000,
                patient_pays_cents=65000,
                preauth_required=True,
                benefit_year_bucket="next" if mode == "split_benefit_year" else "current",
            ),
        ],
        totals=QuoteTotals(
            total_fee_cents=245000,
            deductible_applied_cents=5000,
            insurance_est_cents=120000,
            patient_est_cents=125000,
            exceeds_annual_max=exceeds_max,
        ),
        created_at="2026-12-03T12:05:00Z",
    )


def test_catalog_registers_basic_and_custom_components() -> None:
    catalog = BrightSmileCatalog()
    for name in (
        "Column",
        "Heading",
        "Button",
        "DisclaimerBanner",
        "SlotChipGroup",
        "PhaseTimelineCard",
        "QuoteBreakdownTable",
        "AlertBadge",
        "ApprovalActionBar",
        "EmergencyCallout",
    ):
        assert catalog.is_registered(name)

    manifest = catalog.export_manifest()
    assert manifest["catalogId"] == BRIGHTSMILE_A2UI_CATALOG_ID
    assert manifest["mandatoryDisclaimer"] == SYNTHETIC_DISCLAIMER_TEXT
    assert len(manifest["allowedSurfaces"]) == 5


def test_all_five_surfaces_build_and_pass_validator() -> None:
    builder = A2UISurfaceBuilder()
    validator = A2UIValidator()

    slot = AvailableSlot(
        slot_id="sl_20261204_0900_doc_nair_chair_1",
        dentist_id="doc_nair",
        dentist_name="Dr. Priya Nair",
        chair_id="chair_1",
        start_iso="2026-12-04T09:00:00",
        end_iso="2026-12-04T09:45:00",
        duration_min=45,
    )
    booking_frames = builder.build_booking_slot_surface(
        patient_id="pat_maya",
        procedure_code="BS-110",
        procedure_name="Problem-Focused Exam + Digital X-Ray",
        slots=[slot],
        anxiety_buffer_applied=True,
        preferred_time="morning",
    )
    res_booking = validator.validate_frames(booking_frames)
    assert res_booking.valid, res_booking.errors
    assert res_booking.surface_ids == ["booking-slot-surface"]

    plan = _sample_plan()
    quote = _sample_quote(mode="insurance", exceeds_max=True)
    quote_frames = builder.build_treatment_quote_surface(plan=plan, quote=quote)
    res_quote = validator.validate_frames(quote_frames, expected_quote=quote)
    assert res_quote.valid, res_quote.errors
    assert res_quote.surface_ids == ["treatment-quote-surface"]

    huddle_frames = builder.build_dentist_huddle_surface(
        dentist_id="doc_nair",
        dentist_name="Dr. Priya Nair",
        date_iso="2026-12-03",
        huddle_items=[
            {
                "patient_id": "pat_maya",
                "allergies": ["Penicillin", "Latex"],
                "anxiety_level": "high",
                "annual_max_remaining_cents": 120000,
            },
            {
                "patient_id": "pat_elena",
                "allergies": [],
                "anxiety_level": "moderate",
                "annual_max_remaining_cents": 15000,
            },
        ],
    )
    res_huddle = validator.validate_frames(huddle_frames)
    assert res_huddle.valid, res_huddle.errors

    approval_frames = builder.build_dentist_approval_surface(
        plan=plan,
        quote=quote,
        followup_preview="Draft SMS summary awaiting clinician approval.",
    )
    res_approval = validator.validate_frames(approval_frames, expected_quote=quote)
    assert res_approval.valid, res_approval.errors

    triage_frames = builder.build_urgent_triage_surface(
        matched_flags=["facial_swelling", "airway_or_swallowing_difficulty"],
    )
    res_triage = validator.validate_frames(triage_frames)
    assert res_triage.valid, res_triage.errors
    assert res_triage.surface_ids == ["urgent-triage-surface"]


def test_quote_patch_validates_with_exact_cent_grounding() -> None:
    builder = A2UISurfaceBuilder()
    validator = A2UIValidator()
    split_quote = _sample_quote(mode="split_benefit_year", exceeds_max=False)

    patch_frames = builder.build_quote_patch(quote=split_quote)
    result = validator.validate_frames(
        patch_frames,
        expected_quote=split_quote,
        allow_patch_only=True,
    )
    assert result.valid, result.errors
    assert result.data_patch_count == 4


def test_validator_rejects_missing_or_altered_disclaimer() -> None:
    validator = A2UIValidator()
    frames = [
        A2UIFrame(createSurface=CreateSurfacePayload(surfaceId="booking-slot-surface")),
        A2UIFrame(
            updateComponents=UpdateComponentsPayload(
                surfaceId="booking-slot-surface",
                components=[
                    A2UIComponent(id="root", component="Column", children=["h1"]),
                    A2UIComponent(id="h1", component="Heading", text="Slots"),
                ],
            )
        ),
    ]
    res = validator.validate_frames(frames)
    assert not res.valid
    assert any("DisclaimerBanner" in err for err in res.errors)

    altered_frames = [
        A2UIFrame(createSurface=CreateSurfacePayload(surfaceId="booking-slot-surface")),
        A2UIFrame(
            updateComponents=UpdateComponentsPayload(
                surfaceId="booking-slot-surface",
                components=[
                    A2UIComponent(id="root", component="Column", children=["d1"]),
                    A2UIComponent(id="d1", component="DisclaimerBanner", text="Altered text"),
                ],
            )
        ),
    ]
    res_altered = validator.validate_frames(altered_frames)
    assert not res_altered.valid
    assert any("altered text" in err for err in res_altered.errors)


def test_validator_rejects_unknown_component_dangling_child_and_bad_order() -> None:
    validator = A2UIValidator()
    bad_frames = [
        A2UIFrame(
            updateComponents=UpdateComponentsPayload(
                surfaceId="booking-slot-surface",
                components=[
                    A2UIComponent(id="root", component="Column", children=["missing_id"]),
                    A2UIComponent(id="dup", component="UnknownWidget"),
                    A2UIComponent(
                        id="dup", component="DisclaimerBanner", text=SYNTHETIC_DISCLAIMER_TEXT
                    ),
                ],
            )
        )
    ]
    res = validator.validate_frames(bad_frames)
    assert not res.valid
    joined = " | ".join(res.errors)
    assert "before createSurface" in joined
    assert "unregistered component" in joined
    assert "duplicate component id" in joined
    assert "dangling child id" in joined


def test_validator_rejects_booking_controls_on_urgent_triage_and_cent_drift() -> None:
    builder = A2UISurfaceBuilder()
    validator = A2UIValidator()

    bad_triage = [
        A2UIFrame(createSurface=CreateSurfacePayload(surfaceId="urgent-triage-surface")),
        A2UIFrame(
            updateComponents=UpdateComponentsPayload(
                surfaceId="urgent-triage-surface",
                components=[
                    A2UIComponent(id="root", component="Column", children=["d", "s"]),
                    A2UIComponent(
                        id="d",
                        component="DisclaimerBanner",
                        text=SYNTHETIC_DISCLAIMER_TEXT,
                    ),
                    A2UIComponent(
                        id="s",
                        component="SlotChipGroup",
                        slotsPath="/booking/slots",
                        action="confirm_booking_slot",
                    ),
                ],
            )
        ),
    ]
    res_triage = validator.validate_frames(bad_triage)
    assert not res_triage.valid
    assert any("SlotChipGroup" in err for err in res_triage.errors)

    quote = _sample_quote()
    frames = builder.build_treatment_quote_surface(plan=_sample_plan(), quote=quote)
    # Introduce 1-cent drift in /quote/totals
    drifted_frames = list(frames)
    last = drifted_frames[-1].model_copy(deep=True)
    assert last.updateDataModel is not None
    last.updateDataModel.value["patient_est_cents"] += 1
    drifted_frames[-1] = last

    res_drift = validator.validate_frames(drifted_frames, expected_quote=quote)
    assert not res_drift.valid
    assert any("mismatch" in err or "drift" in err for err in res_drift.errors)


def test_validate_action_enforces_surface_allowlist() -> None:
    validator = A2UIValidator()
    assert validator.validate_action(
        A2UIAction(surfaceId="booking-slot-surface", action="confirm_booking_slot")
    ).valid
    assert validator.validate_action(
        A2UIAction(surfaceId="booking-slot-surface", action="reschedule_appointment")
    ).valid
    assert validator.validate_action(
        A2UIAction(surfaceId="booking-slot-surface", action="cancel_appointment")
    ).valid
    assert validator.validate_action(
        A2UIAction(surfaceId="dentist-approval-surface", action="approve_and_send")
    ).valid
    assert not validator.validate_action(
        A2UIAction(surfaceId="urgent-triage-surface", action="confirm_booking_slot")
    ).valid
    assert not validator.validate_action(
        A2UIAction(surfaceId="booking-slot-surface", action="approve_and_send")
    ).valid


def test_validator_rejects_one_cent_downward_tamper_on_insured_zero_ins_zero_ded() -> None:
    builder = A2UISurfaceBuilder()
    validator = A2UIValidator()
    tampered_quote = QuoteSnapshot(
        quote_id="q_tamper",
        patient_id="pat_elena",
        plan_id="plan_001",
        mode="insurance",
        line_items=[
            QuoteLineItem(
                procedure_code="BS-320",
                name="Ceramic Crown Placement",
                fee_cents=120000,
                deductible_cents=0,
                insurance_pays_cents=0,
                patient_pays_cents=119999,
                preauth_required=True,
                benefit_year_bucket="current",
            )
        ],
        totals=QuoteTotals(
            total_fee_cents=120000,
            deductible_applied_cents=0,
            insurance_est_cents=0,
            patient_est_cents=119999,
            exceeds_annual_max=False,
        ),
        created_at="2026-12-03T12:10:00Z",
    )
    frames = builder.build_treatment_quote_surface(plan=_sample_plan(), quote=tampered_quote)
    res = validator.validate_frames(frames)
    assert not res.valid
    assert any("cent mismatch" in err for err in res.errors)


def test_quote_unavailable_surface_has_disclaimer_alert_and_zero_fabricated_prices() -> None:
    builder = A2UISurfaceBuilder()
    validator = A2UIValidator()
    frames = builder.build_quote_unavailable_surface(plan=_sample_plan())
    res = validator.validate_frames(frames)
    assert res.valid, res.errors
    assert res.surface_ids == ["treatment-quote-surface"]

    comps = frames[1].updateComponents.components  # type: ignore[union-attr]
    comp_types = {c.component for c in comps}
    assert "DisclaimerBanner" in comp_types
    assert "Alert" in comp_types
    assert "AlertBadge" in comp_types
    assert "QuoteBreakdownTable" not in comp_types

    data_paths = {f.updateDataModel.path for f in frames if f.updateDataModel is not None}
    assert "/quote/unavailable" in data_paths
    assert "/quote/totals" not in data_paths
    assert "/quote/line_items" not in data_paths
