"""Unit tests for BrightSmile SQLite storage, deterministic seeder, and Hybrid Handbook RAG."""

from __future__ import annotations

from pathlib import Path

import pytest

from brightsmile.models import (
    Appointment,
    DomainErrorCode,
    DomainToolError,
    QuoteLineItem,
    QuoteSnapshot,
    QuoteTotals,
)
from brightsmile.storage import ClinicSeeder, ClinicStorageBundle, HandbookRAGService


@pytest.fixture()
def seeded_storage(tmp_path: Path) -> ClinicStorageBundle:
    bundle = ClinicStorageBundle(tmp_path)
    ClinicSeeder(seed=42).seed_all(bundle)
    yield bundle
    bundle.close()


class TestClinicSeederAndStorage:
    def test_seed_all_populates_exact_synthetic_entities_and_is_idempotent(
        self, tmp_path: Path
    ) -> None:
        bundle = ClinicStorageBundle(tmp_path)
        try:
            seeder = ClinicSeeder(seed=42)
            first = seeder.seed_all(bundle)
            assert first.dentists == 3
            assert first.operatories == 4
            assert first.patients == 3
            assert first.insurance_policies == 3
            assert first.procedures == 5
            assert first.appointments == 3
            assert first.followup_messages == 2

            # Second call without reset must not duplicate appointments or outbox rows
            seeder.seed_all(bundle, reset=False)
            assert len(bundle.calendar.list_appointments()) == 3
            assert len(bundle.messaging.list_messages("pat_maya")) == 1
            assert len(bundle.messaging.list_messages("pat_carlos")) == 1

            # Reset=True clears and recreates cleanly
            seeder.seed_all(bundle, reset=True)
            assert len(bundle.calendar.list_appointments()) == 3
            assert bundle.clinical.get_patient_chart("pat_maya") is not None
            assert bundle.billing.get_procedure("BS-310") is not None
        finally:
            bundle.close()

    def test_calendar_overlap_detection_and_atomic_idempotency(
        self, seeded_storage: ClinicStorageBundle
    ) -> None:
        cal = seeded_storage.calendar
        # Seeded apt_seed_001 is doc_nair / chair_1 11:30-12:15
        assert cal.has_conflict("doc_nair", "chair_4", "2026-12-03T11:45:00", "2026-12-03T12:30:00")
        assert cal.has_conflict(
            "doc_okafor", "chair_1", "2026-12-03T11:30:00", "2026-12-03T12:00:00"
        )
        # Adjacent non-overlapping slot is allowed
        assert not cal.has_conflict(
            "doc_nair", "chair_1", "2026-12-03T12:15:00", "2026-12-03T13:00:00"
        )

        # Booking an overlapping slot raises ERR_SLOT_CONFLICT
        overlapping = Appointment(
            appointment_id="apt_conflict",
            patient_id="pat_carlos",
            dentist_id="doc_nair",
            chair_id="chair_4",
            procedure_code="BS-110",
            start_iso="2026-12-03T11:45:00",
            end_iso="2026-12-03T12:15:00",
            duration_min=30,
            idempotency_key="key_conflict",
        )
        with pytest.raises(DomainToolError) as exc_info:
            cal.create_appointment_atomic(overlapping)
        assert exc_info.value.code == DomainErrorCode.ERR_SLOT_CONFLICT

        # Valid booking + idempotent retry returns same appointment without error
        valid = Appointment(
            appointment_id="apt_new_1",
            patient_id="pat_maya",
            dentist_id="doc_nair",
            chair_id="chair_1",
            procedure_code="BS-110",
            start_iso="2026-12-03T09:00:00",
            end_iso="2026-12-03T09:45:00",
            duration_min=45,
            idempotency_key="key_new_1",
        )
        created, is_new = cal.create_appointment_atomic(valid)
        assert is_new is True
        assert created.appointment_id == "apt_new_1"

        replay, is_new_2 = cal.create_appointment_atomic(
            valid.model_copy(update={"appointment_id": "apt_new_duplicate"})
        )
        assert is_new_2 is False
        assert replay.appointment_id == "apt_new_1"

        # Cancelling frees the slot for another booking
        cal.cancel_appointment("apt_new_1", "Patient requested cancel")
        assert not cal.has_conflict(
            "doc_nair", "chair_1", "2026-12-03T09:00:00", "2026-12-03T09:45:00"
        )

    def test_reschedule_rejects_cancelled_and_duplicate_idempotency_key(
        self, seeded_storage: ClinicStorageBundle
    ) -> None:
        cal = seeded_storage.calendar
        # Cancel apt_seed_003 then attempt to reschedule it -> ERR_SLOT_CONFLICT
        cal.cancel_appointment("apt_seed_003", "Patient cancelled")
        with pytest.raises(DomainToolError) as exc_cancelled:
            cal.reschedule_appointment_atomic(
                appointment_id="apt_seed_003",
                new_start_iso="2026-12-04T10:00:00",
                new_end_iso="2026-12-04T10:45:00",
                new_chair_id="chair_3",
                idempotency_key="rs_cancelled_attempt",
            )
        assert exc_cancelled.value.code == DomainErrorCode.ERR_SLOT_CONFLICT
        reloaded = cal.get_appointment("apt_seed_003")
        assert reloaded is not None and reloaded.status == "cancelled"

        # Rescheduling apt_seed_001 with apt_seed_002's idempotency_key -> DomainToolError
        apt2 = cal.get_appointment("apt_seed_002")
        assert apt2 is not None and apt2.idempotency_key is not None
        with pytest.raises(DomainToolError) as exc_dup_key:
            cal.reschedule_appointment_atomic(
                appointment_id="apt_seed_001",
                new_start_iso="2026-12-04T14:00:00",
                new_end_iso="2026-12-04T14:45:00",
                new_chair_id="chair_1",
                idempotency_key=apt2.idempotency_key,
            )
        assert exc_dup_key.value.code == DomainErrorCode.ERR_SLOT_CONFLICT

    def test_billing_quote_snapshot_roundtrip_preserves_exceeds_annual_max(
        self, seeded_storage: ClinicStorageBundle
    ) -> None:
        billing = seeded_storage.billing
        snap_true = QuoteSnapshot(
            quote_id="qt_exceeds_true",
            patient_id="pat_elena",
            plan_id=None,
            mode="insurance",
            line_items=[
                QuoteLineItem(
                    procedure_code="BS-310",
                    name="Endodontic Root Canal Therapy",
                    fee_cents=115000,
                    deductible_cents=0,
                    insurance_pays_cents=15000,
                    patient_pays_cents=100000,
                    preauth_required=True,
                )
            ],
            totals=QuoteTotals(
                total_fee_cents=115000,
                deductible_applied_cents=0,
                insurance_est_cents=15000,
                patient_est_cents=100000,
                exceeds_annual_max=True,
            ),
            created_at="2026-12-03T10:00:00Z",
        )
        billing.save_quote_snapshot(snap_true)
        reloaded = billing.get_quote_snapshot("qt_exceeds_true")
        assert reloaded is not None
        assert reloaded.totals.exceeds_annual_max is True


class TestHandbookRAGService:
    def test_loads_all_12_synthetic_chapters(self) -> None:
        rag = HandbookRAGService(Path("data/handbook"))
        toc = rag.list_toc()
        assert len(toc) == 12
        expected_ids = {f"HB-SEC-{i:02d}" for i in range(1, 13)}
        assert rag.valid_section_ids() == expected_ids
        for sec_id in expected_ids:
            doc = rag.get_section(sec_id)
            assert doc is not None
            assert doc.content.startswith(f"# {sec_id}:")
            assert "Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice." in doc.content

    def test_hybrid_search_retrieves_expected_clinical_chapters(self) -> None:
        rag = HandbookRAGService(Path("data/handbook"))

        emerg = rag.search("severe cheek swelling trouble swallowing fever", top_k=3)
        assert emerg
        assert emerg[0].section_id == "HB-SEC-01"

        allergy = rag.search("penicillin latex allergy high anxiety buffer", top_k=3)
        assert allergy
        assert allergy[0].section_id == "HB-SEC-02"

        endo = rag.search("BS-310 root canal post-op soft food 24 hour", top_k=3)
        assert endo
        assert endo[0].section_id == "HB-SEC-05"

        benefit = rag.search("exceeds annual max split benefit year self pay discount", top_k=3)
        assert benefit
        assert benefit[0].section_id == "HB-SEC-08"

        assert rag.search("", top_k=4) == []
