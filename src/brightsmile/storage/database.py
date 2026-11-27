"""SQLite storage layer and typed repositories for BrightSmile's 4 domain databases."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from brightsmile.models.auth import DomainErrorCode, DomainToolError
from brightsmile.models.clinic import (
    Appointment,
    AppointmentStatus,
    Dentist,
    FollowupMessage,
    FollowupStatus,
    InsurancePolicy,
    Operatory,
    PatientChart,
    ProcedureCode,
    QuoteLineItem,
    QuoteSnapshot,
    QuoteTotals,
    Specialty,
    TreatmentPhase,
    TreatmentPlan,
    TreatmentPlanStatus,
)


class SQLiteDatabase:
    """Thin SQLite wrapper providing WAL mode, foreign keys, RLock serialization, and transactions."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def executescript(self, sql: str) -> None:
        with self._lock:
            self._conn.executescript(sql)

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute statements atomically under RLock + SQLite BEGIN IMMEDIATE."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class CalendarRepository:
    """SQLite repository owning dentists, operatories, and atomic appointments (calendar.db)."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS dentists (
      dentist_id TEXT PRIMARY KEY,
      full_name TEXT NOT NULL,
      specialty TEXT NOT NULL,
      working_days TEXT NOT NULL,
      shift_start TEXT NOT NULL,
      shift_end TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS operatories (
      chair_id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      equipment TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS appointments (
      appointment_id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      dentist_id TEXT NOT NULL REFERENCES dentists(dentist_id),
      chair_id TEXT NOT NULL REFERENCES operatories(chair_id),
      procedure_code TEXT NOT NULL,
      start_iso TEXT NOT NULL,
      end_iso TEXT NOT NULL,
      duration_min INTEGER NOT NULL,
      status TEXT NOT NULL,
      notes TEXT DEFAULT '',
      idempotency_key TEXT UNIQUE
    );
    CREATE INDEX IF NOT EXISTS idx_appt_dentist ON appointments(dentist_id, start_iso, end_iso);
    CREATE INDEX IF NOT EXISTS idx_appt_chair ON appointments(chair_id, start_iso, end_iso);
    CREATE INDEX IF NOT EXISTS idx_appt_patient ON appointments(patient_id);
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db = SQLiteDatabase(db_path)
        self.db.executescript(self.SCHEMA_SQL)

    def clear(self) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM appointments")
            conn.execute("DELETE FROM operatories")
            conn.execute("DELETE FROM dentists")

    def close(self) -> None:
        self.db.close()

    def upsert_dentist(self, dentist: Dentist) -> Dentist:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO dentists (dentist_id, full_name, specialty, working_days, shift_start, shift_end)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dentist_id) DO UPDATE SET
                  full_name=excluded.full_name,
                  specialty=excluded.specialty,
                  working_days=excluded.working_days,
                  shift_start=excluded.shift_start,
                  shift_end=excluded.shift_end
                """,
                (
                    dentist.dentist_id,
                    dentist.full_name,
                    dentist.specialty,
                    json.dumps(dentist.working_days),
                    dentist.shift_start,
                    dentist.shift_end,
                ),
            )
        return dentist

    def get_dentist(self, dentist_id: str) -> Dentist | None:
        row = self.db.fetchone(
            "SELECT * FROM dentists WHERE dentist_id = ?", (dentist_id,)
        )
        return self._row_to_dentist(row) if row else None

    def list_dentists(self, specialty: Specialty | None = None) -> list[Dentist]:
        if specialty is not None:
            rows = self.db.fetchall(
                "SELECT * FROM dentists WHERE specialty = ? ORDER BY dentist_id",
                (specialty,),
            )
        else:
            rows = self.db.fetchall(
                "SELECT * FROM dentists ORDER BY dentist_id"
            )
        return [self._row_to_dentist(row) for row in rows]

    def upsert_operatory(self, operatory: Operatory) -> Operatory:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO operatories (chair_id, name, equipment)
                VALUES (?, ?, ?)
                ON CONFLICT(chair_id) DO UPDATE SET
                  name=excluded.name,
                  equipment=excluded.equipment
                """,
                (operatory.chair_id, operatory.name, json.dumps(operatory.equipment)),
            )
        return operatory

    def get_operatory(self, chair_id: str) -> Operatory | None:
        row = self.db.fetchone(
            "SELECT * FROM operatories WHERE chair_id = ?", (chair_id,)
        )
        return self._row_to_operatory(row) if row else None

    def list_operatories(self) -> list[Operatory]:
        rows = self.db.fetchall(
            "SELECT * FROM operatories ORDER BY chair_id"
        )
        return [self._row_to_operatory(row) for row in rows]

    def get_appointment(self, appointment_id: str) -> Appointment | None:
        row = self.db.fetchone(
            "SELECT * FROM appointments WHERE appointment_id = ?", (appointment_id,)
        )
        return self._row_to_appointment(row) if row else None

    def get_appointment_by_idempotency_key(self, idempotency_key: str) -> Appointment | None:
        row = self.db.fetchone(
            "SELECT * FROM appointments WHERE idempotency_key = ?", (idempotency_key,)
        )
        return self._row_to_appointment(row) if row else None

    def list_appointments(
        self,
        dentist_id: str | None = None,
        patient_id: str | None = None,
        date_str: str | None = None,
        status: AppointmentStatus | None = None,
    ) -> list[Appointment]:
        clauses: list[str] = []
        params: list[str] = []
        if dentist_id is not None:
            clauses.append("dentist_id = ?")
            params.append(dentist_id)
        if patient_id is not None:
            clauses.append("patient_id = ?")
            params.append(patient_id)
        if date_str is not None:
            clauses.append("start_iso LIKE ?")
            params.append(f"{date_str}%")
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.fetchall(
            f"SELECT * FROM appointments {where} ORDER BY start_iso, appointment_id",
            params,
        )
        return [self._row_to_appointment(row) for row in rows]

    def has_conflict(
        self,
        dentist_id: str,
        chair_id: str,
        start_iso: str,
        end_iso: str,
        exclude_appointment_id: str | None = None,
    ) -> bool:
        with self.db.lock:
            return self._has_conflict_conn(
                self.db.connection,
                dentist_id=dentist_id,
                chair_id=chair_id,
                start_iso=start_iso,
                end_iso=end_iso,
                exclude_appointment_id=exclude_appointment_id,
            )

    def _has_conflict_conn(
        self,
        conn: sqlite3.Connection,
        dentist_id: str,
        chair_id: str,
        start_iso: str,
        end_iso: str,
        exclude_appointment_id: str | None = None,
    ) -> bool:
        params: list[str] = [dentist_id, chair_id, end_iso, start_iso]
        exclude_clause = ""
        if exclude_appointment_id is not None:
            exclude_clause = "AND appointment_id != ?"
            params.append(exclude_appointment_id)
        row = conn.execute(
            f"""
            SELECT 1 FROM appointments
            WHERE status = 'confirmed'
              AND (dentist_id = ? OR chair_id = ?)
              AND start_iso < ?
              AND end_iso > ?
              {exclude_clause}
            LIMIT 1
            """,
            params,
        ).fetchone()
        return row is not None

    def create_appointment_atomic(self, appointment: Appointment) -> tuple[Appointment, bool]:
        """Atomically insert a confirmed appointment; idempotent on idempotency_key."""
        with self.db.transaction() as conn:
            if appointment.idempotency_key:
                existing = conn.execute(
                    "SELECT * FROM appointments WHERE idempotency_key = ?",
                    (appointment.idempotency_key,),
                ).fetchone()
                if existing is not None:
                    if existing["patient_id"] != appointment.patient_id:
                        raise DomainToolError(
                            DomainErrorCode.ERR_FORBIDDEN,
                            (
                                f"Idempotency key '{appointment.idempotency_key}' is already "
                                "associated with a different patient."
                            ),
                            {
                                "idempotency_key": appointment.idempotency_key,
                                "patient_id": appointment.patient_id,
                            },
                        )
                    return self._row_to_appointment(existing), False

            if self._has_conflict_conn(
                conn,
                dentist_id=appointment.dentist_id,
                chair_id=appointment.chair_id,
                start_iso=appointment.start_iso,
                end_iso=appointment.end_iso,
            ):
                raise DomainToolError(
                    DomainErrorCode.ERR_SLOT_CONFLICT,
                    (
                        f"Slot conflict for dentist={appointment.dentist_id} or "
                        f"chair={appointment.chair_id} between {appointment.start_iso} "
                        f"and {appointment.end_iso}."
                    ),
                    {
                        "dentist_id": appointment.dentist_id,
                        "chair_id": appointment.chair_id,
                        "start_iso": appointment.start_iso,
                        "end_iso": appointment.end_iso,
                    },
                )

            conn.execute(
                """
                INSERT INTO appointments (
                  appointment_id, patient_id, dentist_id, chair_id, procedure_code,
                  start_iso, end_iso, duration_min, status, notes, idempotency_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    appointment.appointment_id,
                    appointment.patient_id,
                    appointment.dentist_id,
                    appointment.chair_id,
                    appointment.procedure_code,
                    appointment.start_iso,
                    appointment.end_iso,
                    appointment.duration_min,
                    appointment.status,
                    appointment.notes,
                    appointment.idempotency_key,
                ),
            )
            return appointment, True

    def reschedule_appointment_atomic(
        self,
        appointment_id: str,
        new_start_iso: str,
        new_end_iso: str,
        new_chair_id: str,
        idempotency_key: str,
    ) -> Appointment:
        """Atomically move an existing appointment to a new time/chair with conflict check."""
        with self.db.transaction() as conn:
            existing_row = conn.execute(
                "SELECT * FROM appointments WHERE appointment_id = ?",
                (appointment_id,),
            ).fetchone()
            if existing_row is None:
                raise DomainToolError(
                    DomainErrorCode.ERR_NOT_FOUND,
                    f"Appointment '{appointment_id}' not found.",
                    {"appointment_id": appointment_id},
                )
            existing = self._row_to_appointment(existing_row)
            if existing.status == "cancelled":
                raise DomainToolError(
                    DomainErrorCode.ERR_SLOT_CONFLICT,
                    f"Cannot reschedule cancelled appointment '{appointment_id}'.",
                    {"appointment_id": appointment_id, "status": existing.status},
                )
            if existing.idempotency_key == idempotency_key and existing.start_iso == new_start_iso:
                return existing

            if idempotency_key:
                key_owner = conn.execute(
                    """
                    SELECT appointment_id FROM appointments
                    WHERE idempotency_key = ? AND appointment_id != ?
                    """,
                    (idempotency_key, appointment_id),
                ).fetchone()
                if key_owner is not None:
                    raise DomainToolError(
                        DomainErrorCode.ERR_SLOT_CONFLICT,
                        (
                            f"Idempotency key '{idempotency_key}' is already owned by "
                            f"appointment '{key_owner['appointment_id']}'."
                        ),
                        {
                            "appointment_id": appointment_id,
                            "conflicting_appointment_id": key_owner["appointment_id"],
                            "idempotency_key": idempotency_key,
                        },
                    )

            if self._has_conflict_conn(
                conn,
                dentist_id=existing.dentist_id,
                chair_id=new_chair_id,
                start_iso=new_start_iso,
                end_iso=new_end_iso,
                exclude_appointment_id=appointment_id,
            ):
                raise DomainToolError(
                    DomainErrorCode.ERR_SLOT_CONFLICT,
                    (
                        f"Reschedule conflict for dentist={existing.dentist_id} or "
                        f"chair={new_chair_id} at {new_start_iso}."
                    ),
                    {
                        "appointment_id": appointment_id,
                        "chair_id": new_chair_id,
                        "start_iso": new_start_iso,
                    },
                )

            conn.execute(
                """
                UPDATE appointments
                SET start_iso = ?, end_iso = ?, chair_id = ?, status = 'confirmed',
                    idempotency_key = ?
                WHERE appointment_id = ?
                """,
                (new_start_iso, new_end_iso, new_chair_id, idempotency_key, appointment_id),
            )
            updated_row = conn.execute(
                "SELECT * FROM appointments WHERE appointment_id = ?",
                (appointment_id,),
            ).fetchone()
            assert updated_row is not None
            return self._row_to_appointment(updated_row)

    def cancel_appointment(self, appointment_id: str, reason: str) -> Appointment:
        """Mark an appointment cancelled and append the cancellation reason to notes."""
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM appointments WHERE appointment_id = ?",
                (appointment_id,),
            ).fetchone()
            if row is None:
                raise DomainToolError(
                    DomainErrorCode.ERR_NOT_FOUND,
                    f"Appointment '{appointment_id}' not found.",
                    {"appointment_id": appointment_id},
                )
            current = self._row_to_appointment(row)
            updated_notes = (
                f"{current.notes}\nCancelled: {reason}".strip()
                if reason
                else current.notes
            )
            conn.execute(
                "UPDATE appointments SET status = 'cancelled', notes = ? WHERE appointment_id = ?",
                (updated_notes, appointment_id),
            )
            updated_row = conn.execute(
                "SELECT * FROM appointments WHERE appointment_id = ?",
                (appointment_id,),
            ).fetchone()
            assert updated_row is not None
            return self._row_to_appointment(updated_row)

    @staticmethod
    def _row_to_dentist(row: sqlite3.Row) -> Dentist:
        return Dentist(
            dentist_id=row["dentist_id"],
            full_name=row["full_name"],
            specialty=row["specialty"],
            working_days=json.loads(row["working_days"]),
            shift_start=row["shift_start"],
            shift_end=row["shift_end"],
        )

    @staticmethod
    def _row_to_operatory(row: sqlite3.Row) -> Operatory:
        return Operatory(
            chair_id=row["chair_id"],
            name=row["name"],
            equipment=json.loads(row["equipment"]),
        )

    @staticmethod
    def _row_to_appointment(row: sqlite3.Row) -> Appointment:
        return Appointment(
            appointment_id=row["appointment_id"],
            patient_id=row["patient_id"],
            dentist_id=row["dentist_id"],
            chair_id=row["chair_id"],
            procedure_code=row["procedure_code"],
            start_iso=row["start_iso"],
            end_iso=row["end_iso"],
            duration_min=row["duration_min"],
            status=row["status"],
            notes=row["notes"] or "",
            idempotency_key=row["idempotency_key"],
        )


class ClinicalRepository:
    """SQLite repository owning patient charts and treatment plans (clinical.db)."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS patient_charts (
      patient_id TEXT PRIMARY KEY,
      full_name TEXT NOT NULL,
      dob TEXT NOT NULL,
      allergies TEXT NOT NULL,
      anxiety_level TEXT NOT NULL,
      preferred_channel TEXT NOT NULL,
      preferred_time TEXT NOT NULL,
      medical_notes TEXT DEFAULT ''
    );

    CREATE TABLE IF NOT EXISTS treatment_plans (
      plan_id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL REFERENCES patient_charts(patient_id),
      dentist_id TEXT NOT NULL,
      appointment_id TEXT,
      status TEXT NOT NULL,
      phases_json TEXT NOT NULL,
      citations_json TEXT NOT NULL,
      approval_id TEXT,
      approved_by TEXT,
      updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_plans_patient ON treatment_plans(patient_id);
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db = SQLiteDatabase(db_path)
        self.db.executescript(self.SCHEMA_SQL)

    def clear(self) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM treatment_plans")
            conn.execute("DELETE FROM patient_charts")

    def close(self) -> None:
        self.db.close()

    def upsert_patient_chart(self, chart: PatientChart) -> PatientChart:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO patient_charts (
                  patient_id, full_name, dob, allergies, anxiety_level,
                  preferred_channel, preferred_time, medical_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(patient_id) DO UPDATE SET
                  full_name=excluded.full_name,
                  dob=excluded.dob,
                  allergies=excluded.allergies,
                  anxiety_level=excluded.anxiety_level,
                  preferred_channel=excluded.preferred_channel,
                  preferred_time=excluded.preferred_time,
                  medical_notes=excluded.medical_notes
                """,
                (
                    chart.patient_id,
                    chart.full_name,
                    chart.dob,
                    json.dumps(chart.allergies),
                    chart.anxiety_level,
                    chart.preferred_channel,
                    chart.preferred_time,
                    chart.medical_notes,
                ),
            )
        return chart

    def get_patient_chart(self, patient_id: str) -> PatientChart | None:
        row = self.db.fetchone(
            "SELECT * FROM patient_charts WHERE patient_id = ?", (patient_id,)
        )
        return self._row_to_chart(row) if row else None

    def list_patient_charts(self) -> list[PatientChart]:
        rows = self.db.fetchall(
            "SELECT * FROM patient_charts ORDER BY patient_id"
        )
        return [self._row_to_chart(row) for row in rows]

    def create_treatment_plan(self, plan: TreatmentPlan) -> TreatmentPlan:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO treatment_plans (
                  plan_id, patient_id, dentist_id, appointment_id, status,
                  phases_json, citations_json, approval_id, approved_by, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan.plan_id,
                    plan.patient_id,
                    plan.dentist_id,
                    plan.appointment_id,
                    plan.status,
                    json.dumps([p.model_dump() for p in plan.phases]),
                    json.dumps(plan.citations),
                    plan.approval_id,
                    plan.approved_by,
                    plan.updated_at,
                ),
            )
        return plan

    def get_treatment_plan(self, plan_id: str) -> TreatmentPlan | None:
        row = self.db.fetchone(
            "SELECT * FROM treatment_plans WHERE plan_id = ?", (plan_id,)
        )
        return self._row_to_plan(row) if row else None

    def list_treatment_plans(
        self,
        patient_id: str | None = None,
        status: TreatmentPlanStatus | None = None,
    ) -> list[TreatmentPlan]:
        clauses: list[str] = []
        params: list[str] = []
        if patient_id is not None:
            clauses.append("patient_id = ?")
            params.append(patient_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.fetchall(
            f"SELECT * FROM treatment_plans {where} ORDER BY updated_at, plan_id",
            params,
        )
        return [self._row_to_plan(row) for row in rows]

    def finalize_treatment_plan(
        self,
        plan_id: str,
        decision: str,
        approval_id: str,
        approved_by: str,
        updated_at: str,
    ) -> TreatmentPlan:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM treatment_plans WHERE plan_id = ?", (plan_id,)
            ).fetchone()
            if row is None:
                raise DomainToolError(
                    DomainErrorCode.ERR_NOT_FOUND,
                    f"Treatment plan '{plan_id}' not found.",
                    {"plan_id": plan_id},
                )
            conn.execute(
                """
                UPDATE treatment_plans
                SET status = ?, approval_id = ?, approved_by = ?, updated_at = ?
                WHERE plan_id = ?
                """,
                (decision, approval_id, approved_by, updated_at, plan_id),
            )
            updated = conn.execute(
                "SELECT * FROM treatment_plans WHERE plan_id = ?", (plan_id,)
            ).fetchone()
            assert updated is not None
            return self._row_to_plan(updated)

    @staticmethod
    def _row_to_chart(row: sqlite3.Row) -> PatientChart:
        return PatientChart(
            patient_id=row["patient_id"],
            full_name=row["full_name"],
            dob=row["dob"],
            allergies=json.loads(row["allergies"]),
            anxiety_level=row["anxiety_level"],
            preferred_channel=row["preferred_channel"],
            preferred_time=row["preferred_time"],
            medical_notes=row["medical_notes"] or "",
        )

    @staticmethod
    def _row_to_plan(row: sqlite3.Row) -> TreatmentPlan:
        return TreatmentPlan(
            plan_id=row["plan_id"],
            patient_id=row["patient_id"],
            dentist_id=row["dentist_id"],
            appointment_id=row["appointment_id"],
            status=row["status"],
            phases=[TreatmentPhase(**item) for item in json.loads(row["phases_json"])],
            citations=json.loads(row["citations_json"]),
            approval_id=row["approval_id"],
            approved_by=row["approved_by"],
            updated_at=row["updated_at"],
        )


class BillingRepository:
    """SQLite repository owning procedure catalog, insurance policies, and quotes (billing.db)."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS procedure_catalog (
      procedure_code TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      category TEXT NOT NULL,
      base_fee_cents INTEGER NOT NULL,
      standard_duration_min INTEGER NOT NULL,
      required_specialty TEXT NOT NULL,
      required_equipment TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS insurance_policies (
      patient_id TEXT PRIMARY KEY,
      payer_name TEXT NOT NULL,
      deductible_cents INTEGER NOT NULL,
      deductible_met_cents INTEGER NOT NULL,
      annual_max_cents INTEGER NOT NULL,
      annual_used_cents INTEGER NOT NULL,
      coverage_pct_json TEXT NOT NULL,
      preauth_required_categories TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS quote_snapshots (
      quote_id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      plan_id TEXT,
      mode TEXT NOT NULL,
      line_items_json TEXT NOT NULL,
      total_fee_cents INTEGER NOT NULL,
      insurance_est_cents INTEGER NOT NULL,
      deductible_applied_cents INTEGER NOT NULL,
      patient_est_cents INTEGER NOT NULL,
      exceeds_annual_max INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_quotes_patient ON quote_snapshots(patient_id);
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db = SQLiteDatabase(db_path)
        self.db.executescript(self.SCHEMA_SQL)

    def clear(self) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM quote_snapshots")
            conn.execute("DELETE FROM insurance_policies")
            conn.execute("DELETE FROM procedure_catalog")

    def close(self) -> None:
        self.db.close()

    def upsert_procedure(self, procedure: ProcedureCode) -> ProcedureCode:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO procedure_catalog (
                  procedure_code, name, category, base_fee_cents,
                  standard_duration_min, required_specialty, required_equipment
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(procedure_code) DO UPDATE SET
                  name=excluded.name,
                  category=excluded.category,
                  base_fee_cents=excluded.base_fee_cents,
                  standard_duration_min=excluded.standard_duration_min,
                  required_specialty=excluded.required_specialty,
                  required_equipment=excluded.required_equipment
                """,
                (
                    procedure.procedure_code,
                    procedure.name,
                    procedure.category,
                    procedure.base_fee_cents,
                    procedure.standard_duration_min,
                    procedure.required_specialty,
                    json.dumps(procedure.required_equipment),
                ),
            )
        return procedure

    def get_procedure(self, procedure_code: str) -> ProcedureCode | None:
        row = self.db.fetchone(
            "SELECT * FROM procedure_catalog WHERE procedure_code = ?",
            (procedure_code,),
        )
        return self._row_to_procedure(row) if row else None

    def list_procedures(self, codes: list[str] | None = None) -> list[ProcedureCode]:
        if codes is not None:
            if not codes:
                return []
            placeholders = ",".join("?" for _ in codes)
            rows = self.db.fetchall(
                f"SELECT * FROM procedure_catalog WHERE procedure_code IN ({placeholders}) "
                "ORDER BY procedure_code",
                codes,
            )
        else:
            rows = self.db.fetchall(
                "SELECT * FROM procedure_catalog ORDER BY procedure_code"
            )
        return [self._row_to_procedure(row) for row in rows]

    def upsert_insurance_policy(self, policy: InsurancePolicy) -> InsurancePolicy:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO insurance_policies (
                  patient_id, payer_name, deductible_cents, deductible_met_cents,
                  annual_max_cents, annual_used_cents, coverage_pct_json,
                  preauth_required_categories
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(patient_id) DO UPDATE SET
                  payer_name=excluded.payer_name,
                  deductible_cents=excluded.deductible_cents,
                  deductible_met_cents=excluded.deductible_met_cents,
                  annual_max_cents=excluded.annual_max_cents,
                  annual_used_cents=excluded.annual_used_cents,
                  coverage_pct_json=excluded.coverage_pct_json,
                  preauth_required_categories=excluded.preauth_required_categories
                """,
                (
                    policy.patient_id,
                    policy.payer_name,
                    policy.deductible_cents,
                    policy.deductible_met_cents,
                    policy.annual_max_cents,
                    policy.annual_used_cents,
                    json.dumps(policy.coverage_pct),
                    json.dumps(policy.preauth_required_categories),
                ),
            )
        return policy

    def get_insurance_policy(self, patient_id: str) -> InsurancePolicy | None:
        row = self.db.fetchone(
            "SELECT * FROM insurance_policies WHERE patient_id = ?", (patient_id,)
        )
        return self._row_to_policy(row) if row else None

    def save_quote_snapshot(self, snapshot: QuoteSnapshot) -> QuoteSnapshot:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO quote_snapshots (
                  quote_id, patient_id, plan_id, mode, line_items_json,
                  total_fee_cents, insurance_est_cents, deductible_applied_cents,
                  patient_est_cents, exceeds_annual_max, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.quote_id,
                    snapshot.patient_id,
                    snapshot.plan_id,
                    snapshot.mode,
                    json.dumps([item.model_dump() for item in snapshot.line_items]),
                    snapshot.totals.total_fee_cents,
                    snapshot.totals.insurance_est_cents,
                    snapshot.totals.deductible_applied_cents,
                    snapshot.totals.patient_est_cents,
                    int(snapshot.totals.exceeds_annual_max),
                    snapshot.created_at,
                ),
            )
        return snapshot

    def get_quote_snapshot(self, quote_id: str) -> QuoteSnapshot | None:
        row = self.db.fetchone(
            "SELECT * FROM quote_snapshots WHERE quote_id = ?", (quote_id,)
        )
        return self._row_to_snapshot(row) if row else None

    def list_quote_snapshots(self, patient_id: str) -> list[QuoteSnapshot]:
        rows = self.db.fetchall(
            "SELECT * FROM quote_snapshots WHERE patient_id = ? ORDER BY created_at, quote_id",
            (patient_id,),
        )
        return [self._row_to_snapshot(row) for row in rows]

    @staticmethod
    def _row_to_procedure(row: sqlite3.Row) -> ProcedureCode:
        return ProcedureCode(
            procedure_code=row["procedure_code"],
            name=row["name"],
            category=row["category"],
            base_fee_cents=row["base_fee_cents"],
            standard_duration_min=row["standard_duration_min"],
            required_specialty=row["required_specialty"],
            required_equipment=json.loads(row["required_equipment"]),
        )

    @staticmethod
    def _row_to_policy(row: sqlite3.Row) -> InsurancePolicy:
        return InsurancePolicy(
            patient_id=row["patient_id"],
            payer_name=row["payer_name"],
            deductible_cents=row["deductible_cents"],
            deductible_met_cents=row["deductible_met_cents"],
            annual_max_cents=row["annual_max_cents"],
            annual_used_cents=row["annual_used_cents"],
            coverage_pct=json.loads(row["coverage_pct_json"]),
            preauth_required_categories=json.loads(row["preauth_required_categories"]),
        )

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> QuoteSnapshot:
        line_items = [QuoteLineItem(**item) for item in json.loads(row["line_items_json"])]
        totals = QuoteTotals(
            total_fee_cents=row["total_fee_cents"],
            deductible_applied_cents=row["deductible_applied_cents"],
            insurance_est_cents=row["insurance_est_cents"],
            patient_est_cents=row["patient_est_cents"],
            exceeds_annual_max=bool(row["exceeds_annual_max"]),
        )
        return QuoteSnapshot(
            quote_id=row["quote_id"],
            patient_id=row["patient_id"],
            plan_id=row["plan_id"],
            mode=row["mode"],
            line_items=line_items,
            totals=totals,
            created_at=row["created_at"],
        )


class MessagingRepository:
    """SQLite repository owning the simulated patient follow-up outbox (messaging.db)."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS followup_outbox (
      message_id TEXT PRIMARY KEY,
      patient_id TEXT NOT NULL,
      appointment_id TEXT,
      plan_id TEXT,
      channel TEXT NOT NULL,
      category TEXT NOT NULL,
      scheduled_for_iso TEXT NOT NULL,
      body TEXT NOT NULL,
      status TEXT NOT NULL,
      approval_id TEXT,
      idempotency_key TEXT UNIQUE
    );
    CREATE INDEX IF NOT EXISTS idx_outbox_patient ON followup_outbox(patient_id);
    CREATE INDEX IF NOT EXISTS idx_outbox_appt ON followup_outbox(appointment_id);
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db = SQLiteDatabase(db_path)
        self.db.executescript(self.SCHEMA_SQL)

    def clear(self) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM followup_outbox")

    def close(self) -> None:
        self.db.close()

    def get_message(self, message_id: str) -> FollowupMessage | None:
        row = self.db.fetchone(
            "SELECT * FROM followup_outbox WHERE message_id = ?", (message_id,)
        )
        return self._row_to_message(row) if row else None

    def get_message_by_idempotency_key(self, idempotency_key: str) -> FollowupMessage | None:
        row = self.db.fetchone(
            "SELECT * FROM followup_outbox WHERE idempotency_key = ?", (idempotency_key,)
        )
        return self._row_to_message(row) if row else None

    def schedule_message(self, message: FollowupMessage) -> tuple[FollowupMessage, bool]:
        """Insert a scheduled follow-up message idempotently on idempotency_key."""
        with self.db.transaction() as conn:
            if message.idempotency_key:
                existing = conn.execute(
                    "SELECT * FROM followup_outbox WHERE idempotency_key = ?",
                    (message.idempotency_key,),
                ).fetchone()
                if existing is not None:
                    if existing["patient_id"] != message.patient_id:
                        raise DomainToolError(
                            DomainErrorCode.ERR_FORBIDDEN,
                            (
                                f"Idempotency key '{message.idempotency_key}' is already "
                                "associated with a different patient."
                            ),
                            {
                                "idempotency_key": message.idempotency_key,
                                "patient_id": message.patient_id,
                            },
                        )
                    return self._row_to_message(existing), False
            conn.execute(
                """
                INSERT INTO followup_outbox (
                  message_id, patient_id, appointment_id, plan_id, channel,
                  category, scheduled_for_iso, body, status, approval_id, idempotency_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message.message_id,
                    message.patient_id,
                    message.appointment_id,
                    message.plan_id,
                    message.channel,
                    message.category,
                    message.scheduled_for_iso,
                    message.body,
                    message.status,
                    message.approval_id,
                    message.idempotency_key,
                ),
            )
            return message, True

    def list_messages(
        self,
        patient_id: str,
        status: FollowupStatus | None = None,
        appointment_id: str | None = None,
    ) -> list[FollowupMessage]:
        clauses = ["patient_id = ?"]
        params: list[str] = [patient_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if appointment_id is not None:
            clauses.append("appointment_id = ?")
            params.append(appointment_id)
        rows = self.db.fetchall(
            f"SELECT * FROM followup_outbox WHERE {' AND '.join(clauses)} "
            "ORDER BY scheduled_for_iso, message_id",
            params,
        )
        return [self._row_to_message(row) for row in rows]

    def mark_sent(self, message_id: str, approval_id: str) -> FollowupMessage:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM followup_outbox WHERE message_id = ?", (message_id,)
            ).fetchone()
            if row is None:
                raise DomainToolError(
                    DomainErrorCode.ERR_NOT_FOUND,
                    f"Follow-up message '{message_id}' not found.",
                    {"message_id": message_id},
                )
            if row["status"] != "scheduled":
                raise DomainToolError(
                    DomainErrorCode.ERR_FORBIDDEN,
                    (
                        f"Follow-up message '{message_id}' cannot be dispatched because "
                        f"its current status is '{row['status']}' (must be 'scheduled')."
                    ),
                    {"message_id": message_id, "status": row["status"]},
                )
            conn.execute(
                "UPDATE followup_outbox SET status = 'sent', approval_id = ? WHERE message_id = ?",
                (approval_id, message_id),
            )
            updated = conn.execute(
                "SELECT * FROM followup_outbox WHERE message_id = ?", (message_id,)
            ).fetchone()
            assert updated is not None
            return self._row_to_message(updated)

    def cancel_message(self, message_id: str) -> FollowupMessage:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM followup_outbox WHERE message_id = ?", (message_id,)
            ).fetchone()
            if row is None:
                raise DomainToolError(
                    DomainErrorCode.ERR_NOT_FOUND,
                    f"Follow-up message '{message_id}' not found.",
                    {"message_id": message_id},
                )
            if row["status"] != "scheduled":
                raise DomainToolError(
                    DomainErrorCode.ERR_FORBIDDEN,
                    (
                        f"Follow-up message '{message_id}' cannot be cancelled because "
                        f"its current status is '{row['status']}' (must be 'scheduled')."
                    ),
                    {"message_id": message_id, "status": row["status"]},
                )
            conn.execute(
                "UPDATE followup_outbox SET status = 'cancelled' WHERE message_id = ?",
                (message_id,),
            )
            updated = conn.execute(
                "SELECT * FROM followup_outbox WHERE message_id = ?", (message_id,)
            ).fetchone()
            assert updated is not None
            return self._row_to_message(updated)

    def cancel_messages_for_appointment(self, appointment_id: str) -> int:
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE followup_outbox
                SET status = 'cancelled'
                WHERE appointment_id = ? AND status = 'scheduled'
                """,
                (appointment_id,),
            )
            return cursor.rowcount

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> FollowupMessage:
        return FollowupMessage(
            message_id=row["message_id"],
            patient_id=row["patient_id"],
            appointment_id=row["appointment_id"],
            plan_id=row["plan_id"],
            channel=row["channel"],
            category=row["category"],
            scheduled_for_iso=row["scheduled_for_iso"],
            body=row["body"],
            status=row["status"],
            approval_id=row["approval_id"],
            idempotency_key=row["idempotency_key"],
        )


class ClinicStorageBundle:
    """Convenience container initializing all 4 BrightSmile domain SQLite repositories."""

    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.calendar = CalendarRepository(self.data_dir / "calendar.db")
        self.clinical = ClinicalRepository(self.data_dir / "clinical.db")
        self.billing = BillingRepository(self.data_dir / "billing.db")
        self.messaging = MessagingRepository(self.data_dir / "messaging.db")

    def reset_all(self) -> None:
        self.calendar.clear()
        self.clinical.clear()
        self.billing.clear()
        self.messaging.clear()

    def close(self) -> None:
        self.calendar.close()
        self.clinical.close()
        self.billing.close()
        self.messaging.close()
