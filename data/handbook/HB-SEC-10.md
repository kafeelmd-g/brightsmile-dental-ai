# HB-SEC-10: Appointment Rescheduling, Cancellation & Outbox Sync Policy

## Rescheduling & Cancellation Rules

- Patients are encouraged to provide at least **24 hours advance notice** before rescheduling or cancelling a confirmed appointment.
- **Atomic Slot Release:** Rescheduling validates specialty, equipment, duration, and zero conflict against both dentist and operatory inside an atomic transaction before releasing the previous slot.
- **Cancellation:** Marks the appointment `status = "cancelled"`, immediately freeing both the dentist and operatory chair for other bookings.

## Follow-Up Outbox Synchronization

- Whenever a confirmed appointment is **rescheduled**:
  1. Cancel any pending `pre_visit` reminder linked to the old slot in `followup_outbox`.
  2. Schedule an updated 24-hour `pre_visit` reminder for the new confirmed timestamp via the patient's `preferred_channel`.
- Whenever a confirmed appointment is **cancelled**:
  - Cancel all pending `pre_visit` reminders linked to that `appointment_id` so patients never receive stale visit reminders.

> Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.
