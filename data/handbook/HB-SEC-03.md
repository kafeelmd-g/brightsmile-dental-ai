# HB-SEC-03: Routine Preventive Care & 6-Month Recall Protocol

## Procedure Specification

- **Synthetic Procedure Code:** `BS-101` — Routine Hygiene Cleaning
- **Category:** `preventive`
- **Standard Fee:** `$140.00` (`14000` cents)
- **Standard Duration:** `45 min` (`60 min` for `high` anxiety patients per `HB-SEC-02`)
- **Required Specialty:** `hygiene` (e.g., Alex Chen, `doc_chen`)
- **Required Equipment:** `["hygiene"]` (Operatory 3 — `chair_3`)

## Preventive Coverage & Recall Cadence

- Under SynthCare Dental PPO plans, `preventive` procedures are covered at **100%** with the annual deductible waived.
- For `SELF_PAY` patients, apply the standard **10% self-pay discount** (maximum allowed discount is 15% per `HB-SEC-08`).
- Upon completion or confirmation of a `BS-101` visit, schedule a **`recall_6m`** follow-up reminder **6 months** post-visit using the patient's documented `preferred_channel` (`sms` or `email`).
- `recall_6m` reminders are auto-allowed without dentist HITL approval, while respecting patient time and channel preferences.

> Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.
