# HB-SEC-08: Insurance Pre-Authorization & Benefit-Year Phasing SOP

## Pre-Authorization Rules

- All **`major`** category procedures (`BS-310` Molar Root Canal Therapy, `BS-320` Ceramic Crown Placement) require insurance pre-authorization under SynthCare PPO plans.
- `preventive` (`BS-101`) and `diagnostic` (`BS-110`) procedures are covered at **100%** with the annual deductible waived.
- Annual deductibles apply to `basic` (`BS-205`) and `major` (`BS-310`, `BS-320`) procedures up to the patient's remaining deductible balance.

## Annual Benefit Maximum & Split-Benefit-Year Phasing

- When an itemized insurance quote returns **`exceeds_annual_max = true`** and the multi-phase treatment plan is clinically non-urgent, the clinic offers **`split_benefit_year`** phasing:
  - Phase 1 (e.g., `BS-310`) is scheduled in the **`current`** benefit year to utilize remaining current-year benefits.
  - Phase 2 (e.g., `BS-320`, respecting the 14-day healing interval per `HB-SEC-04`) is scheduled in the **`next`** benefit year after the annual benefit maximum and deductible reset.
- All quote figures MUST be computed in exact integer cents by the billing calculator; never estimate or round manually.

## Self-Pay Discount Policy

- Default self-pay discount: **`10%`** (`self_pay_discount_pct = 10`).
- **Strict maximum self-pay discount: `15%`**.
- Any request exceeding `15%` (or negative discount) MUST be rejected immediately with **`ERR_DISCOUNT_POLICY_VIOLATION`**.

> Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.
