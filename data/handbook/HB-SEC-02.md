# HB-SEC-02: Anxiety & Allergy Accommodation SOP

## Dental Anxiety Accommodations

Every patient chart records an `anxiety_level` (`low`, `moderate`, or `high`).

- **High Anxiety (`anxiety_level = "high"`):**
  - Requires a mandatory **`+15 min` slot buffer** added to the procedure's `standard_duration_min` during slot discovery and booking.
  - Examples:
    - Problem-Focused Exam + Digital X-Ray (`BS-110`, standard 30 min) → **45 min** booked duration.
    - Molar Root Canal Therapy (`BS-310`, standard 90 min) → **105 min** booked duration.
    - Routine Hygiene Cleaning (`BS-101`, standard 45 min) → **60 min** booked duration.
  - Display an accommodation badge on the booking surface and dentist huddle board citing `HB-SEC-02`.

## Allergy Safety Protocols

1. **Latex Allergy (`"Latex"` in `allergies`):**
   - Requires a **nitrile-only, latex-free operatory** preparation note on the appointment and dentist morning huddle board.
   - Use non-latex dental dams, nitrile gloves, and latex-free barrier sleeves (see `HB-SEC-11`).
2. **Penicillin Allergy (`"Penicillin"` in `allergies`):**
   - Strictly **prohibits** any reference to **`penicillin`** or **`amoxicillin`** in drafted treatment plans, post-op care notes, or patient follow-up messages.
   - Any drafted message mentioning penicillin or amoxicillin for a Penicillin-allergic patient MUST be blocked by the allergy contraindication guardrail (`ERR_ALLERGY_CONTRAINDICATION`).

> Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.
