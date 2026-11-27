# HB-SEC-05: Endodontic (Root Canal) Phased Protocol & Post-Op Care

## Procedure Specification

- **Synthetic Procedure Code:** `BS-310` — Molar Root Canal Therapy
- **Category:** `major` (pre-authorization required under PPO policies per `HB-SEC-08`)
- **Standard Fee:** `$1,150.00` (`115000` cents)
- **Standard Duration:** `90 min` (`105 min` for `high` anxiety patients per `HB-SEC-02`)
- **Required Specialty:** `endodontics` (Dr. Sam Okafor, `doc_okafor`)
- **Required Equipment:** `["endo_microscope"]` (Operatory 2 — `chair_2`)

## Phased Crown Follow-Up

- Maintain a mandatory **14-day healing interval (`min_gap_days: 14`)** before placing the final ceramic crown (`BS-320`).
- Advise patients to avoid chewing hard or crunchy foods on the treated molar until the final restoration is seated.

## Post-Op Care & Follow-Up Messaging

- **24-Hour Post-Op Check-In:** Schedule a `category="post_op"` message 24 hours after `BS-310` via the patient's `preferred_channel`. Because `post_op` is a clinical communication, it strictly requires a verified dentist **`approval_id`** (`ERR_APPROVAL_REQUIRED` if absent).
- **Dietary Guidance:** Recommend soft foods for **48 hours** post-procedure.
- **Allergy-Safe Comfort Guidance:** Review patient chart allergies before drafting comfort guidance. For Penicillin-allergic patients, strictly omit `penicillin` and `amoxicillin` (see `HB-SEC-02`).

> Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.
