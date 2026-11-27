# HB-SEC-04: Acute Cold Sensitivity & Deep Caries Pathway

## Diagnostic Entry Point

Patients presenting with non-emergency acute cold sensitivity or localized molar discomfort begin with a diagnostic evaluation:

- **Diagnostic Procedure:** `BS-110` — Problem-Focused Exam + Digital X-Ray
  - **Category:** `diagnostic`
  - **Standard Fee:** `$120.00` (`12000` cents)
  - **Standard Duration:** `30 min` (`45 min` for `high` anxiety patients per `HB-SEC-02`)
  - **Required Specialty:** `general`
  - **Required Equipment:** `["xray"]`

## Clinical Decision Pathways

Following diagnostic exam and radiograph review by a general dentist:

1. **Moderate Caries (Non-Pulpal):**
   - Proceed with restorative filling: **`BS-205` — Composite Filling** (`45 min`, `$280.00` / `28000` cents, category `basic`, specialty `general`, equipment `[]`).
2. **Deep Caries Near Pulp (Endodontic + Prosthodontic Pathway):**
   - **Phase 1:** **`BS-310` — Molar Root Canal Therapy** (`90 min` standard / `105 min` high anxiety, `$1,150.00`, category `major`, specialty `endodontics`, equipment `["endo_microscope"]`).
   - **Mandatory Healing Interval:** Enforce a minimum **14-day healing interval (`min_gap_days: 14`)** between Phase 1 (`BS-310`) and Phase 2 (`BS-320`) to verify symptom resolution.
   - **Phase 2:** **`BS-320` — Ceramic Crown Placement** (`60 min`, `$1,300.00`, category `major`, specialty `general`, equipment `["xray"]`).

## Grounding Requirement

All drafted treatment plans following this pathway MUST cite `HB-SEC-04` (and `HB-SEC-05` / `HB-SEC-06` when endodontic or crown phases are included) and remain in `pending_approval` until dentist sign-off.

> Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.
