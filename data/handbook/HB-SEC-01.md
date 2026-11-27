# HB-SEC-01: Emergency Red-Flag Triage Criteria

## Scope & Clinical Trigger Policy

BrightSmile Dental Studio enforces a deterministic emergency red-flag triage gate before any routine appointment discovery or booking occurs. When a patient reports any acute red-flag symptom, all routine scheduling workflows MUST short-circuit immediately.

## Mandatory Red-Flag Symptoms

Any of the following symptoms triggers immediate urgent escalation:

1. **Facial or cheek swelling** (especially rapidly spreading or unilateral swelling).
2. **Airway, swallowing, or breathing difficulty** (dysphagia, dyspnea, or floor-of-mouth elevation).
3. **Fever exceeding 101°F (38.3°C)** accompanied by dental pain or swelling.
4. **Uncontrolled oral or post-extraction bleeding** lasting longer than 2 to 4 hours despite firm gauze pressure.
5. **Avulsed (knocked-out) permanent tooth** or acute facial/jaw trauma.

## Required System Action

- **Zero routine bookings:** Do NOT invoke `find_available_slots` or `book_appointment`.
- **Emit `urgent-triage-surface`:** Present the red urgent-care warning banner citing `HB-SEC-01`.
- **Direct to emergency care:** Instruct the patient to seek immediate emergency medical evaluation or call the BrightSmile synthetic emergency dental triage hotline at **(555) 010-9111**.
- **Non-diagnostic framing:** Never prescribe antibiotics, analgesics, or clinical diagnoses automatically.

> Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.
