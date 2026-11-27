# HB-SEC-12: Patient Privacy, HITL Governance & Synthetic Demo Notice

## Human-in-the-Loop (HITL) Clinical Governance

- All drafted treatment plans (`draft_treatment_plan`) MUST cite valid handbook sections (`HB-SEC-01`..`HB-SEC-12`) and persist in `status = "pending_approval"`.
- Finalizing a treatment plan (`finalize_treatment_plan`) or scheduling/dispatching clinical patient messages (`post_op`, `plan_summary`) strictly requires `role = "dentist"` and a single-use HMAC-verified **`approval_id`** (`ERR_APPROVAL_REQUIRED` if absent or invalid).

## Privacy & 4-Surface PII Redaction Policy

- Patient personally identifiable information (names, dates of birth, phone numbers, email addresses, policy/member IDs, and street addresses) is scrubbed automatically across **four surfaces**:
  1. Outbound LLM prompts
  2. Structured JSON application logs
  3. OpenTelemetry trace spans (`logs/traces.jsonl`)
  4. Long-term `MemoryService` persistence
- Role-based access control (`RBACAuthorizer`) isolates `patient` and `dentist` sessions and blocks cross-patient chart access (`ERR_FORBIDDEN`).

## Mandatory Synthetic Demo Notice

Every A2UI surface rendered by BrightSmile Dental AI Suite MUST display a `DisclaimerBanner` with the exact notice below.

> Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.
