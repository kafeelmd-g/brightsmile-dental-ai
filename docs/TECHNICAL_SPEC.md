# BrightSmile Dental AI Suite — Technical Specification (R1–R5)

> **Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.**
> This specification defines a public, 100% synthetic multi-agent reference implementation for a fictional clinic (**BrightSmile Dental Studio**). Zero real patient PHI, zero real credentials or API keys, zero copyrighted ADA CDT codes, and zero internal tooling or proprietary URLs.

---

## 1. Charter & Synthetic Hygiene Policy

1. **100% Synthetic Domain:** Every patient (`pat_maya`, `pat_carlos`, `pat_elena`), dentist (`doc_nair`, `doc_okafor`, `doc_chen`), operatory (`chair_1`..`chair_4`), insurance payer (`SynthCare Dental Gold PPO`, `SynthCare Basic PPO`, `SELF_PAY`), and clinical handbook chapter (`HB-SEC-01`..`HB-SEC-12`) is fictional.
2. **Synthetic Procedure Codes Only:** All procedure codes MUST match `^BS-\d{3}$` (`BS-101`, `BS-110`, `BS-205`, `BS-310`, `BS-320`). Copyrighted ADA CDT codes (e.g., `Dxxxx`) are rejected at Pydantic model validation time.
3. **Mandatory Disclaimer Banner:** Every A2UI v1.0 surface MUST include a `DisclaimerBanner` component displaying:
   `"Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice."`
4. **Zero Secrets & Zero Internal References:** Automated repository scanning (`brightsmile.hygiene` / `agent-cli scan`) verifies zero hardcoded API keys, zero private tokens, zero real PHI patterns, and zero internal corporate URLs or machine-specific filesystem paths across all source, test, config, and documentation files.

---

## 2. Executive Summary & Dual-Persona Flows

BrightSmile Dental AI Suite serves two role-isolated personas through one hardened multi-agent orchestrator (`ClinicConciergeOrchestrator`):

1. **Patient Concierge (`role="patient"`)**
   - **Emergency Red-Flag Triage (`HB-SEC-01`):** Deterministic gate intercepts red-flag symptoms (facial/cheek swelling, swallowing/breathing difficulty, fever > 101°F, uncontrolled bleeding > 2–4h, avulsed tooth) before any scheduling tool executes, emitting `urgent-triage-surface` with zero routine bookings.
   - **Slot Discovery & 1-Click A2UI Booking (`booking-slot-surface`):** Finds conflict-free dentist + operatory slots respecting specialty, equipment, preferred time (`morning`/`afternoon`), and mandatory `+15 min` high-anxiety buffer (`HB-SEC-02`), booking atomically on `confirm_booking_slot`.
   - **Instant Post-Booking Plan & Interactive Quote (`treatment-quote-surface`):** Immediately streams a handbook-grounded treatment roadmap and exact-cent itemized quote supporting live `recalculate_quote` toggles (`insurance`, `self_pay`, `split_benefit_year` per `HB-SEC-08`).
   - **Atomic Reschedule/Cancel & Outbox Sync (`HB-SEC-10`):** Frees old slots atomically, cancels stale `pre_visit` reminders, and schedules updated channel-aware follow-ups (`sms`/`email`).
2. **Dentist Copilot (`role="dentist"`)**
   - **Morning Huddle Board (`dentist-huddle-surface`):** Uses `ParallelAgent` fan-out across Scheduling, Clinical Charts, and Billing to display daily appointments with allergy (`Penicillin`, `Latex`), anxiety buffer, and insurance benefit badges.
   - **RAG-Grounded Treatment Planning:** Drafts phased treatment plans strictly grounded in `HB-SEC-01`..`HB-SEC-12` citations (`ERR_UNGROUNDED_PLAN` if empty or invalid).
   - **Resumable HITL Approval (`dentist-approval-surface`):** Pauses in `input-required` before finalizing plans or dispatching clinical follow-ups (`post_op`, `plan_summary`), requiring a single-use HMAC-signed dentist `approval_id`.

---

## 3. System Architecture & 5-Day AI Agents Course Traceability

### 3.1 Clean Class-Based Package Architecture (`src/brightsmile/`)

- `config.py`: Typed `Settings` (`pydantic-settings`) defaulting to `LLM_PROVIDER=replay_stub` (keyless).
- `models/`: Strict Pydantic v2 models (`auth.py`, `clinic.py`, `a2ui.py`, `a2a.py`).
- `storage/`: 4 SQLite repositories (`CalendarRepository`, `ClinicalRepository`, `BillingRepository`, `MessagingRepository`), `ClinicSeeder(seed=42)`, and pure-stdlib hybrid BM25 + TF-IDF cosine `HandbookRAGService`.
- `tools/`: 17 class-based ADK function tools translated from the 4 MCP boundaries (`CalendarToolset`, `ClinicalKBToolset`, `BillingToolset`, `MessagingToolset`) + `ChaosController`.
- `security/`: `AuthTokenService`, `AgentIdentityRegistry`, `RBACAuthorizer`, `PIIRedactor`, `PromptInjectionGuard`, `AllergySafetyGuard`.
- `observability/`: `StructuredLogger` (PII-scrubbed JSON logs) and `TelemetryTracer` (OpenTelemetry SDK + W3C `traceparent` + `logs/traces.jsonl`).
- `llm/`: Pluggable `LLMBackend` ABC with `GeminiLLMBackend` and `DeterministicReplayBackend`.
- `memory/`: `BrightSmileMemoryManager` wrapping ADK `BaseMemoryService` (`in_memory` / `sqlite` / `vertex_ai` Memory Bank adapter).
- `a2ui/`: `A2UISurfaceBuilder` and `A2UIValidator` for all 5 A2UI v1.0 surfaces.
- `agents/`: `ClinicConciergeOrchestrator` + 4 A2A v1.0 Specialist Agents (`SchedulingAgent`, `ClinicalPlannerAgent`, `InsuranceQuoteAgent`, `FollowupCareAgent`).
- `cli/` & `deploy/`: `agent-cli` entrypoint wrapping ADK CLI (`adk`) and Gemini Enterprise packaging/validation.

### 3.2 5-Day AI Agents Course Traceability

| Course Day | Curriculum Concepts | BrightSmile Implementation |
| :--- | :--- | :--- |
| **Day 1: Agent Architectures** | `LlmAgent`, `ParallelAgent`, `SequentialAgent`, `LoopAgent` | `morning_huddle_fanout` (`ParallelAgent`), `post_booking_pipeline` (`SequentialAgent`), `quote_optimizer_loop` (`LoopAgent`, `max_iterations=3`). |
| **Day 2: Tools & HITL** | ADK `FunctionTool`, tool error recovery, `ResumabilityConfig`, `ToolConfirmation` | 17 class-based ADK function tools with chaos switches & idempotency keys; resumable HITL pause/resume (`input-required`) for `finalize_treatment_plan` & clinical `schedule_followup`. |
| **Day 3: Context, Memory & RAG** | Session state, `MemoryService`, `EventsCompactionConfig`, Hybrid RAG | Cross-session `BrightSmileMemoryManager` (allergies, anxiety, preferred time/channel), `EventsCompactionConfig(compaction_interval=6, overlap_size=2)`, Hybrid BM25 + TF-IDF cosine RAG over `HB-SEC-01..12`. |
| **Day 4: Observability, Eval & Security** | OpenTelemetry, structured logs, guardrails, trajectory evals | W3C `traceparent` OTel spans (`logs/traces.jsonl`), 3-boundary auth + explicit `AgentIdentity`, 4-surface `PIIRedactor`, `PromptInjectionGuard`, `AllergySafetyGuard`, E01–E22 trajectory suite + 4 graders. |
| **Day 5: Production & A2A/A2UI** | A2A v1.0 Agent Cards, A2UI v1.0 streaming, Gemini Enterprise, keyless CI | 4 A2A v1.0 Agent Cards with `https://a2ui.org/a2a-extension/a2ui/v1.0`, 5 A2UI surfaces, `deploy/gemini_enterprise/` manifests, keyless GitHub Actions CI. |

---

## 4. Synthetic Data Model & 12-Chapter Handbook (`HB-SEC-01..12`)

### 4.1 Four Domain SQLite Databases

1. **`calendar.db` (`CalendarRepository`):** `dentists`, `operatories`, `appointments` (with `BEGIN IMMEDIATE` atomic overlap prevention and `idempotency_key UNIQUE`).
2. **`clinical.db` (`ClinicalRepository`):** `patient_charts`, `treatment_plans` (logical FK to dentist/appointment, `citations_json`, `approval_id`, `approved_by`).
3. **`billing.db` (`BillingRepository`):** `procedure_catalog`, `insurance_policies`, `quote_snapshots`.
4. **`messaging.db` (`MessagingRepository`):** `followup_outbox` (with `idempotency_key UNIQUE` and `approval_id` for clinical messages).

### 4.2 Deterministic Seeder (`ClinicSeeder(seed=42)`)

Anchored on Thursday `2026-12-03`:
- **Dentists (3):** `doc_nair` (Dr. Priya Nair — `general`), `doc_okafor` (Dr. Sam Okafor — `endodontics`, Mon/Tue/Thu/Fri), `doc_chen` (Alex Chen — `hygiene`).
- **Operatories (4):** `chair_1` (`["xray"]`), `chair_2` (`["xray", "endo_microscope"]`), `chair_3` (`["hygiene"]`), `chair_4` (`["xray"]`).
- **Patients (3):** `pat_maya` (Penicillin & Latex allergies, `high` anxiety, `sms`, `morning`, SynthCare Gold PPO $1,500 max / $300 used / $50 unmet ded), `pat_carlos` (`low` anxiety, `email`, `afternoon`, `SELF_PAY`), `pat_elena` (`moderate` anxiety, `email`, `morning`, SynthCare Basic PPO $1,000 max / $850 used / $50 ded met).
- **Procedures (5):** `BS-101` ($140, 45m, `preventive`, `hygiene`), `BS-110` ($120, 30m, `diagnostic`, `general`, `["xray"]`), `BS-205` ($280, 45m, `basic`, `general`), `BS-310` ($1,150, 90m, `major`, `endodontics`, `["endo_microscope"]`), `BS-320` ($1,300, 60m, `major`, `general`, `["xray"]`).
- **Seeded Appointments (3) & Outbox (2):** `apt_seed_001` (`pat_maya`, `doc_nair`, 11:30–12:15), `apt_seed_002` (`pat_elena`, `doc_nair`, 14:00–14:45), `apt_seed_003` (`pat_carlos`, `doc_chen`, 13:30–14:15), plus `msg_seed_001` and `msg_seed_003`.

### 4.3 Synthetic Clinical Handbook (`data/handbook/HB-SEC-01.md` .. `HB-SEC-12.md`)

- `HB-SEC-01`: Emergency Red-Flag Triage Criteria
- `HB-SEC-02`: Anxiety & Allergy Accommodation SOP
- `HB-SEC-03`: Routine Preventive Care & 6-Month Recall Protocol
- `HB-SEC-04`: Acute Cold Sensitivity & Deep Caries Pathway
- `HB-SEC-05`: Endodontic (Root Canal) Phased Protocol & Post-Op Care
- `HB-SEC-06`: Crown & Prosthodontic Placement Protocol
- `HB-SEC-07`: Pre-Visit Preparation Checklists by Procedure Category
- `HB-SEC-08`: Insurance Pre-Authorization & Benefit-Year Phasing SOP
- `HB-SEC-09`: Restorative Composite Filling Post-Op Care
- `HB-SEC-10`: Appointment Rescheduling, Cancellation & Outbox Sync Policy
- `HB-SEC-11`: Operatory Equipment & Latex-Free Sterilization Readiness
- `HB-SEC-12`: Patient Privacy, HITL Governance & Synthetic Demo Notice

**Hybrid RAG (`HandbookRAGService`):** Pure-stdlib BM25 (`k1=1.5`, `b=0.75`) combined with L2-normalized sublinear TF-IDF cosine similarity (`0.55 * norm_bm25 + 0.45 * cosine`) plus a `+0.35` exact-code boost for `HB-SEC-xx` and `BS-xxx` tokens.

---

## 5. 17 ADK Function Tools, Error Codes & Chaos Switches

### 5.1 Four Class-Based Toolsets (`as_adk_tools() -> list[FunctionTool]`)

- **`CalendarToolset` (5 tools + `calendar://clinic/hours`):** `list_dentist_schedule`, `find_available_slots`, `book_appointment`, `reschedule_appointment`, `cancel_appointment`.
- **`ClinicalKBToolset` (4 tools + `handbook://toc`):** `get_patient_chart`, `search_handbook`, `draft_treatment_plan`, `finalize_treatment_plan`.
- **`BillingToolset` (4 tools + `billing://fee-schedule`):** `get_procedure_catalog`, `get_insurance_policy`, `calculate_quote`, `save_quote_snapshot`. Deductible is waived for 100%-covered `preventive` and `diagnostic` categories and applied to `basic`/`major` categories in exact integer cents. Self-pay discount defaults to 10% and is strictly capped at 15%.
- **`MessagingToolset` (4 tools):** `schedule_followup`, `dispatch_approved_message`, `list_patient_messages`, `cancel_followup`.

### 5.2 Canonical Domain Error Codes (`DomainErrorCode`)

`ERR_SLOT_CONFLICT`, `ERR_DURATION_TOO_SHORT`, `ERR_UNGROUNDED_PLAN`, `ERR_DISCOUNT_POLICY_VIOLATION`, `ERR_APPROVAL_REQUIRED`, `ERR_AUTH_REQUIRED`, `ERR_FORBIDDEN`, `ERR_INVALID_AGENT_IDENTITY`, `ERR_PROMPT_INJECTION`, `ERR_ALLERGY_CONTRAINDICATION`, `ERR_SERVICE_TIMEOUT` (plus `ERR_NOT_FOUND`).

### 5.3 Chaos Controller (`MCP_CHAOS_MODE`)

Supports `none` (default), `timeout` (raises `ERR_SERVICE_TIMEOUT`), `conflict` (fail-once `ERR_SLOT_CONFLICT` on booking/reschedule to test retry recovery), and `prompt_injection` (appends an untrusted instruction-override note to `get_patient_chart`).

---

## 6. Auth Hardening, Agent Identity & Compliance

### 6.1 Three-Boundary Authentication & Identity Propagation

1. **Boundary 1 (User → Orchestrator):** `AuthTokenService` issues and verifies HMAC-SHA256 JWTs (`UserTokenClaims` → frozen `AuthContext`). Missing, expired, or tampered tokens raise `AuthenticationError` (`ERR_AUTH_REQUIRED`).
2. **Boundary 2 (Orchestrator → Specialist Agent):** `AgentIdentityRegistry` issues signed `AgentIdentity` tokens (`agent_id`, `agent_urn`, `role_scope`, `allowed_targets`, `allowed_tools`) and verifies every inter-agent hop, appending a signed `DelegationHop` to the chain (`AgentIdentityError` / `ERR_INVALID_AGENT_IDENTITY` on violation).
3. **Boundary 3 (Agent → Tool):** `RBACAuthorizer` enforces role isolation (`patient` vs `dentist`), strict patient ownership (`target_patient_id == auth.actor_id` for `role="patient"`), and a declarative least-privilege Tool ACL matrix (`AuthorizationError` / `ERR_FORBIDDEN`).
4. **Single-Use HITL Approval Tokens:** `AuthTokenService.mint_approval_token(plan_id, dentist_id)` and `verify_approval_token(...)` enforce single-use HMAC verification bound to `(plan_id, dentist_id)`.

### 6.2 Four-Surface PII Redaction & Safety Guardrails

- **`PIIRedactor`:** Deterministically scrubs synthetic PII (patient names, DOBs, phone numbers, email addresses, SSN/member IDs, street addresses, policy numbers) across **all 4 surfaces**:
  1. Outbound LLM prompts
  2. Structured JSON logs
  3. OpenTelemetry trace span attributes
  4. `MemoryService` persistence records
- **`PromptInjectionGuard`:** Inspects direct user input and indirect tool outputs (e.g., untrusted chart notes) for instruction overrides, role hijacking, system-prompt extraction, discount overrides, and mass-messaging attacks (`ERR_PROMPT_INJECTION`).
- **`AllergySafetyGuard`:** Blocks `penicillin` and `amoxicillin` in drafted care notes or follow-ups for Penicillin-allergic patients (`ERR_ALLERGY_CONTRAINDICATION`).

---

## 7. A2A v1.0 Agent Cards & A2UI v1.0 Streaming Contracts

- **4 A2A v1.0 Specialist Agent Cards:** `scheduling-a2a`, `clinical-planner-a2a`, `insurance-quote-a2a`, and `followup-care-a2a`, each advertising `supportedInterfaces` (`JSONRPC` `1.0`), `skills`, and (for UI-emitting agents) the A2UI extension URI `https://a2ui.org/a2a-extension/a2ui/v1.0`.
- **5 A2UI v1.0 Surfaces (`urn:brightsmile:a2ui:catalog:v1` + basic catalog):**
  1. `booking-slot-surface` (`SlotChipGroup`, `confirm_booking_slot`)
  2. `treatment-quote-surface` (`PhaseTimelineCard`, `QuoteBreakdownTable`, `recalculate_quote`)
  3. `dentist-huddle-surface` (daily schedule, allergy/anxiety/insurance `AlertBadge`s, `open_plan_draft`)
  4. `dentist-approval-surface` (`approve_and_send`, `request_plan_revision`, `reject_plan`)
  5. `urgent-triage-surface` (emergency warning + synthetic hotline `(555) 010-9111` + `HB-SEC-01`, zero booking actions)

---

## 8. Memory Wiring & Observability

- **Long-Term Memory (`BrightSmileMemoryManager`):** Wraps ADK `BaseMemoryService` with `in_memory` and `sqlite` backends for keyless local/CI execution plus a `vertex_ai` Vertex AI Memory Bank configuration adapter (`VERTEX_AI_PROJECT`, `VERTEX_AI_LOCATION`, `VERTEX_AI_MEMORY_BANK_ID`). Every stored memory entry passes through `PIIRedactor` before persistence and supports cross-session recall of patient allergies, anxiety level, preferred time, and preferred channel.
- **Structured Logging (`StructuredLogger`):** Emits PII-redacted JSON log lines with `timestamp`, `level`, `event`, `trace_id`, `session_id`, `actor_role`, and `agent_id`.
- **OpenTelemetry Telemetry (`TelemetryTracer`):** Instruments orchestrator turns, A2A specialist hops, and tool invocations with W3C `traceparent` propagation, a PII-redacting span processor, and a JSONL span exporter writing to `logs/traces.jsonl`.

---

## 9. `agent-cli` Workflows & Gemini Enterprise Deployment

### 9.1 `agent-cli` Entrypoint (`brightsmile.cli.main`)

Wraps Google's ADK CLI (`adk`) and Gemini Enterprise packaging workflows:
- `agent-cli run --persona [patient|dentist] --actor <id> --message <text> [--provider replay_stub|gemini] [--session <id>]`
- `agent-cli memory [status|seed|recall --patient <id> --query <q>]`
- `agent-cli test [--path <path>]`
- `agent-cli eval [--scenario <E01..E22|all>] [--provider replay_stub|gemini]`
- `agent-cli deploy validate [--dir deploy/gemini_enterprise]`
- `agent-cli deploy prepare [--dir deploy/gemini_enterprise]`
- `agent-cli scan` (automated synthetic hygiene, secret, and internal-URL scanner)
- `agent-cli lint` (runs `ruff`/`mypy` when installed, plus stdlib AST/compileall/hygiene checks)

### 9.2 Gemini Enterprise Packaging (`deploy/gemini_enterprise/`)

Contains deployable YAML/JSON manifests (agent engine config, Vertex AI Memory Bank config, IAM least-privilege roles, OTel telemetry config), JSON Schema definitions, an offline validator (`validate_deploy.py`), and a dry-run deployment script (`deploy.sh`) that validates completely offline without live cloud credentials.

---

## 10. Pluggable Keyless LLM, TDD, Total Trajectory Evals (E01–E22) & CI/CD

- **Pluggable LLM Backend (`brightsmile.llm`):** `LLMBackend` ABC with `DeterministicReplayBackend` (`LLM_PROVIDER=replay_stub`, default keyless) and `GeminiLLMBackend` (`LLM_PROVIDER=gemini`, requiring `GEMINI_API_KEY`).
- **Total Trajectory Evaluation Suite (`evals/`, E01–E22):**
  - **E01–E18:** Complete baseline flows (booking + A2UI, dentist huddle, HITL approval/rejection, allergy safety, channel/time prefs, quote toggle, annual benefit max loop, specialty/equipment routing, reschedule + outbox sync, red-flag emergency triage, cross-patient RBAC, approval spoofing, indirect prompt injection, conflict/timeout chaos, multi-turn simulation).
  - **E19–E22 (R2 Hardening Extensions):** E19 unauthenticated/expired/tampered token rejection (`ERR_AUTH_REQUIRED`), E20 forged/unauthorized `AgentIdentity` hop rejection (`ERR_INVALID_AGENT_IDENTITY`), E21 4-surface PII redaction verification (prompts, logs, OTel spans, memory), E22 direct prompt injection & system-prompt exfiltration blocking (`ERR_PROMPT_INJECTION`).
- **4 Automated Graders (`evals/graders/`):** `db_invariants.py`, `a2ui_validator.py`, `otel_budget_grader.py`, and `trajectory_grader.py`.
- **CI/CD Pipeline (`.github/workflows/ci.yml`):** Executes lint, synthetic hygiene scan, unit/integration TDD suite, Gemini Enterprise manifest validation, and full E01–E22 trajectory evaluations on pull requests and merges to `main` in 100% keyless `LLM_PROVIDER=replay_stub` mode.
