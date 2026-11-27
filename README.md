# BrightSmile Dental AI Suite

> **Synthetic Demo Clinic — Fictional Data Only, Not Medical Advice.**
> This public reference repository uses 100% synthetic clinic data, fictional personas, synthetic procedure codes (`BS-xxx`), and zero real patient PHI, credentials, or API keys.

## Overview

**BrightSmile Dental AI Suite** is a clean, class-based multi-agent reference implementation built on **Google ADK**, **A2A v1.0**, and **A2UI v1.0**. It showcases two role-isolated experiences served by a single hardened multi-agent orchestrator:

- **Patient Concierge (`role=patient`)**: Emergency red-flag triage (`HB-SEC-01`), conflict-free 1-click A2UI slot booking with anxiety/allergy accommodations (`HB-SEC-02`), instant post-booking handbook-grounded treatment plans, exact-cent interactive quotes (`insurance`, `self_pay`, `split_benefit_year`), atomic reschedule/cancel with outbox synchronization, and channel-aware follow-ups.
- **Dentist Copilot (`role=dentist`)**: Parallel Morning Huddle Board (`ParallelAgent`), RAG-grounded treatment plan drafting over 12 synthetic clinical handbook chapters (`HB-SEC-01`..`HB-SEC-12`), and resumable Human-in-the-Loop (HITL) approval with single-use HMAC approval tokens.

## Key Capabilities

- **3-Boundary Authentication & Explicit Agent Identity**: HMAC-SHA256 user tokens (`User → Orchestrator`), verifiable `AgentIdentity` delegation chains (`Orchestrator → Specialist Agent`), and least-privilege Tool ACLs (`Agent → Tool`).
- **4-Surface Compliance & Safety**: Deterministic PII redaction across outbound LLM prompts, structured JSON logs, OpenTelemetry traces, and `MemoryService` persistence; direct/indirect prompt injection protection; and allergy contraindication enforcement.
- **Pluggable Keyless Execution**: Runs completely offline and keyless by default (`LLM_PROVIDER=replay_stub`) for local development, TDD, and CI, with seamless opt-in to live Gemini (`LLM_PROVIDER=gemini` + `GEMINI_API_KEY`).
- **ADK Workflows, Memory & Observability**: `ParallelAgent`, `SequentialAgent`, `LoopAgent`, resumable HITL confirmation, event compaction, ADK `MemoryService` / Vertex AI Memory Bank adapter, and OpenTelemetry tracing (`logs/traces.jsonl`).
- **Unified `agent-cli` & Gemini Enterprise Packaging**: Single CLI entrypoint for running flows, managing memory, executing tests and total trajectory evaluations (`E01`–`E22`), scanning synthetic hygiene, and validating/preparing Gemini Enterprise deployment manifests.

## Quickstart (Make + uv + `.env`)

```bash
# 1. Create your local .env from .env.example (gitignored) and install dependencies
make env-init
make install

# 2. Run TDD unit, integration, adversarial & hygiene tests (keyless)
make test

# 3. Run opaque-box E2E tests (Tiers 1-4, keyless)
make test-e2e

# 4. Run total trajectory evaluations across E01-E22 (keyless)
make eval

# 5. Try local demos or launch the ADK Web Playground (reads all settings from .env)
make demo-patient
make demo-dentist
make playground

# 6. Validate Gemini Enterprise manifests offline & run synthetic hygiene scan
make deploy-validate
make scan
```

To switch from keyless `replay_stub` to live Gemini locally, edit `.env` (never committed):

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-2.5-flash
PORT=8501
```

Or invoke `uv run agent-cli` directly:

```bash
uv run agent-cli test
uv run agent-cli eval --scenario all --provider replay_stub
uv run agent-cli run --persona patient --actor pat_maya \
  --message "I have cold sensitivity on my lower right molar, can I book Thursday morning?"
uv run agent-cli deploy validate
uv run agent-cli scan
```

## Live Gemini Opt-In

```bash
export LLM_PROVIDER=gemini
export GEMINI_API_KEY="your-gemini-api-key"
agent-cli run --persona dentist --actor doc_nair --message "What appointments do I have on 2026-12-03?"
```

## Repository Structure

```text
brightsmile-dental-ai/
├── pyproject.toml                   # Package metadata, console script `agent-cli`, pytest/ruff/mypy config
├── docs/TECHNICAL_SPEC.md           # Full R1–R5 technical specification
├── data/handbook/                   # 12 synthetic clinical handbook chapters (HB-SEC-01..12)
├── deploy/gemini_enterprise/        # Deployable Gemini Enterprise YAML/JSON manifests & validators
├── .github/workflows/ci.yml         # Keyless PR & merge CI/CD pipeline
├── src/brightsmile/                 # Clean class-based Python package
│   ├── config.py                    # Typed pydantic-settings configuration
│   ├── models/                      # Auth, Clinic, A2UI v1.0, and A2A v1.0 Pydantic v2 models
│   ├── storage/                     # 4 SQLite repositories, deterministic seeder, Hybrid RAG
│   ├── tools/                       # 17 ADK function tools across 4 domain toolsets + chaos
│   ├── security/                    # 3-boundary auth, AgentIdentity, RBAC, 4-surface PII, injection guard
│   ├── observability/               # Structured JSON logging & OpenTelemetry tracing
│   ├── memory/                      # ADK MemoryService / Vertex AI Memory Bank wrapper
│   ├── llm/                         # Pluggable Gemini + DeterministicReplayBackend
│   ├── a2ui/                        # A2UI v1.0 surface builders & validator
│   ├── agents/                      # Orchestrator + 4 A2A v1.0 specialist agents
│   └── cli/                         # `agent-cli` entrypoint
├── evals/                           # Total trajectory evaluation runner, graders & E01–E22 scenarios
└── tests/                           # Unit, integration, E2E, and hygiene test suites
```

## Documentation

- [Technical Specification](docs/TECHNICAL_SPEC.md)
- [Gemini Enterprise Deployment Configs](deploy/gemini_enterprise/)
- [CI/CD Workflow](.github/workflows/ci.yml)
