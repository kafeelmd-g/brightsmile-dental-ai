.PHONY: help env-init install test test-e2e test-all eval lint scan memory-seed memory-status demo-patient demo-dentist deploy-validate deploy-prepare playground clean

export PATH := $(HOME)/.local/bin:$(PATH)

# Load local .env if present (gitignored) so all local settings live in one place.
ifneq (,$(wildcard ./.env))
include .env
export
endif

HOST ?= 0.0.0.0
HOST ?= 127.0.0.1
PORT ?= 8501
ALLOW_ORIGINS ?= regex:https?://.*
SCENARIO ?= all
EVAL_PROVIDER ?= replay_stub

# ==============================================================================
# Help
# ==============================================================================

help:
	@echo "BrightSmile Dental AI Suite — Local Make + uv Commands"
	@echo ""
	@echo "  make env-init          Create local .env from .env.example (if not present)"
	@echo "  make install           Install dependencies with uv (uv sync --dev)"
	@echo "  make playground        Launch ADK Web UI using .env settings (HOST=0.0.0.0 PORT=8501)"
	@echo "  make demo-patient      Run a Patient Concierge turn (uses .env LLM_PROVIDER)"
	@echo "  make demo-dentist      Run a Dentist Copilot huddle turn (uses .env LLM_PROVIDER)"
	@echo "  make test              Run keyless TDD unit, integration, adversarial & hygiene tests"
	@echo "  make test-e2e          Run keyless opaque-box E2E test suite (Tiers 1-4)"
	@echo "  make test-all          Run both TDD suite and E2E suite (keyless)"
	@echo "  make eval              Run total trajectory evaluations (SCENARIO=all EVAL_PROVIDER=replay_stub)"
	@echo "  make lint              Run static lint, type annotations, ruff, mypy, and hygiene checks"
	@echo "  make scan              Run synthetic hygiene & secret scanner"
	@echo "  make memory-seed       Seed synthetic clinic SQLite DBs & patient memory profiles"
	@echo "  make memory-status     Show ADK MemoryService / Memory Bank status"
	@echo "  make deploy-validate   Validate Gemini Enterprise manifests offline"
	@echo "  make deploy-prepare    Generate offline dry-run Gemini Enterprise deployment bundle"
	@echo "  make clean             Remove local runtime databases, logs, and caches"

# ==============================================================================
# Installation & Local Environment Setup
# ==============================================================================

env-init:
	@if [ -f .env ]; then \
		echo ".env already exists — keeping your local configuration."; \
	else \
		cp .env.example .env; \
		echo "Created .env from .env.example. Edit .env to configure local settings."; \
	fi

install:
	@command -v uv >/dev/null 2>&1 || { echo "uv is not installed. Install uv from https://docs.astral.sh/uv/"; exit 1; }
	uv sync --dev

# ==============================================================================
# Testing & Agent Evaluation (Pinned Keyless by Default)
# ==============================================================================

test:
	env -u GEMINI_API_KEY -u GOOGLE_API_KEY LLM_PROVIDER=replay_stub uv run agent-cli test

test-e2e:
	env -u GEMINI_API_KEY -u GOOGLE_API_KEY LLM_PROVIDER=replay_stub uv run pytest tests/e2e

test-all: test test-e2e

eval:
	@echo "==============================================================================="
	@echo "| Running BrightSmile Total Trajectory Evaluations ($(SCENARIO), $(EVAL_PROVIDER))"
	@echo "==============================================================================="
	env -u GEMINI_API_KEY -u GOOGLE_API_KEY LLM_PROVIDER=$(EVAL_PROVIDER) uv run agent-cli eval --scenario $(SCENARIO) --provider $(EVAL_PROVIDER)

# ==============================================================================
# Code Quality & Synthetic Hygiene
# ==============================================================================

lint:
	uv run agent-cli lint

scan:
	uv run agent-cli scan

# ==============================================================================
# Interactive Local Demos, Playground & Memory (Driven by .env)
# ==============================================================================

memory-seed:
	uv run agent-cli memory seed --reset

memory-status:
	uv run agent-cli memory status

demo-patient:
	uv run agent-cli run \
		--persona patient \
		--actor pat_maya \
		$(if $(PROVIDER),--provider $(PROVIDER),) \
		--message "I have cold sensitivity on my lower right molar, can I book Thursday morning?"

demo-dentist:
	uv run agent-cli run \
		--persona dentist \
		--actor doc_nair \
		$(if $(PROVIDER),--provider $(PROVIDER),) \
		--message "What appointments do I have on 2026-12-03?"

playground:
	@echo "==============================================================================="
	@echo "| Starting BrightSmile Dental AI ADK Web Playground on $(HOST):$(PORT)..."
	@echo "| Config loaded from: .env (LLM_PROVIDER=$${LLM_PROVIDER:-replay_stub})"
	@echo "| Allowed Origins: $(ALLOW_ORIGINS)"
	@echo "|                                                                             |"
	@echo "| Select the 'app' folder in the UI to interact with BrightSmile.             |"
	@echo "| Try asking: I have cold sensitivity on my lower right molar, Thu morning?   |"
	@echo "==============================================================================="
	uv run agent-cli adk web . --host $(HOST) --port $(PORT) --allow_origins "$(ALLOW_ORIGINS)" --reload_agents

# ==============================================================================
# Gemini Enterprise Deployment Preparation (Offline / Dry-Run)
# ==============================================================================

deploy-validate:
	uv run agent-cli deploy validate --dir deploy/gemini_enterprise
	bash -n deploy/gemini_enterprise/deploy.sh
	bash deploy/gemini_enterprise/deploy.sh --dry-run

deploy-prepare:
	uv run agent-cli deploy prepare --dir deploy/gemini_enterprise

# ==============================================================================
# Cleanup
# ==============================================================================

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache data/runtime logs
