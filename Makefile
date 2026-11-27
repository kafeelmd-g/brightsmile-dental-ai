.PHONY: help install test test-e2e test-all eval lint scan memory-seed memory-status demo-patient demo-dentist deploy-validate deploy-prepare playground clean

export PATH := $(HOME)/.local/bin:$(PATH)
PROVIDER ?= replay_stub
SCENARIO ?= all
PORT ?= 8501

# ==============================================================================
# Help
# ==============================================================================

help:
	@echo "BrightSmile Dental AI Suite — Local Make + uv Commands"
	@echo ""
	@echo "  make install           Install dependencies with uv (uv sync --dev)"
	@echo "  make test              Run keyless TDD unit, integration, adversarial & hygiene tests"
	@echo "  make test-e2e          Run opaque-box E2E test suite (Tiers 1-4)"
	@echo "  make test-all          Run both TDD suite and E2E suite"
	@echo "  make eval              Run total trajectory evaluations (SCENARIO=all PROVIDER=replay_stub)"
	@echo "  make lint              Run static lint, type annotations, ruff, mypy, and hygiene checks"
	@echo "  make scan              Run synthetic hygiene & secret scanner"
	@echo "  make memory-seed       Seed synthetic clinic SQLite DBs & patient memory profiles"
	@echo "  make memory-status     Show ADK MemoryService / Memory Bank status"
	@echo "  make demo-patient      Run a keyless Patient Concierge booking turn"
	@echo "  make demo-dentist      Run a keyless Dentist Copilot morning huddle turn"
	@echo "  make deploy-validate   Validate Gemini Enterprise manifests offline"
	@echo "  make deploy-prepare    Generate offline dry-run Gemini Enterprise deployment bundle"
	@echo "  make playground        Launch ADK Web UI via agent-cli (PORT=8501)"
	@echo "  make clean             Remove local runtime databases, logs, and caches"

# ==============================================================================
# Installation & Setup
# ==============================================================================

install:
	@command -v uv >/dev/null 2>&1 || { echo "uv is not installed. Install uv from https://docs.astral.sh/uv/"; exit 1; }
	uv sync --dev

# ==============================================================================
# Testing & Agent Evaluation (Keyless by Default)
# ==============================================================================

test:
	LLM_PROVIDER=$(PROVIDER) uv run agent-cli test

test-e2e:
	LLM_PROVIDER=$(PROVIDER) uv run pytest tests/e2e

test-all: test test-e2e

eval:
	@echo "==============================================================================="
	@echo "| Running BrightSmile Total Trajectory Evaluations ($(SCENARIO), $(PROVIDER))"
	@echo "==============================================================================="
	LLM_PROVIDER=$(PROVIDER) uv run agent-cli eval --scenario $(SCENARIO) --provider $(PROVIDER)

# ==============================================================================
# Code Quality & Synthetic Hygiene
# ==============================================================================

lint:
	uv run agent-cli lint

scan:
	uv run agent-cli scan

# ==============================================================================
# Interactive Local Demos & Memory
# ==============================================================================

memory-seed:
	uv run agent-cli memory seed --reset

memory-status:
	uv run agent-cli memory status

demo-patient:
	LLM_PROVIDER=$(PROVIDER) uv run agent-cli run \
		--persona patient \
		--actor pat_maya \
		--provider $(PROVIDER) \
		--message "I have cold sensitivity on my lower right molar, can I book Thursday morning?"

demo-dentist:
	LLM_PROVIDER=$(PROVIDER) uv run agent-cli run \
		--persona dentist \
		--actor doc_nair \
		--provider $(PROVIDER) \
		--message "What appointments do I have on 2026-12-03?"

playground:
	@echo "==============================================================================="
	@echo "| Starting BrightSmile Dental AI ADK Web Playground on port $(PORT)..."
	@echo "|                                                                             |"
	@echo "| Select the 'app' folder in the UI to interact with BrightSmile.             |"
	@echo "| Try asking: I have cold sensitivity on my lower right molar, Thu morning?   |"
	@echo "| Note: Live Gemini mode uses LLM_PROVIDER=gemini and GEMINI_API_KEY.         |"
	@echo "==============================================================================="
	LLM_PROVIDER=$(PROVIDER) uv run agent-cli adk web . --port $(PORT) --reload_agents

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
