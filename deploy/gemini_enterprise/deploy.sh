#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MODE="dry-run"

usage() {
  cat <<'EOF'
Usage: deploy.sh [--dry-run | --live]

Prepares and validates the BrightSmile Dental AI Suite for Gemini Enterprise.
Defaults to --dry-run (completely offline, zero cloud calls).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --live)
      MODE="live"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3 || true)"
fi
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "ERROR: No python3 interpreter found." >&2
  exit 1
fi

echo "[brightsmile-deploy] Mode: ${MODE}"
echo "[brightsmile-deploy] Validating Gemini Enterprise manifests offline..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/validate_deploy.py" --dir "${SCRIPT_DIR}"

if [[ "${MODE}" == "dry-run" ]]; then
  echo "[brightsmile-deploy] Dry-run complete. Deployment plan (no live cloud calls executed):"
  echo "  1. Package app: brightsmile.agents.orchestrator:ClinicConciergeOrchestrator"
  echo "  2. Configure Memory Bank: ${SCRIPT_DIR}/memory_bank_config.yaml"
  echo "  3. Apply IAM & Auth Policy: ${SCRIPT_DIR}/iam_and_auth_policy.yaml"
  echo "  4. Register A2A v1.0 Specialists: ${SCRIPT_DIR}/a2a_endpoints.json"
  exit 0
fi

# Live deployment guardrails: require explicit non-placeholder cloud configuration.
DEV_AUTH_DEFAULT="brightsmile-dev-keyless-hmac-secret-do-not-use-in-prod"
REQUIRED_VARS=(
  "VERTEX_AI_PROJECT"
  "VERTEX_AI_LOCATION"
  "VERTEX_AI_MEMORY_BANK_ID"
  "GEMINI_API_KEY"
  "BRIGHTSMILE_AUTH_SECRET"
)

MISSING_VARS=()
for var_name in "${REQUIRED_VARS[@]}"; do
  var_value="${!var_name:-}"
  if [[ -z "${var_value}" ]]; then
    MISSING_VARS+=("${var_name}")
  fi
done

if [[ ${#MISSING_VARS[@]} -gt 0 ]]; then
  echo "ERROR: Missing required environment variables for --live deployment: ${MISSING_VARS[*]}" >&2
  exit 1
fi

if [[ "${BRIGHTSMILE_AUTH_SECRET}" == "${DEV_AUTH_DEFAULT}" ]]; then
  echo "ERROR: BRIGHTSMILE_AUTH_SECRET must not use the development default in --live mode." >&2
  exit 1
fi

if [[ "${VERTEX_AI_PROJECT}" == "brightsmile-demo-project" ]]; then
  echo "ERROR: VERTEX_AI_PROJECT must be set to a real target GCP project in --live mode." >&2
  exit 1
fi

ADK_BIN="${REPO_ROOT}/.venv/bin/adk"
if [[ ! -x "${ADK_BIN}" ]]; then
  ADK_BIN="$(command -v adk || true)"
fi
if [[ -z "${ADK_BIN}" ]]; then
  echo "ERROR: Google ADK CLI ('adk') not found for --live deployment." >&2
  exit 1
fi

echo "[brightsmile-deploy] Executing live ADK Agent Engine deployment..."
exec "${ADK_BIN}" deploy agent_engine \
  --project="${VERTEX_AI_PROJECT}" \
  --region="${VERTEX_AI_LOCATION}" \
  --display_name="brightsmile-dental-ai" \
  "${REPO_ROOT}/src/brightsmile"
