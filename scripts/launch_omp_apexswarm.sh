#!/usr/bin/env zsh
# Launch Oh My Pi (`omp`) against ApexSwarm (`inkling_lab.apex_server`).
#
# Automatically maps omp's native model roles to ApexSwarm's 3 virtual models:
#   --model apex/apex-swarm-auto  (adaptive per-turn routing)
#   --smol  apex/apex-swarm-fast  (titles, compaction, quick summaries -> 1-lane instant)
#   --plan  apex/apex-swarm-max   (architectural planning -> full 20-lane ApexSwarm)
#   --slow  apex/apex-swarm-max   (heavy coding/debugging -> full 20-lane ApexSwarm)

set -euo pipefail

source "${0:A:h}/ialocal_client_runtime.zsh"
OMP_BIN="$(ialocal_client_binary omp "${NEXTLM_OMP_BIN:-}" || true)"
MODEL="${NEXTLM_OMP_APEX_MODEL:-apex-swarm-auto}"
BASE_URL="${NEXTLM_APEX_URL:-http://127.0.0.1:18940/v1}"
API_KEY="${NEXTLM_APEX_API_KEY:-${OPENAI_API_KEY:-local}}"
PROVIDER="${NEXTLM_OMP_APEX_PROVIDER:-apex}"
OMP_CONFIG_DIR="${OMP_CODING_AGENT_DIR:-${PI_CODING_AGENT_DIR:-$IALOCAL_CLIENT_RUNTIME/state/omp}}"
export PI_CODING_AGENT_DIR="$OMP_CONFIG_DIR"

if [[ -z "$OMP_BIN" || ! -x "$OMP_BIN" ]]; then
  print -u2 "omp (Oh My Pi) no encontrado."
  exit 127
fi
if [[ "${1:-}" == --version || "${1:-}" == --help ]]; then
  exec "$OMP_BIN" "$@"
fi
if ! curl -fsS -m 5 "${BASE_URL%/v1}/health" >/dev/null 2>&1; then
  print -u2 "ApexSwarm proxy no responde en $BASE_URL. Arranca el stack con: scripts/start_apexswarm_stack.sh"
  exit 4
fi

# Register all 3 virtual models cleanly via ialocal_omp_config.py
for mid in apex-swarm-fast apex-swarm-max apex-swarm-auto; do
  FIELDS="$(python3 "$IALOCAL_CLIENT_REPO/scripts/ialocal_omp_config.py" \
    "$BASE_URL" "$mid" "$API_KEY" "$PROVIDER" "$OMP_CONFIG_DIR" --shell)"
done
IFS=$'\t' read -r OMP_DEFAULT_THINKING OMP_CLI_THINKING OMP_RESERVE_TOKENS _ <<< "$FIELDS"

"$OMP_BIN" config set startup.setupWizard false >/dev/null 2>&1 || true
"$OMP_BIN" config set setupVersion 1 >/dev/null 2>&1 || true
"$OMP_BIN" config set defaultThinkingLevel "$OMP_DEFAULT_THINKING" >/dev/null 2>&1 || true
"$OMP_BIN" config set compaction.reserveTokens "$OMP_RESERVE_TOKENS" >/dev/null 2>&1 || true

export PI_SMOL_MODEL="${PI_SMOL_MODEL:-$PROVIDER/apex-swarm-fast}"
export PI_PLAN_MODEL="${PI_PLAN_MODEL:-$PROVIDER/apex-swarm-max}"
export PI_SLOW_MODEL="${PI_SLOW_MODEL:-$PROVIDER/apex-swarm-max}"

print -r -- "[omp] provider '$PROVIDER' -> $BASE_URL (main=$MODEL, smol=apex-swarm-fast, plan/slow=apex-swarm-max)"

EXTRA_ARGS=()
HAS_MODEL=0
HAS_THINKING=0
for arg in "$@"; do
  case "$arg" in
    --model|--model=*) HAS_MODEL=1 ;;
    --thinking|--thinking=*) HAS_THINKING=1 ;;
  esac
done
if (( HAS_MODEL == 0 )); then
  EXTRA_ARGS+=(--model "$PROVIDER/$MODEL" --smol "$PI_SMOL_MODEL" --slow "$PI_SLOW_MODEL" --plan "$PI_PLAN_MODEL")
fi
if (( HAS_THINKING == 0 )); then
  EXTRA_ARGS+=(--thinking "$OMP_CLI_THINKING")
fi

# Auto-bind deterministic workspace memory to the current git repo or directory (zero-config).
if [[ -z "${APEX_MEMORY_NAMESPACE:-}" ]]; then
  _apex_repo_root="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
  _apex_repo_root="${_apex_repo_root:A}"
  _apex_repo_base="${_apex_repo_root:t}"
  _apex_repo_slug="$(print -rn -- "$_apex_repo_base" | (iconv -f UTF-8 -t ASCII//TRANSLIT 2>/dev/null || cat) | LC_ALL=C tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-+//; s/-+$//' | cut -c1-32)"
  [[ -z "$_apex_repo_slug" ]] && _apex_repo_slug="workspace"
  _apex_repo_hash="$(print -rn -- "$_apex_repo_root" | (shasum -a 256 2>/dev/null || sha256sum) | cut -c1-8)"
  export APEX_MEMORY_NAMESPACE="repo-${_apex_repo_slug}-${_apex_repo_hash}"
fi
export APEX_MEMORY_MODE="${APEX_MEMORY_MODE:-deterministic}"
export APEX_MCP_MEMORY_TOOLS="${APEX_MCP_MEMORY_TOOLS:-1}"

exec "$OMP_BIN" "${EXTRA_ARGS[@]}" "$@"
