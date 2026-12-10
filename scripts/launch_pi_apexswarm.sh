#!/usr/bin/env zsh
# Launch the `pi` coding agent against ApexSwarm (`inkling_lab.apex_server`).
#
# Optional low-token concise mode (-37% to -47% token savings on effort=none loops):
#   1. Proxy concise continuation: run ApexSwarm with `APEX_CONCISE_TOOL_EFFORT=none`
#      and launch `pi` with `--concise` or `APEX_PI_CONCISE=1` (adds `--thinking off`
#      unless `--thinking` is already specified, mapping to `reasoning_effort=none`).
#   2. Optional LoRA-adapted llama.cpp backend: serve `llama-server` with
#      `harness-hub/Inkling-2-Mini-pi-adapted-preview-GGUF` (`Inkling-2-Mini-pi-lora-F16.gguf`)
#      via `APEX_ENGINE=llamacpp APEX_LLAMA_LORA=/path/to/Inkling-2-Mini-pi-lora-F16.gguf`
#      (or on Windows: `start_apexswarm_windows.ps1 -Engine llamacpp -LoraPath ...\Inkling-2-Mini-pi-lora-F16.gguf`).

set -euo pipefail

source "${0:A:h}/ialocal_client_runtime.zsh"
PI_BIN="$(ialocal_client_binary pi "${NEXTLM_PI_BIN:-}")"
MODEL="${NEXTLM_PI_APEX_MODEL:-apex-swarm-auto}"
BASE_URL="${NEXTLM_APEX_URL:-http://127.0.0.1:18940/v1}"
API_KEY="${NEXTLM_APEX_API_KEY:-${OPENAI_API_KEY:-local}}"
PROVIDER="${NEXTLM_PI_APEX_PROVIDER:-apex}"
PI_CONFIG_DIR="${PI_CODING_AGENT_DIR:-$IALOCAL_CLIENT_RUNTIME/state/pi}"
export PI_CODING_AGENT_DIR="$PI_CONFIG_DIR"

CONCISE_MODE="${APEX_PI_CONCISE:-0}"
PI_ARGS=()
HAS_THINKING_ARG=0
for arg in "$@"; do
  if [[ "$arg" == "--concise" ]]; then
    CONCISE_MODE="1"
    continue
  fi
  if [[ "$arg" == "--thinking" || "$arg" == --thinking=* ]]; then
    HAS_THINKING_ARG=1
  fi
  PI_ARGS+=("$arg")
done

if [[ "${1:-}" == --version || "${1:-}" == --help ]]; then exec "$PI_BIN" "$@"; fi
if [[ -z "$PI_BIN" || ! -x "$PI_BIN" ]]; then
  print -u2 "pi not found. Install it with: npm i -g @earendil-works/pi-coding-agent"
  exit 127
fi
if ! curl -fsS -m 5 "${BASE_URL%/v1}/health" >/dev/null 2>&1; then
  print -u2 "ApexSwarm proxy no responde en $BASE_URL. Arranca el stack con: scripts/start_apexswarm_stack.sh"
  exit 4
fi

python3 - "$BASE_URL" "$API_KEY" "$MODEL" "$PROVIDER" "$PI_CONFIG_DIR" "$IALOCAL_CLIENT_REPO/scripts" <<'PY'
import json
import pathlib
import sys

base_url, api_key, model, provider, config_dir = sys.argv[1:6]
sys.path.insert(0, sys.argv[6])
from ialocal_client_metadata import model_metadata

path = pathlib.Path(config_dir).expanduser() / "models.json"
path.parent.mkdir(parents=True, exist_ok=True)
try:
    data = json.loads(path.read_text(encoding="utf-8"))
except (FileNotFoundError, json.JSONDecodeError):
    data = {}

entry = data.setdefault("providers", {}).setdefault(provider, {})
entry["baseUrl"] = base_url
entry["api"] = "openai-completions"
entry["apiKey"] = api_key or "local"
entry["compat"] = {
    "supportsDeveloperRole": False,
    "supportsReasoningEffort": True,
    "maxTokensField": "max_tokens",
    "requiresReasoningContentOnAssistantMessages": True,
}

models = entry.setdefault("models", [])
for mid in ("apex-swarm-auto", "apex-swarm-max", "apex-swarm-fast"):
    meta = model_metadata(base_url, mid)
    m_entry = next((m for m in models if isinstance(m, dict) and m.get("id") == mid), None)
    if m_entry is None:
        m_entry = {"id": mid}
        models.append(m_entry)
    m_entry.update(
        name=mid,
        contextWindow=meta["context"],
        maxTokens=meta["output"],
        input=["text", "image"],
        reasoning=True,
        thinkingLevelMap=meta["thinking_map"],
    )

path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"[pi] provider '{provider}' -> {base_url} (default={model})", file=sys.stderr)
PY

if [[ "$CONCISE_MODE" == "1" || "$CONCISE_MODE" == "true" ]]; then
  export APEX_CONCISE_TOOL_EFFORT="${APEX_CONCISE_TOOL_EFFORT:-none}"
  print -u2 "[pi] Concise mode enabled (effort=none). Pair with proxy APEX_CONCISE_TOOL_EFFORT=none or llama.cpp + Inkling-2-Mini-pi-lora-F16.gguf for -37% to -47% token savings."
  if [[ "$HAS_THINKING_ARG" == "0" ]]; then
    PI_ARGS=(--thinking off "${PI_ARGS[@]}")
  fi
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

if (( ${#PI_ARGS[@]} > 0 )); then
  exec "$PI_BIN" --model "$PROVIDER/$MODEL" "${PI_ARGS[@]}"
else
  exec "$PI_BIN" --model "$PROVIDER/$MODEL"
fi
