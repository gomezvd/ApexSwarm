#!/usr/bin/env zsh
# Launch OpenCode 2 connected to ApexSwarm (`inkling_lab.apex_server`) as its native OpenAI model.
#
# Registers 3 virtual models under provider `apex`:
#   - apex/apex-swarm-auto (main model: adaptive Tier 0 Fast / Tier 1 Tool-Swarm / Tier 2 Apex-Deep)
#   - apex/apex-swarm-max  (always deep multi-lane ApexSwarm)
#   - apex/apex-swarm-fast (assigned to agents.title & fast tasks: 1-lane speculative passthrough)

set -euo pipefail

SCRIPT_DIR="${0:A:h}"
source "$SCRIPT_DIR/ialocal_client_runtime.zsh"
OPENCODE_BIN="$(ialocal_client_binary opencode2 "${NEXTLM_OPENCODE_BIN:-}" || ialocal_client_binary opencode "${NEXTLM_OPENCODE_BIN:-}" || true)"
MODEL="${NEXTLM_OPENCODE_APEX_MODEL:-apex/apex-swarm-auto}"
TITLE_MODEL="${NEXTLM_OPENCODE_APEX_TITLE_MODEL:-apex/apex-swarm-fast}"
BASE_URL="${NEXTLM_APEX_URL:-http://127.0.0.1:18940/v1}"
API_KEY="${NEXTLM_APEX_API_KEY:-${OPENAI_API_KEY:-local}}"

if [[ ! -x "$OPENCODE_BIN" ]]; then
  print -u2 "OpenCode 2 not found: $OPENCODE_BIN"
  exit 127
fi
if [[ "${1:-}" == --version || "${1:-}" == --help ]]; then exec "$OPENCODE_BIN" "$@"; fi

if ! curl -fsS -m 5 "${BASE_URL%/v1}/health" >/dev/null 2>&1; then
  print -u2 "ApexSwarm proxy no responde en $BASE_URL. Arranca el stack con: scripts/start_apexswarm_stack.sh"
  exit 4
fi

export OPENAI_BASE_URL="$BASE_URL"
export OPENAI_API_KEY="$API_KEY"
export XDG_DATA_HOME="$IALOCAL_CLIENT_RUNTIME/state/opencode2/data"
export XDG_CONFIG_HOME="$IALOCAL_CLIENT_RUNTIME/state/opencode2/config"
export XDG_CACHE_HOME="$IALOCAL_CLIENT_RUNTIME/state/opencode2/cache"
export XDG_STATE_HOME="$IALOCAL_CLIENT_RUNTIME/state/opencode2/state"
export OPENCODE_CONFIG="${NEXTLM_OPENCODE_CONFIG:-$XDG_CONFIG_HOME/opencode/opencode.json}"

python3 - "$BASE_URL" "$API_KEY" "$MODEL" "$TITLE_MODEL" "$OPENCODE_CONFIG" "$SCRIPT_DIR" <<'PY'
import json
import pathlib
import sys

base_url, api_key, model, title_model, config_file = sys.argv[1:6]
sys.path.insert(0, sys.argv[6])
from ialocal_client_metadata import model_metadata

provider, sep, model_id = model.partition("/")
if not sep or not provider or not model_id:
    raise SystemExit("ApexSwarm: OpenCode necesita modelo proveedor/identificador (ej. apex/apex-swarm-auto).")

config_path = pathlib.Path(config_file).expanduser()
config_path.parent.mkdir(parents=True, exist_ok=True)
try:
    data = json.loads(config_path.read_text(encoding="utf-8"))
except FileNotFoundError:
    data = {"$schema": "https://opencode.ai/config.json"}

providers = data.setdefault("providers", {})
entry = providers.setdefault(provider, {})
entry["name"] = "ApexSwarm (Inkling-2-Mini)"
entry["package"] = "@opencode/ai/providers/openai-compatible"
options = entry.setdefault("settings", {})
options["baseURL"] = base_url
options["apiKey"] = api_key or "local"
options["timeout"] = False
options["headerTimeout"] = 3600000
options["chunkTimeout"] = 3600000

models = entry.setdefault("models", {})
for mid in ("apex-swarm-auto", "apex-swarm-max", "apex-swarm-fast"):
    meta = model_metadata(base_url, mid)
    m_entry = models.setdefault(mid, {})
    m_entry["name"] = mid
    m_entry.update(
        modelID=mid,
        capabilities={"tools": True, "input": ["text", "image"], "output": ["text"]},
        limit={"context": meta["context"], "output": meta["output"]},
        compatibility={"reasoningField": "reasoning_content"},
    )
    m_entry["variants"] = [
        {"id": e, "body": {"reasoning_effort": e}}
        for e in meta["efforts"]
        if e not in {"off", "on", "none"}
    ]

data.setdefault("agents", {}).setdefault("title", {})["model"] = title_model
data["model"] = model
data.setdefault("share", "disabled")
repo_root = str(pathlib.Path(sys.argv[6]).resolve().parent)
mcp_cfg = data.setdefault("mcp", {})
mcp_cfg["apexswarm"] = {
    "type": "local",
    "command": [sys.executable, "-m", "inkling_lab.mcp_server"],
    "environment": {
        "PYTHONPATH": repo_root,
        "APEX_PROXY_URL": base_url[:-3] if base_url.endswith("/v1") else base_url,
    },
    "enabled": True,
}
config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"[opencode2] provider '{provider}' -> {base_url} (main={model}, title={title_model})", file=sys.stderr)
PY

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

if (( $# == 0 )); then exec "$OPENCODE_BIN" --standalone; fi
if [[ "$1" == run ]]; then shift; exec "$OPENCODE_BIN" run --standalone --model "$MODEL" "$@"; fi
exec "$OPENCODE_BIN" "$@"
