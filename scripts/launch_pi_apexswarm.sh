#!/usr/bin/env zsh
# Launch the `pi` coding agent against ApexSwarm (`inkling_lab.apex_server`).

set -euo pipefail

source "${0:A:h}/ialocal_client_runtime.zsh"
PI_BIN="$(ialocal_client_binary pi "${NEXTLM_PI_BIN:-}")"
MODEL="${NEXTLM_PI_APEX_MODEL:-apex-swarm-auto}"
BASE_URL="${NEXTLM_APEX_URL:-http://127.0.0.1:18940/v1}"
API_KEY="${NEXTLM_APEX_API_KEY:-${OPENAI_API_KEY:-local}}"
PROVIDER="${NEXTLM_PI_APEX_PROVIDER:-apex}"
PI_CONFIG_DIR="${PI_CODING_AGENT_DIR:-$IALOCAL_CLIENT_RUNTIME/state/pi}"
export PI_CODING_AGENT_DIR="$PI_CONFIG_DIR"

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

exec "$PI_BIN" --model "$PROVIDER/$MODEL" "$@"
