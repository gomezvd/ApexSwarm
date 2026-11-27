# Shared runtime discovery for IALocal's terminal clients (source from zsh).
IALOCAL_CLIENT_REPO="${${(%):-%N}:A:h:h}"
if [[ -n "${NEXTLM_CLIENT_RUNTIME:-}" ]]; then
  IALOCAL_CLIENT_RUNTIME="$NEXTLM_CLIENT_RUNTIME"
elif [[ -d "$IALOCAL_CLIENT_REPO/.runtime/ialocal-clients" ]]; then
  IALOCAL_CLIENT_RUNTIME="$IALOCAL_CLIENT_REPO/.runtime/ialocal-clients"
elif [[ -d "$HOME/next-lm_v1.0/.runtime/ialocal-clients" ]]; then
  IALOCAL_CLIENT_RUNTIME="$HOME/next-lm_v1.0/.runtime/ialocal-clients"
else
  IALOCAL_CLIENT_RUNTIME="$HOME/Library/Application Support/ApexSwarm/clients"
  mkdir -p "$IALOCAL_CLIENT_RUNTIME/state" 2>/dev/null || true
fi
export PATH="$IALOCAL_CLIENT_RUNTIME/bin:$IALOCAL_CLIENT_RUNTIME/opencode2/bin:$IALOCAL_CLIENT_RUNTIME/node/bin:$IALOCAL_CLIENT_REPO/.venv/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

ialocal_client_model() {
  local fields
  fields="$(python3 "$IALOCAL_CLIENT_REPO/scripts/ialocal_client_metadata.py" "$1" "$2" --fields)" || return 69
  IFS=$'\t' read -r IALOCAL_MODEL_CONTEXT IALOCAL_MODEL_OUTPUT IALOCAL_MODEL_VISION IALOCAL_MODEL_EFFORT <<< "$fields"
}

ialocal_client_binary() {
  local name="$1" override="${2:-}" candidate
  if [[ -n "$override" ]]; then
    if [[ -x "$override" ]]; then print -r -- "$override"; return 0; fi
    print -u2 "El ejecutable configurado no existe: $override"
    return 127
  fi
  for candidate in "$IALOCAL_CLIENT_RUNTIME/opencode2/bin/$name" "$IALOCAL_CLIENT_RUNTIME/bin/$name" \
      "$HOME/.local/bin/$name" "$HOME/.opencode/bin/$name" "$HOME/.minimax-code/bin/$name" \
      "$HOME"/.nvm/versions/node/*/bin/"$name"(N); do
    if [[ -x "$candidate" ]]; then print -r -- "$candidate"; return 0; fi
  done
  if [[ "$name" == codex ]]; then
    for candidate in "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex" \
        "/Applications/Codex.app/Contents/Resources/codex"; do
      if [[ -x "$candidate" ]]; then print -r -- "$candidate"; return 0; fi
    done
  fi
  candidate="$(command -v "$name" 2>/dev/null || true)"
  if [[ -n "$candidate" && -x "$candidate" ]]; then print -r -- "$candidate"; return 0; fi
  print -u2 "No se encuentra $name. Runtime de IALocal: $IALOCAL_CLIENT_RUNTIME"
  return 127
}
