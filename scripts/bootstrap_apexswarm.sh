#!/usr/bin/env zsh
# Portable online bootstrapper for ApexSwarm Control with automatic RAM-tier selection:
#   - >= 32 GB RAM : thinkingmachines/Inkling-2-Mini (NVFP4+MXFP8 + native Vision, ~20.0 GB, 8L)
#   - 24..31 GB RAM: ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF (IQ3_S + mmproj-BF16, ~12.0 GB, Eco 4L)
#   - < 24 GB RAM  : ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF (Q2_K_XL + mmproj-BF16, ~10.4 GB, Eco 2L)
#
# Usage:
#   bootstrap_apexswarm.sh --check     # Prints JSON status of installed components + RAM profile
#   bootstrap_apexswarm.sh --install   # Downloads missing components with PROGRESS:<pct>:<msg>

set -euo pipefail

RUNTIME_ROOT="${0:A:h:h}"
DATA_DIR="${APEX_DATA_DIR:-$HOME/Library/Application Support/ApexSwarm}"
SPLASH_VER="1.7.3"
SPLASH_TAR="splash-${SPLASH_VER}-arm64-macos26.tar.gz"
SPLASH_URL="https://github.com/incoai/splash/releases/download/${SPLASH_VER}/${SPLASH_TAR}"
SPLASH_SHA_URL="${SPLASH_URL}.sha256"

DRAFT_REPO="incoai/Inkling-2-Mini-DFlash2"
GGUF_REPO="ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"
GGUF_MMPROJ="mmproj-Inkling-2-Mini-BF16.gguf"

mkdir -p "$DATA_DIR/runtime" "$DATA_DIR/models" "$DATA_DIR/logs" "$DATA_DIR/sessions"

# --- Automatic RAM detection (override with APEX_MEM_GB for testing) ---
detect_ram_gb() {
  if [[ -n "${APEX_MEM_GB:-}" ]]; then
    print -r -- "$APEX_MEM_GB"
    return 0
  fi
  local bytes
  bytes="$(sysctl -n hw.memsize 2>/dev/null || echo 34359738368)"
  awk -v b="$bytes" 'BEGIN { printf "%d", (b / 1073741824) + 0.5 }'
}

RAM_GB="$(detect_ram_gb)"
if (( RAM_GB >= 32 )); then
  MODEL_PROFILE="nvfp4"
  MODEL_REPO="thinkingmachines/Inkling-2-Mini"
  GGUF_FILE=""
  MODEL_LABEL="Modelo Inkling-2-Mini (NVFP4 + MXFP8 + Visión)"
  MODEL_SOURCE="Hugging Face · thinkingmachines/Inkling-2-Mini · ~20.0 GB (8L)"
  REQUIRED_DISK_GB="23"
  RECOMMENDED_ECO="false"
elif (( RAM_GB >= 24 )); then
  MODEL_PROFILE="gguf_gsq_iq3s"
  MODEL_REPO="$GGUF_REPO"
  GGUF_FILE="Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
  MODEL_LABEL="Modelo Inkling-2-Mini · Perfil 24 GB (GSQ-RCO IQ3_S + Visión · 99.2%)"
  MODEL_SOURCE="Hugging Face · ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF · ~12.0 GB (Modo Eco 4L)"
  REQUIRED_DISK_GB="15"
  RECOMMENDED_ECO="true"
else
  MODEL_PROFILE="gguf_gsq_q2"
  MODEL_REPO="$GGUF_REPO"
  GGUF_FILE="Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
  MODEL_LABEL="Modelo Inkling-2-Mini · Perfil 16 GB (GSQ-RCO Q2_K_XL + Visión · 98.0%)"
  MODEL_SOURCE="Hugging Face · ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF · ~10.4 GB (Modo Eco 2L)"
  REQUIRED_DISK_GB="13"
  RECOMMENDED_ECO="true"
fi

# --- Discovery helpers (reuses dev workspace or standard caches if already present) ---

find_splash_dir() {
  local cands=(
    "$DATA_DIR/runtime/splash-${SPLASH_VER}/splash-${SPLASH_VER}-arm64-macos26"
    "$RUNTIME_ROOT/runtime/splash-${SPLASH_VER}/splash-${SPLASH_VER}-arm64-macos26"
    "$HOME/next-lm_v1.0/runtime/splash-${SPLASH_VER}/splash-${SPLASH_VER}-arm64-macos26"
  )
  for d in "${cands[@]}"; do
    if [[ -x "$d/python/bin/python3" ]]; then
      print -r -- "$d"
      return 0
    fi
  done
  return 1
}

find_proxy_py() {
  local cands=(
    "$DATA_DIR/venv/bin/python"
    "$RUNTIME_ROOT/.venv/bin/python"
    "$HOME/next-lm_v1.0/.venv/bin/python"
  )
  for py in "${cands[@]}"; do
    if [[ -x "$py" ]] && "$py" -c "import fastapi, uvicorn, aiohttp" >/dev/null 2>&1; then
      print -r -- "$py"
      return 0
    fi
  done
  return 1
}

find_model_dir() {
  if [[ "$MODEL_PROFILE" == "nvfp4" ]]; then
    local cands=(
      "$DATA_DIR/models/inkling-2-mini-nvfp4"
      "$HOME/.cache/kapitsa/models/inkling-2-mini-nvfp4"
    )
    for d in "${cands[@]}"; do
      if [[ -f "$d/config.json" ]] && (ls "$d"/*.safetensors >/dev/null 2>&1); then
        print -r -- "$d"
        return 0
      fi
    done
    local hf_snap
    hf_snap="$(ls -d "$HOME"/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/* 2>/dev/null | tail -n 1 || true)"
    if [[ -n "$hf_snap" && -f "$hf_snap/config.json" ]]; then
      print -r -- "$hf_snap"
      return 0
    fi
    return 1
  else
    local gdir="$DATA_DIR/models/inkling-2-mini-${MODEL_PROFILE}"
    if [[ -f "$gdir/$GGUF_FILE" && -f "$gdir/$GGUF_MMPROJ" ]]; then
      print -r -- "$gdir/$GGUF_FILE"
      return 0
    fi
    return 1
  fi
}

find_draft_dir() {
  local cands=(
    "$DATA_DIR/models/inkling-2-mini-dflash2"
    "$HOME/Library/Application Support/Splash/models/unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL/draft"
  )
  for d in "${cands[@]}"; do
    if [[ -f "$d/model.safetensors" ]]; then
      print -r -- "$d"
      return 0
    fi
  done
  local hf_snap
  hf_snap="$(ls -d "$HOME"/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/* 2>/dev/null | tail -n 1 || true)"
  if [[ -n "$hf_snap" && -f "$hf_snap/model.safetensors" ]]; then
    print -r -- "$hf_snap"
    return 0
  fi
  return 1
}

free_disk_gb() {
  df -k "$DATA_DIR" | awk 'NR==2 {printf "%.1f", $4/1048576}'
}

json_escape() {
  print -rn -- "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

MODE="${1:---check}"

if [[ "$MODE" == "--check" ]]; then
  SPLASH_DIR="$(find_splash_dir || true)"
  PROXY_PY="$(find_proxy_py || true)"
  MODEL_DIR="$(find_model_dir || true)"
  DRAFT_DIR="$(find_draft_dir || true)"
  FREE_GB="$(free_disk_gb)"

  SPLASH_OK=false; [[ -n "$SPLASH_DIR" ]] && SPLASH_OK=true
  VENV_OK=false;   [[ -n "$PROXY_PY" ]] && VENV_OK=true
  MODEL_OK=false;  [[ -n "$MODEL_DIR" ]] && MODEL_OK=true
  DRAFT_OK=false;  [[ -n "$DRAFT_DIR" ]] && DRAFT_OK=true
  READY=false
  if [[ "$SPLASH_OK" == true && "$VENV_OK" == true && "$MODEL_OK" == true && "$DRAFT_OK" == true ]]; then
    READY=true
  fi

  printf '{"ready":%s,"splash_ok":%s,"venv_ok":%s,"model_ok":%s,"draft_ok":%s,"free_gb":%s,"ram_gb":%s,"required_disk_gb":%s,"recommended_eco":%s,"model_profile":"%s","model_label":"%s","model_source":"%s","splash_dir":"%s","proxy_py":"%s","model_dir":"%s","draft_dir":"%s","data_dir":"%s"}\n' \
    "$READY" "$SPLASH_OK" "$VENV_OK" "$MODEL_OK" "$DRAFT_OK" "$FREE_GB" \
    "$RAM_GB" "$REQUIRED_DISK_GB" "$RECOMMENDED_ECO" \
    "$(json_escape "$MODEL_PROFILE")" "$(json_escape "$MODEL_LABEL")" "$(json_escape "$MODEL_SOURCE")" \
    "$(json_escape "$SPLASH_DIR")" "$(json_escape "$PROXY_PY")" \
    "$(json_escape "$MODEL_DIR")" "$(json_escape "$DRAFT_DIR")" \
    "$(json_escape "$DATA_DIR")"
  exit 0
fi

if [[ "$MODE" != "--install" ]]; then
  print -u2 "Usage: $0 [--check|--install]"
  exit 2
fi

emit_progress() {
  print -r -- "PROGRESS:$1:$2"
}

emit_progress 2 "Detectado Mac con ${RAM_GB} GB RAM · perfil ${MODEL_PROFILE}..."

# 1. Splash 1.7.3 (~103 MB, includes Python 3.13 + huggingface_hub)
SPLASH_DIR="$(find_splash_dir || true)"
if [[ -z "$SPLASH_DIR" ]]; then
  emit_progress 5 "Descargando motor Splash ${SPLASH_VER} (103 MB) desde GitHub..."
  TARGET_SPLASH_ROOT="$DATA_DIR/runtime/splash-${SPLASH_VER}"
  mkdir -p "$TARGET_SPLASH_ROOT"
  curl -fL --retry 3 -C - -o "$TARGET_SPLASH_ROOT/$SPLASH_TAR" "$SPLASH_URL"
  curl -fL --retry 3 -o "$TARGET_SPLASH_ROOT/${SPLASH_TAR}.sha256" "$SPLASH_SHA_URL"
  emit_progress 15 "Verificando firma SHA256 de Splash ${SPLASH_VER}..."
  EXPECTED_SHA="$(awk '{print $1}' "$TARGET_SPLASH_ROOT/${SPLASH_TAR}.sha256")"
  ACTUAL_SHA="$(shasum -a 256 "$TARGET_SPLASH_ROOT/$SPLASH_TAR" | awk '{print $1}')"
  if [[ "$EXPECTED_SHA" != "$ACTUAL_SHA" ]]; then
    rm -f "$TARGET_SPLASH_ROOT/$SPLASH_TAR"
    print -u2 "Error: SHA256 de Splash no coincide ($ACTUAL_SHA != $EXPECTED_SHA)"
    exit 1
  fi
  emit_progress 18 "Extrayendo Splash ${SPLASH_VER}..."
  tar -xzf "$TARGET_SPLASH_ROOT/$SPLASH_TAR" -C "$TARGET_SPLASH_ROOT"
  rm -f "$TARGET_SPLASH_ROOT/$SPLASH_TAR"
  SPLASH_DIR="$TARGET_SPLASH_ROOT/splash-${SPLASH_VER}-arm64-macos26"
else
  emit_progress 20 "Splash ${SPLASH_VER} ya disponible."
fi

SPLASH_PY="$SPLASH_DIR/python/bin/python3"

# 2. Lightweight proxy venv (~15 MB: fastapi, uvicorn, aiohttp) built from Splash's embedded Python!
PROXY_PY="$(find_proxy_py || true)"
if [[ -z "$PROXY_PY" ]]; then
  emit_progress 22 "Creando entorno Python del proxy ApexSwarm..."
  "$SPLASH_PY" -m venv --system-site-packages "$DATA_DIR/venv"
  emit_progress 26 "Instalando dependencias ligeras del proxy (fastapi, uvicorn, aiohttp)..."
  "$DATA_DIR/venv/bin/pip" install --quiet --disable-pip-version-check --upgrade fastapi uvicorn aiohttp
  PROXY_PY="$DATA_DIR/venv/bin/python"
else
  emit_progress 32 "Entorno Python del proxy ya disponible."
fi

# 3. Model selected automatically for this Mac's unified memory
MODEL_DIR="$(find_model_dir || true)"
if [[ -z "$MODEL_DIR" ]]; then
  if [[ "$MODEL_PROFILE" == "nvfp4" ]]; then
    emit_progress 35 "Descargando Inkling-2-Mini NVFP4 + Visión (~20.0 GB, resumible)..."
    TARGET_MODEL="$DATA_DIR/models/inkling-2-mini-nvfp4"
    mkdir -p "$TARGET_MODEL"
    "$SPLASH_PY" -u - "$MODEL_REPO" "$TARGET_MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
print(f"[download] Fetching {repo} -> {dest}", flush=True)
snapshot_download(repo_id=repo, local_dir=dest, max_workers=4)
print(f"[download] Completed {repo}", flush=True)
PY
    MODEL_DIR="$TARGET_MODEL"
  else
    emit_progress 35 "Descargando ${MODEL_LABEL} (resumible)..."
    TARGET_MODEL="$DATA_DIR/models/inkling-2-mini-${MODEL_PROFILE}"
    mkdir -p "$TARGET_MODEL"
    "$SPLASH_PY" -u - "$GGUF_REPO" "$GGUF_FILE" "$GGUF_MMPROJ" "$TARGET_MODEL" <<'PY'
import sys
from huggingface_hub import hf_hub_download
repo, gguf, mmproj, dest = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
for fn in (gguf, mmproj):
    print(f"[download] Fetching {repo}/{fn} -> {dest}", flush=True)
    hf_hub_download(repo_id=repo, filename=fn, local_dir=dest)
print(f"[download] Completed GGUF profile ({gguf} + {mmproj})", flush=True)
PY
    MODEL_DIR="$TARGET_MODEL/$GGUF_FILE"
  fi
else
  emit_progress 82 "${MODEL_LABEL} ya disponible."
fi

# 4. Speculative Drafter: incoai/Inkling-2-Mini-DFlash2 (~944 MB)
DRAFT_DIR="$(find_draft_dir || true)"
if [[ -z "$DRAFT_DIR" ]]; then
  emit_progress 85 "Descargando acelerador especulativo DFlash2 (~944 MB)..."
  TARGET_DRAFT="$DATA_DIR/models/inkling-2-mini-dflash2"
  mkdir -p "$TARGET_DRAFT"
  "$SPLASH_PY" -u - "$DRAFT_REPO" "$TARGET_DRAFT" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
print(f"[download] Fetching {repo} -> {dest}", flush=True)
snapshot_download(repo_id=repo, local_dir=dest, max_workers=4)
print(f"[download] Completed {repo}", flush=True)
PY
  DRAFT_DIR="$TARGET_DRAFT"
else
  emit_progress 96 "Drafter DFlash2 ya disponible."
fi

emit_progress 100 "Instalación completada (${RAM_GB} GB RAM · perfil ${MODEL_PROFILE})."
