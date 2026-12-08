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
SPLASH_VER="1.7.8"
SPLASH_TAR="splash-${SPLASH_VER}-arm64-macos26.tar.gz"
SPLASH_URL="https://github.com/incoai/splash/releases/download/${SPLASH_VER}/${SPLASH_TAR}"
SPLASH_SHA_URL="${SPLASH_URL}.sha256"

DRAFT_REPO="incoai/Inkling-2-Mini-DFlash2"
GGUF_REPO="ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"
GGUF_MMPROJ="mmproj-Inkling-2-Mini-BF16.gguf"

EXL3_REPO="grant-ai/Inkling-2-Mini-EXL3"
EXL3_REV="4817f55213852ac0d34f18c6d289dec8ddef07d2"
TF_PR_REPO="https://github.com/grantoverton/TensorFold-pr.git"
TF_PR_BRANCH="inkling2-exl3"
ZIG_VER="0.17.0"
ZIG_TAR="zig-aarch64-macos-${ZIG_VER}.tar.xz"
ZIG_URL="https://ziglang.org/download/${ZIG_VER}/${ZIG_TAR}"
ZIG_SHA256="b607e9b9234790a008116ae5bdb71c6243b84b9fb42a53a9e70fde41c06c536a"

MODE="--check"
REQUESTED_PROFILE="${APEX_MODEL_PROFILE:-auto}"
while (( $# > 0 )); do
  case "$1" in
    --check|--install)
      MODE="$1"
      shift
      ;;
    --profile)
      REQUESTED_PROFILE="${2:-auto}"
      shift 2
      ;;
    --profile=*)
      REQUESTED_PROFILE="${1#*=}"
      shift
      ;;
    *)
      print -u2 "Usage: $0 [--check|--install] [--profile auto|48gb_v52|128gb_maxiq|128gb_turbo|128gb_council|exl3|nvfp4|gguf_gsq_iq3s|gguf_gsq_q2]"
      exit 2
      ;;
  esac
done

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
ENGINE_PROFILE="splash"
INSTALL_QWEN27_SPEC="0"
QWEN27_REPO="mlx-community/Qwen3.8-27B-4bit"
QWEN27_DRAFT_REPO="z-lab/Qwen3.8-27B-DFlash2"
case "${REQUESTED_PROFILE:l}" in
  48gb_v52|eco48)
    MODEL_PROFILE="48gb_v52"
    ENGINE_PROFILE="splash"
    MODEL_REPO="thinkingmachines/Inkling-2-Mini"
    GGUF_FILE=""
    INSTALL_QWEN27_SPEC="1"
    MODEL_LABEL="ApexSwarm v5.2 · 48 GB Eco-VRAM (Inkling NVFP4 + Qwen3.8-27B ANE)"
    MODEL_SOURCE="Hugging Face · thinkingmachines/Inkling-2-Mini + mlx-community/Qwen3.8-27B-4bit (~36 GB disco · <1 GiB reposo)"
    REQUIRED_DISK_GB="40"
    RECOMMENDED_ECO="true"
    ;;
  128gb_turbo)
    MODEL_PROFILE="128gb_turbo"
    ENGINE_PROFILE="tensorfold"
    MODEL_REPO="$EXL3_REPO"
    GGUF_FILE=""
    INSTALL_QWEN27_SPEC="1"
    MODEL_LABEL="ApexSwarm v5.2 · 128 GB Turbo M5-NAX (EXL3 2.50bpw + Qwen3.8-27B)"
    MODEL_SOURCE="Hugging Face · grant-ai/Inkling-2-Mini-EXL3 + mlx-community/Qwen3.8-27B-4bit (~28 GB disco)"
    REQUIRED_DISK_GB="32"
    RECOMMENDED_ECO="false"
    ;;
  128gb_maxiq|128gb_council)
    MODEL_PROFILE="${REQUESTED_PROFILE:l}"
    ENGINE_PROFILE="splash"
    MODEL_REPO="thinkingmachines/Inkling-2-Mini"
    GGUF_FILE=""
    INSTALL_QWEN27_SPEC="1"
    MODEL_LABEL="ApexSwarm v5.2 · 128 GB Max-IQ / Council (Inkling 8L + Qwen3.8 Specialist)"
    MODEL_SOURCE="Hugging Face · thinkingmachines/Inkling-2-Mini + mlx-community/Qwen3.8-27B-4bit (+ Flash-Next 125B opcional)"
    REQUIRED_DISK_GB="42"
    RECOMMENDED_ECO="false"
    ;;
  exl3|tensorfold|exl3_2.50bpw)
    MODEL_PROFILE="exl3"
    ENGINE_PROFILE="tensorfold"
    MODEL_REPO="$EXL3_REPO"
    GGUF_FILE=""
    MODEL_LABEL="Inkling-2-Mini EXL3 2.50bpw + DFlash2 + Visión (TensorFold PR5610)"
    MODEL_SOURCE="Hugging Face · grant-ai/Inkling-2-Mini-EXL3 · ~9.6 GB (Baja VRAM · 8L rápido)"
    REQUIRED_DISK_GB="12"
    if (( RAM_GB < 24 )); then
      RECOMMENDED_ECO="true"
    else
      RECOMMENDED_ECO="false"
    fi
    ;;
  nvfp4)
    MODEL_PROFILE="nvfp4"
    MODEL_REPO="thinkingmachines/Inkling-2-Mini"
    GGUF_FILE=""
    MODEL_LABEL="Modelo Inkling-2-Mini (NVFP4 + MXFP8 + Visión)"
    MODEL_SOURCE="Hugging Face · thinkingmachines/Inkling-2-Mini · ~20.0 GB (8L)"
    REQUIRED_DISK_GB="23"
    RECOMMENDED_ECO="false"
    ;;
  gguf_gsq_iq3s)
    MODEL_PROFILE="gguf_gsq_iq3s"
    MODEL_REPO="$GGUF_REPO"
    GGUF_FILE="Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
    MODEL_LABEL="Modelo Inkling-2-Mini · Perfil 24 GB (GSQ-RCO IQ3_S + Visión · 99.2%)"
    MODEL_SOURCE="Hugging Face · ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF · ~12.0 GB (Modo Eco 4L)"
    REQUIRED_DISK_GB="15"
    RECOMMENDED_ECO="true"
    ;;
  gguf_gsq_q2)
    MODEL_PROFILE="gguf_gsq_q2"
    MODEL_REPO="$GGUF_REPO"
    GGUF_FILE="Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf"
    MODEL_LABEL="Modelo Inkling-2-Mini · Perfil 16 GB (GSQ-RCO Q2_K_XL + Visión · 98.0%)"
    MODEL_SOURCE="Hugging Face · ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF · ~10.4 GB (Modo Eco 2L)"
    REQUIRED_DISK_GB="13"
    RECOMMENDED_ECO="true"
    ;;
  auto|"")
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
    ;;
  *)
    print -u2 "Error: perfil desconocido '$REQUESTED_PROFILE' (usa auto, 48gb_v52, 128gb_maxiq, 128gb_turbo, 128gb_council, exl3, nvfp4, gguf_gsq_iq3s o gguf_gsq_q2)"
    exit 2
    ;;
esac

# --- Discovery helpers (reuses dev workspace or standard caches if already present) ---

find_splash_dir() {
  local ver
  for ver in "${SPLASH_VER}" "1.7.7" "1.7.3"; do
    local cands=(
      "$DATA_DIR/runtime/splash-${ver}/splash-${ver}-arm64-macos26"
      "$RUNTIME_ROOT/runtime/splash-${ver}/splash-${ver}-arm64-macos26"
      "$HOME/next-lm_v1.0/runtime/splash-${ver}/splash-${ver}-arm64-macos26"
    )
    for d in "${cands[@]}"; do
      if [[ -x "$d/python/bin/python3" ]]; then
        print -r -- "$d"
        return 0
      fi
    done
  done
  return 1
}

find_tensorfold_bin() {
  local cands=(
    "${APEX_TENSORFOLD_BIN:-}"
    "$DATA_DIR/runtime/tensorfold-inkling2-exl3/bin/tensorfold-native"
    "$RUNTIME_ROOT/runtime/tensorfold-inkling2-exl3/bin/tensorfold-native"
    "$RUNTIME_ROOT/.runtime/tensorfold-inkling2-exl3/zig-out/native/bin/tensorfold-native"
    "$HOME/next-lm_v1.0/.runtime/tensorfold-inkling2-exl3/zig-out/native/bin/tensorfold-native"
  )
  for b in "${cands[@]}"; do
    if [[ -n "$b" && -x "$b" ]]; then
      print -r -- "$b"
      return 0
    fi
  done
  return 1
}

find_exl3_model_dir() {
  local cands=(
    "${APEX_EXL3_MODEL_DIR:-}"
    "$DATA_DIR/models/inkling-2-mini-exl3"
    "$RUNTIME_ROOT/models/Inkling-2-Mini-EXL3"
    "$HOME/next-lm_v1.0/models/Inkling-2-Mini-EXL3"
  )
  for d in "${cands[@]}"; do
    if [[ -n "$d" && -f "$d/config.json" && -f "$d/exl3-layer-00.safetensors" ]]; then
      print -r -- "$d"
      return 0
    fi
  done
  local -a hf_snaps=("$HOME"/.cache/huggingface/hub/models--grant-ai--Inkling-2-Mini-EXL3/snapshots/*(N))
  local hf_snap="${hf_snaps[-1]:-}"
  if [[ -n "$hf_snap" && -f "$hf_snap/config.json" && -f "$hf_snap/exl3-layer-00.safetensors" ]]; then
    print -r -- "$hf_snap"
    return 0
  fi
  return 1
}

find_bootstrap_py() {
  local sp
  sp="$(find_splash_dir || true)"
  if [[ -n "$sp" && -x "$sp/python/bin/python3" ]]; then
    print -r -- "$sp/python/bin/python3"
    return 0
  fi
  local cands=(
    "$DATA_DIR/venv/bin/python"
    "$RUNTIME_ROOT/.venv/bin/python"
    "$HOME/next-lm_v1.0/.venv/bin/python"
    "/opt/homebrew/bin/python3"
    "/usr/local/bin/python3"
    "$(command -v python3 2>/dev/null || true)"
  )
  for py in "${cands[@]}"; do
    if [[ -n "$py" && -x "$py" ]] && "$py" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
      print -r -- "$py"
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

is_exl3_profile() {
  [[ "$MODEL_PROFILE" == "exl3" || "$MODEL_PROFILE" == "128gb_turbo" || "$ENGINE_PROFILE" == "tensorfold" ]]
}

is_nvfp4_profile() {
  [[ "$MODEL_PROFILE" == "nvfp4" || "$MODEL_PROFILE" == "48gb_v52" || "$MODEL_PROFILE" == "128gb_maxiq" || "$MODEL_PROFILE" == "128gb_council" ]]
}

find_qwen27_dir() {
  local cands=(
    "$DATA_DIR/models/qwen38-27b-4bit"
    "$RUNTIME_ROOT/models/Qwen3.8-27B-4bit"
    "$HOME/next-lm_v1.0/models/Qwen3.8-27B-4bit"
    "$HOME/next-lm_v1.0/output/mtplx/models/Qwen3.8-27B-Q4G64-NextLM"
    "$HOME/Library/Application Support/Splash/models/mlx-community/Qwen3.8-27B-4bit"
  )
  for d in "${cands[@]}"; do
    if [[ -d "$d" && -f "$d/config.json" ]]; then
      print -r -- "$d"
      return 0
    fi
  done
  local -a hf_snaps=("$HOME"/.cache/huggingface/hub/models--mlx-community--Qwen3.8-27B-4bit/snapshots/*(N))
  local hf_snap="${hf_snaps[-1]:-}"
  if [[ -n "$hf_snap" && -f "$hf_snap/config.json" ]]; then
    print -r -- "$hf_snap"
    return 0
  fi
  return 1
}

find_model_dir() {
  if is_exl3_profile; then
    find_exl3_model_dir
    return $?
  elif is_nvfp4_profile; then
    local cands=(
      "$DATA_DIR/models/inkling-2-mini-nvfp4"
      "$HOME/.cache/kapitsa/models/inkling-2-mini-nvfp4"
      "$RUNTIME_ROOT/models/Inkling-2-Mini"
      "$HOME/next-lm_v1.0/models/Inkling-2-Mini"
    )
    for d in "${cands[@]}"; do
      local -a sf_files=("$d"/*.safetensors(N))
      if [[ -f "$d/config.json" ]] && (( ${#sf_files[@]} > 0 )); then
        print -r -- "$d"
        return 0
      fi
    done
    local -a hf_snaps=("$HOME"/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*(N))
    local hf_snap="${hf_snaps[-1]:-}"
    if [[ -n "$hf_snap" && -f "$hf_snap/config.json" ]]; then
      print -r -- "$hf_snap"
      return 0
    fi
    return 1
  else
    [[ -n "$GGUF_FILE" ]] || return 1
    local gdir="$DATA_DIR/models/inkling-2-mini-${MODEL_PROFILE}"
    if [[ -f "$gdir/$GGUF_FILE" && -f "$gdir/$GGUF_MMPROJ" ]]; then
      print -r -- "$gdir/$GGUF_FILE"
      return 0
    fi
    return 1
  fi
}

find_draft_dir() {
  if is_exl3_profile; then
    local exl_dir
    exl_dir="$(find_exl3_model_dir || true)"
    if [[ -n "$exl_dir" && -f "$exl_dir/dflash2/model.safetensors" ]]; then
      print -r -- "$exl_dir/dflash2"
      return 0
    fi
    return 1
  fi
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
  local -a hf_snaps=("$HOME"/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/*(N))
  local hf_snap="${hf_snaps[-1]:-}"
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

if [[ "$MODE" == "--check" ]]; then
  SPLASH_DIR="$(find_splash_dir || true)"
  TENSORFOLD_BIN="$(find_tensorfold_bin || true)"
  EXL3_MODEL_DIR="$(find_exl3_model_dir || true)"
  PROXY_PY="$(find_proxy_py || true)"
  MODEL_DIR="$(find_model_dir || true)"
  DRAFT_DIR="$(find_draft_dir || true)"
  SPEC_DIR="$(find_qwen27_dir || true)"
  FREE_GB="$(free_disk_gb)"

  SPLASH_OK=false;     [[ -n "$SPLASH_DIR" ]] && SPLASH_OK=true
  TENSORFOLD_OK=false; [[ -n "$TENSORFOLD_BIN" ]] && TENSORFOLD_OK=true
  EXL3_MODEL_OK=false; [[ -n "$EXL3_MODEL_DIR" ]] && EXL3_MODEL_OK=true
  VENV_OK=false;       [[ -n "$PROXY_PY" ]] && VENV_OK=true
  MODEL_OK=false;      [[ -n "$MODEL_DIR" ]] && MODEL_OK=true
  DRAFT_OK=false;      [[ -n "$DRAFT_DIR" ]] && DRAFT_OK=true
  SPEC_OK=false;       [[ -n "$SPEC_DIR" ]] && SPEC_OK=true
  if [[ "$ENGINE_PROFILE" == "tensorfold" ]]; then
    ENGINE_OK="$TENSORFOLD_OK"
  else
    ENGINE_OK="$SPLASH_OK"
  fi
  READY=false
  if [[ "$ENGINE_OK" == true && "$VENV_OK" == true && "$MODEL_OK" == true && "$DRAFT_OK" == true ]]; then
    if [[ "$INSTALL_QWEN27_SPEC" != "1" || "$SPEC_OK" == true ]]; then
      READY=true
    fi
  fi

  printf '{"ready":%s,"splash_ok":%s,"engine_ok":%s,"tensorfold_ok":%s,"exl3_model_ok":%s,"venv_ok":%s,"model_ok":%s,"draft_ok":%s,"specialist_ok":%s,"free_gb":%s,"ram_gb":%s,"required_disk_gb":%s,"recommended_eco":%s,"engine_profile":"%s","model_profile":"%s","model_label":"%s","model_source":"%s","splash_dir":"%s","tensorfold_bin":"%s","exl3_model_dir":"%s","proxy_py":"%s","model_dir":"%s","draft_dir":"%s","specialist_dir":"%s","data_dir":"%s"}\n' \
    "$READY" "$SPLASH_OK" "$ENGINE_OK" "$TENSORFOLD_OK" "$EXL3_MODEL_OK" "$VENV_OK" "$MODEL_OK" "$DRAFT_OK" "$SPEC_OK" "$FREE_GB" \
    "$RAM_GB" "$REQUIRED_DISK_GB" "$RECOMMENDED_ECO" \
    "$(json_escape "$ENGINE_PROFILE")" "$(json_escape "$MODEL_PROFILE")" "$(json_escape "$MODEL_LABEL")" "$(json_escape "$MODEL_SOURCE")" \
    "$(json_escape "$SPLASH_DIR")" "$(json_escape "$TENSORFOLD_BIN")" "$(json_escape "$EXL3_MODEL_DIR")" "$(json_escape "$PROXY_PY")" \
    "$(json_escape "$MODEL_DIR")" "$(json_escape "$DRAFT_DIR")" "$(json_escape "$SPEC_DIR")" \
    "$(json_escape "$DATA_DIR")"
  exit 0
fi

emit_progress() {
  print -r -- "PROGRESS:$1:$2"
}

emit_progress 2 "Detectado Mac con ${RAM_GB} GB RAM · perfil ${MODEL_PROFILE} (${ENGINE_PROFILE})..."

if is_exl3_profile; then
  # 1. TensorFold PR5610 (inkling2-exl3 native Metal 4 NAX / Metal 3 engine)
  TENSORFOLD_BIN="$(find_tensorfold_bin || true)"
  TARGET_TF_DIR="$DATA_DIR/runtime/tensorfold-inkling2-exl3"
  TARGET_TF_BIN="$TARGET_TF_DIR/bin/tensorfold-native"
  if [[ -n "$TENSORFOLD_BIN" ]]; then
    if [[ "$TENSORFOLD_BIN" != "$TARGET_TF_BIN" && ! -x "$TARGET_TF_BIN" ]]; then
      mkdir -p "$TARGET_TF_DIR/bin"
      cp "$TENSORFOLD_BIN" "$TARGET_TF_BIN"
      chmod +x "$TARGET_TF_BIN"
    fi
    emit_progress 25 "Motor TensorFold PR5610 (inkling2-exl3) ya disponible."
  elif [[ -n "${APEX_TENSORFOLD_URL:-}" ]]; then
    emit_progress 8 "Descargando binario precompilado TensorFold PR5610..."
    mkdir -p "$TARGET_TF_DIR/bin"
    TF_TAR="$TARGET_TF_DIR/tensorfold-inkling2-exl3.tar.gz"
    curl -fL --retry 3 -C - -o "$TF_TAR" "$APEX_TENSORFOLD_URL"
    if [[ -n "${APEX_TENSORFOLD_SHA256:-}" ]]; then
      ACTUAL_SHA="$(shasum -a 256 "$TF_TAR" | awk '{print $1}')"
      if [[ "$ACTUAL_SHA" != "$APEX_TENSORFOLD_SHA256" ]]; then
        rm -f "$TF_TAR"
        print -u2 "Error: SHA256 de TensorFold no coincide ($ACTUAL_SHA != $APEX_TENSORFOLD_SHA256)"
        exit 1
      fi
    fi
    tar -xzf "$TF_TAR" -C "$TARGET_TF_DIR"
    rm -f "$TF_TAR"
    FOUND_BIN="$(find "$TARGET_TF_DIR" -name "tensorfold-native" -type f | head -n 1 || true)"
    if [[ -n "$FOUND_BIN" && "$FOUND_BIN" != "$TARGET_TF_BIN" ]]; then
      mv "$FOUND_BIN" "$TARGET_TF_BIN"
    fi
    chmod +x "$TARGET_TF_BIN"
    TENSORFOLD_BIN="$TARGET_TF_BIN"
    emit_progress 28 "Motor TensorFold PR5610 instalado."
  else
    # Self-contained Apple Silicon source build using official Zig 0.17.0
    ZIG_BIN="$DATA_DIR/runtime/zig-${ZIG_VER}/zig"
    if [[ ! -x "$ZIG_BIN" ]]; then
      emit_progress 6 "Descargando compilador Zig ${ZIG_VER} (54 MB, SHA256)..."
      ZIG_ARCHIVE="$DATA_DIR/runtime/${ZIG_TAR}"
      curl -fL --retry 3 -C - -o "$ZIG_ARCHIVE" "$ZIG_URL"
      ACTUAL_ZIG_SHA="$(shasum -a 256 "$ZIG_ARCHIVE" | awk '{print $1}')"
      if [[ "$ACTUAL_ZIG_SHA" != "$ZIG_SHA256" ]]; then
        rm -f "$ZIG_ARCHIVE"
        print -u2 "Error: SHA256 de Zig ${ZIG_VER} no coincide ($ACTUAL_ZIG_SHA != $ZIG_SHA256)"
        exit 1
      fi
      tar -xJf "$ZIG_ARCHIVE" -C "$DATA_DIR/runtime"
      mv "$DATA_DIR/runtime/zig-aarch64-macos-${ZIG_VER}" "$DATA_DIR/runtime/zig-${ZIG_VER}"
      rm -f "$ZIG_ARCHIVE"
    fi
    TF_SRC="$DATA_DIR/runtime/tensorfold-inkling2-exl3-src"
    if [[ ! -d "$TF_SRC/.git" ]]; then
      emit_progress 12 "Clonando TensorFold PR5610 (${TF_PR_BRANCH})..."
      rm -rf "$TF_SRC"
      git clone --depth 1 --branch "$TF_PR_BRANCH" "$TF_PR_REPO" "$TF_SRC"
    fi
    emit_progress 18 "Compilando motor nativo Metal TensorFold EXL3 (~3-4 min)..."
    (cd "$TF_SRC" && "$ZIG_BIN" build native -Doptimize=ReleaseFast -Dcpu=apple_m1)
    mkdir -p "$TARGET_TF_DIR/bin"
    cp "$TF_SRC/zig-out/native/bin/tensorfold-native" "$TARGET_TF_BIN"
    chmod +x "$TARGET_TF_BIN"
    rm -rf "$TF_SRC"
    TENSORFOLD_BIN="$TARGET_TF_BIN"
    emit_progress 32 "Motor TensorFold PR5610 compilado e instalado."
  fi

  # 2. Lightweight proxy venv (uses system/venv/Splash python3 >= 3.10 + huggingface_hub)
  PROXY_PY="$(find_proxy_py || true)"
  DL_PY="$PROXY_PY"
  if [[ -z "$PROXY_PY" ]]; then
    BASE_PY="$(find_bootstrap_py || true)"
    if [[ -z "$BASE_PY" ]]; then
      print -u2 "Error: se requiere Python 3.10+ (o Splash instalado) para crear el entorno del proxy ApexSwarm."
      exit 1
    fi
    emit_progress 35 "Creando entorno Python ligero del proxy ApexSwarm..."
    "$BASE_PY" -m venv --system-site-packages "$DATA_DIR/venv"
    emit_progress 38 "Instalando fastapi, uvicorn, aiohttp y huggingface_hub..."
    "$DATA_DIR/venv/bin/pip" install --quiet --disable-pip-version-check --upgrade fastapi uvicorn aiohttp huggingface_hub safetensors tokenizers truststore
    "$DATA_DIR/venv/bin/pip" install --quiet --disable-pip-version-check --upgrade mlx || true
    PROXY_PY="$DATA_DIR/venv/bin/python"
    DL_PY="$PROXY_PY"
  else
    emit_progress 40 "Entorno Python del proxy ya disponible."
    if ! "$DL_PY" -c "import huggingface_hub" >/dev/null 2>&1; then
      "$DL_PY" -m pip install --quiet --disable-pip-version-check huggingface_hub
    fi
  fi

  # 3. Model grant-ai/Inkling-2-Mini-EXL3 (~9.6 GB, includes bundled NVFP4 DFlash2 + Vision)
  MODEL_DIR="$(find_exl3_model_dir || true)"
  if [[ -z "$MODEL_DIR" ]]; then
    emit_progress 45 "Descargando Inkling-2-Mini EXL3 2.50bpw + DFlash2 NVFP4 (~9.6 GB, resumible)..."
    TARGET_MODEL="$DATA_DIR/models/inkling-2-mini-exl3"
    mkdir -p "$TARGET_MODEL"
    "$DL_PY" -u - "$EXL3_REPO" "$EXL3_REV" "$TARGET_MODEL" <<'EXL3_PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, dest = sys.argv[1], sys.argv[2], sys.argv[3]
print(f"[download] Fetching {repo}@{rev[:8]} -> {dest}", flush=True)
snapshot_download(repo_id=repo, revision=rev, local_dir=dest, max_workers=6)
print(f"[download] Completed {repo}", flush=True)
EXL3_PY
    MODEL_DIR="$TARGET_MODEL"
  else
    emit_progress 92 "Inkling-2-Mini EXL3 2.50bpw ya disponible."
  fi

  if [[ ! -f "$MODEL_DIR/dflash2/model.safetensors" ]]; then
    print -u2 "Error: falta dflash2/model.safetensors dentro de $MODEL_DIR"
    exit 1
  fi

  # 4. Optional Cross-Family Specialist (Qwen3.8-27B Q4/G64 + DFlash2) for 128gb_turbo
  if [[ "$INSTALL_QWEN27_SPEC" == "1" ]]; then
    if [[ -n "$(find_qwen27_dir || true)" ]]; then
      emit_progress 98 "Especialista Qwen3.8-27B Q4/G64 ya disponible."
    else
      emit_progress 94 "Descargando especialista inter-familia Qwen3.8-27B-4bit + DFlash2..."
      "$DL_PY" -u - "$QWEN27_REPO" "$QWEN27_DRAFT_REPO" <<'SPEC_PY'
import sys
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    print(f"[download] Fetching {repo} -> Hugging Face cache", flush=True)
    snapshot_download(repo_id=repo, max_workers=4)
print("[download] Specialist Qwen3.8-27B + DFlash2 ready", flush=True)
SPEC_PY
    fi
  fi
  emit_progress 100 "Instalación EXL3 completada (${RAM_GB} GB RAM · perfil ${MODEL_PROFILE} · TensorFold PR5610)."
  exit 0
fi

# 1. Splash 1.7.8 (~114 MB, includes Python 3.13 + huggingface_hub)
SPLASH_DIR="$(find_splash_dir || true)"
if [[ -z "$SPLASH_DIR" ]]; then
  emit_progress 5 "Descargando motor Splash ${SPLASH_VER} (~114 MB) desde GitHub..."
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
  "$DATA_DIR/venv/bin/pip" install --quiet --disable-pip-version-check --upgrade fastapi uvicorn aiohttp safetensors tokenizers truststore
  "$DATA_DIR/venv/bin/pip" install --quiet --disable-pip-version-check --upgrade mlx || true
  PROXY_PY="$DATA_DIR/venv/bin/python"
else
  emit_progress 32 "Entorno Python del proxy ya disponible."
fi

# 3. Model selected automatically for this Mac's unified memory
MODEL_DIR="$(find_model_dir || true)"
if [[ -z "$MODEL_DIR" ]]; then
  if is_nvfp4_profile; then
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
    if [[ -z "$GGUF_FILE" ]]; then
      print -u2 "Error: perfil ${MODEL_PROFILE} no define GGUF_FILE válido para descarga GGUF."
      exit 1
    fi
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

# 5. Optional Cross-Family Specialist (Qwen3.8-27B Q4/G64 + DFlash2) for v5.2 multi-model profiles
if [[ "$INSTALL_QWEN27_SPEC" == "1" ]]; then
  if [[ -n "$(find_qwen27_dir || true)" ]]; then
    emit_progress 98 "Especialista Qwen3.8-27B Q4/G64 ya disponible."
  else
    emit_progress 96 "Descargando especialista inter-familia Qwen3.8-27B-4bit + DFlash2..."
    "$SPLASH_PY" -u - "$QWEN27_REPO" "$QWEN27_DRAFT_REPO" <<'PY'
import sys
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    print(f"[download] Fetching {repo} -> Hugging Face cache", flush=True)
    snapshot_download(repo_id=repo, max_workers=4)
print("[download] Specialist Qwen3.8-27B + DFlash2 ready", flush=True)
PY
  fi
fi

emit_progress 100 "Instalación completada (${RAM_GB} GB RAM · perfil ${MODEL_PROFILE})."
