#!/usr/bin/env zsh
# Start (or reuse) the full ApexSwarm local stack — works identically both in
# the dev workspace AND inside the standalone bundled ApexSwarm Control.app!
#
#   1. Backend Engine (`APEX_ENGINE=splash` default: Splash 1.7.8 8L Metal + DFlash2 + Vision on :18888;
#                      `APEX_ENGINE=clover`: Kapitsa Clover 35B-A3B Multi-Canal Wide Verify + VCORESET on :18938;
#                      `APEX_ENGINE=tensorfold`: TensorFold PR5610 EXL3 2.50bpw + DFlash2 + Vision (8L máx · ~9.6 GB) on :18960;
#                      `APEX_ENGINE=llamacpp`: llama-server GGUF on :18888 (optional APEX_LLAMA_LORA for pi / effort=none);
#                      `APEX_ENGINE=mlx`: inkling_lab.server MLX 0.32.5 64L on :18936)
#   2. ApexSwarm OpenAI proxy (`inkling_lab.apex_server` on :18940)

set -euo pipefail

RUNTIME_ROOT="${0:A:h:h}"
DATA_DIR="${APEX_DATA_DIR:-$HOME/Library/Application Support/ApexSwarm}"
_BOOT_RAM_GB="${APEX_MEM_GB:-$(sysctl -n hw.memsize 2>/dev/null | awk '{printf "%d", ($1/1073741824)+0.5}')}"
if [[ -n "${APEX_ENGINE:-}" ]]; then
  ENGINE="$APEX_ENGINE"
elif (( _BOOT_RAM_GB < 64 )) && (
  ls -d "$HOME/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/"*/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS* >/dev/null 2>&1   || ls -d "$HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"*/UD-Q* >/dev/null 2>&1
); then
  ENGINE="qwen4_xswap"
elif [[ -d "$HOME/next-lm_v1.0/output/mtplx/models/Qwen3.8-27B-Q4G64-NextLM" ]] \
  || ls -d "$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.8-27B-4bit/snapshots/"* >/dev/null 2>&1; then
  ENGINE="v52"
else
  ENGINE="splash"
fi
PROXY_PORT="${APEX_PROXY_PORT:-18940}"

# Record only services launched by this script. A reused healthy service is
# never adopted, and PID checks use the process start time to avoid PID reuse.
STATE_DIR="$DATA_DIR/stack-processes"
mkdir -p "$STATE_DIR"
zmodload zsh/system
touch "$STATE_DIR/lock"
zsystem flock -t 90 "$STATE_DIR/lock" || {
  print -u2 "[stack] Another stack operation is in progress."
  exit 1
}

stack_owner="${APEX_STACK_OWNER:-cli}"
launched_ports=()

process_start_time() {
  LC_ALL=C /bin/ps -p "$1" -o lstart= 2>/dev/null
}

record_worker() {
  local port="$1" worker_pid="$2" started
  if ! started="$(process_start_time "$worker_pid")" || [[ -z "$started" ]]; then
    print -u2 "[stack] Failed to start worker for port $port."
    return 1
  fi
  if ! (
    umask 077
    printf '%s\n' "$worker_pid" "$started" "$stack_owner" > "$STATE_DIR/$port.pid.new" &&
      mv "$STATE_DIR/$port.pid.new" "$STATE_DIR/$port.pid"
  ); then
    if [[ "$(process_start_time "$worker_pid")" == "$started" ]]; then
      kill -TERM "$worker_pid" 2>/dev/null || true
    fi
    print -u2 "[stack] Failed to save worker state for port $port."
    return 1
  fi
  launched_ports+=("$port")
}

stop_worker() {
  local port="$1" owner_filter="${2:-}" record="$STATE_DIR/$1.pid"
  local worker_pid started owner
  [[ -f "$record" ]] || return 0
  {
    IFS= read -r worker_pid
    IFS= read -r started
    IFS= read -r owner
  } < "$record" || return 1
  [[ -z "$owner_filter" || "$owner_filter" == "$owner" ]] || return 0
  if [[ "$worker_pid" == <2-> && -n "$started" && "$(process_start_time "$worker_pid")" == "$started" ]]; then
    kill -TERM "$worker_pid" 2>/dev/null || true
    for _ in {1..25}; do
      [[ "$(process_start_time "$worker_pid")" == "$started" ]] || break
      sleep 0.2
    done
    if [[ "$(process_start_time "$worker_pid")" == "$started" ]]; then
      print -u2 "[stack] Worker on :$port did not stop."
      return 1
    fi
  fi
  rm -f "$record"
}

stop_workers() {
  local owner_filter="${1:-}" record failed=0
  stop_worker "$PROXY_PORT" "$owner_filter" || failed=1
  for record in "$STATE_DIR"/*.pid(N); do
    local port="${${record:t}:r}"
    [[ "$port" == "$PROXY_PORT" ]] || stop_worker "$port" "$owner_filter" || failed=1
  done
  return "$failed"
}

case "${1:-}" in
  --stop)
    stop_workers
    if /usr/sbin/lsof -nP -t -iTCP:"$PROXY_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      print -u2 "[stack] Port :$PROXY_PORT is still served by an external process."
      exit 1
    fi
    exit 0
    ;;
  --stop-owned)
    [[ -n "${APEX_STACK_OWNER:-}" ]] || exit 1
    stop_workers "$stack_owner"
    exit
    ;;
  --restart) stop_workers ;;
  "") ;;
  *) print -u2 "[stack] Unknown option: $1"; exit 2 ;;
esac

listener_on() {
  /usr/sbin/lsof -nP -t -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1
}

prepare_port() {
  local port="$1"
  stop_worker "$port"
  if listener_on "$port"; then
    print -u2 "[stack] Port :$port is already in use by a service outside this stack."
    return 1
  fi
}

cleanup_failed_start() {
  local status_code=$? port
  if (( status_code != 0 )); then
    for port in "${launched_ports[@]}"; do
      stop_worker "$port" "$stack_owner" || true
    done
  fi
  return "$status_code"
}
trap cleanup_failed_start EXIT

RAM_GB="${APEX_MEM_GB:-$(sysctl -n hw.memsize 2>/dev/null | awk '{printf "%d", ($1/1073741824)+0.5}')}"
# Auto-enable Eco Mode on 16-24 GB Macs unless user explicitly set APEX_ECO_MODE=0
if [[ -z "${APEX_ECO_MODE:-}" ]]; then
  if (( RAM_GB < 32 )); then
    ECO_MODE="1"
  else
    ECO_MODE="0"
  fi
else
  ECO_MODE="$APEX_ECO_MODE"
fi
DEEP_LANES="${APEX_DEEP_LANES:-12}"
TOOL_LANES="${APEX_TOOL_LANES:-6}"
if (( RAM_GB < 24 )); then
  MAX_CONCURRENT="${APEX_MAX_CONCURRENT:-2}"
  MAX_CTX="${APEX_MAX_CONTEXT:-32768}"
  ECO_FLAG=(--eco-mode)
elif [[ "$ECO_MODE" == "1" || "$ECO_MODE" == "true" ]]; then
  MAX_CONCURRENT="${APEX_MAX_CONCURRENT:-4}"
  MAX_CTX="${APEX_MAX_CONTEXT:-65536}"
  ECO_FLAG=(--eco-mode)
else
  MAX_CONCURRENT="${APEX_MAX_CONCURRENT:-8}"
  MAX_CTX="${APEX_MAX_CONTEXT:-65536}"
  ECO_FLAG=()
fi

# Writable log directory: dev workspace if writable and not inside .app, else Application Support
if [[ "$RUNTIME_ROOT" == *".app/"* ]]; then
  LOG_DIR="$DATA_DIR/logs"
elif [[ -d "$RUNTIME_ROOT/output" ]]; then
  LOG_DIR="$RUNTIME_ROOT/output/apex_swarm"
else
  LOG_DIR="$DATA_DIR/logs"
fi
mkdir -p "$LOG_DIR"

# Resolve proxy Python (App Support venv -> repo .venv)
PROXY_PY=""
for cand in "$DATA_DIR/venv/bin/python" "$RUNTIME_ROOT/.venv/bin/python" "$HOME/next-lm_v1.0/.venv/bin/python"; do
  if [[ -x "$cand" ]] && "$cand" -c "import fastapi, uvicorn, aiohttp" >/dev/null 2>&1; then
    PROXY_PY="$cand"
    break
  fi
done
if [[ -z "$PROXY_PY" ]]; then
  print -u2 "[stack] Proxy Python environment not found. Run bootstrap_apexswarm.sh --install first."
  exit 1
fi

export PYTHONPATH="$RUNTIME_ROOT:$RUNTIME_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"

FAST_BACKEND_ARGS=()
if [[ "$ENGINE" == "splash" || "$ENGINE" == "hybrid" ]]; then
  BACKEND_PORT="${APEX_BACKEND_PORT:-18888}"
  BACKEND_MODEL="${APEX_BACKEND_MODEL:-thinkingmachines/Inkling-2-Mini}"

  # Prefer Splash 1.7.8 (PR #1034 fixes Inkling concurrent shared-prefix crash, +28.7% 8L warm agg tok/s,
  # adds --strict-thinking); fall back to 1.7.3 ahead of 1.7.7 (1.7.4-1.7.7 hit SWA KV assert on Inkling).
  SPLASH_DIR=""
  SPLASH_VER="1.7.8"
  for cand in \
    "$DATA_DIR/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "${RUNTIME_ROOT:h}/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "$HOME/next-lm_v1.0/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "$DATA_DIR/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "${RUNTIME_ROOT:h}/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "$HOME/next-lm_v1.0/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "$DATA_DIR/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
    "${RUNTIME_ROOT:h}/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
    "$HOME/next-lm_v1.0/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
    "$DATA_DIR/runtime/splash-1.7.2/splash-1.7.2-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.2/splash-1.7.2-arm64-macos26"; do
    if [[ -x "$cand/python/bin/python3" ]]; then
      SPLASH_DIR="$cand"
      if [[ "$cand" == *"1.7.8"* ]]; then
        SPLASH_VER="1.7.8"
      elif [[ "$cand" == *"1.7.7"* ]]; then
        SPLASH_VER="1.7.7"
      elif [[ "$cand" == *"1.7.2"* ]]; then
        SPLASH_VER="1.7.2"
      else
        SPLASH_VER="1.7.3"
      fi
      break
    fi
  done
  if [[ -z "$SPLASH_DIR" ]]; then
    print -u2 "[stack] Splash 1.7.8 (or fallback 1.7.3/1.7.7) not installed. Run bootstrap_apexswarm.sh --install first."
    exit 1
  fi
  SPLASH_PY="$SPLASH_DIR/python/bin/python3"

  MODEL_DIR=""
  MMPROJ_FILE=""
  if (( RAM_GB >= 32 )); then
    for cand in "$DATA_DIR/models/inkling-2-mini-nvfp4" "$HOME/.cache/kapitsa/models/inkling-2-mini-nvfp4"; do
      if [[ -f "$cand/config.json" ]]; then
        MODEL_DIR="$cand"
        break
      fi
    done
    if [[ -z "$MODEL_DIR" ]]; then
      MODEL_DIR="$(ls -d "$HOME"/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/* 2>/dev/null | tail -n 1 || true)"
    fi
  fi
  # On 16-24 GB Macs (or fallback if NVFP4 not installed), auto-select installed GGUF + mmproj!
  if [[ -z "$MODEL_DIR" ]]; then
    for cand_dir in \
      "$DATA_DIR/models/inkling-2-mini-gguf_gsq_iq3s" \
      "$DATA_DIR/models/inkling-2-mini-gguf_gsq_q2" \
      "$DATA_DIR/models/inkling-2-mini-gguf_iq3" \
      "$DATA_DIR/models/inkling-2-mini-gguf_q2"; do
      gfile="$(ls "$cand_dir"/Inkling-2-Mini-*.gguf 2>/dev/null | head -n 1 || true)"
      if [[ -n "$gfile" && -f "$gfile" ]]; then
        MODEL_DIR="$gfile"
        if [[ -f "$cand_dir/mmproj-Inkling-2-Mini-BF16.gguf" ]]; then
          MMPROJ_FILE="$cand_dir/mmproj-Inkling-2-Mini-BF16.gguf"
        elif [[ -f "$cand_dir/mmproj-F16.gguf" ]]; then
          MMPROJ_FILE="$cand_dir/mmproj-F16.gguf"
        fi
        break
      fi
    done
  fi
  if [[ -z "$MODEL_DIR" ]]; then
    print -u2 "[stack] Model Inkling-2-Mini not installed for ${RAM_GB} GB RAM profile. Run bootstrap_apexswarm.sh --install first."
    exit 1
  fi

  DRAFT_DIR=""
  for cand in \
    "$DATA_DIR/models/inkling-2-mini-dflash2" \
    "$HOME/Library/Application Support/Splash/models/unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL/draft"; do
    if [[ -f "$cand/model.safetensors" ]]; then
      DRAFT_DIR="$cand"
      break
    fi
  done
  if [[ -z "$DRAFT_DIR" ]]; then
    DRAFT_DIR="$(ls -d "$HOME"/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/* 2>/dev/null | tail -n 1 || true)"
  fi

  # Free MLX / TensorFold (and Clover if pure splash) backends so GPU RAM stays clean
  if [[ "${APEX_KEEP_OTHER_BACKENDS:-0}" != "1" ]]; then
    OTHER_PORTS=(18936 18960 18970 18962 18964 18895 18939)
    [[ "$ENGINE" == "splash" ]] && OTHER_PORTS+=(18938)
    for p_other in "${OTHER_PORTS[@]}"; do
      stop_worker "$p_other"
    done
  fi

  if [[ -n "${APEX_LLAMA_LORA:-}" ]]; then
    print -u2 "[stack] Notice: Splash ${SPLASH_VER} serve-native does not yet support runtime --lora adapters (skipping APEX_LLAMA_LORA=${APEX_LLAMA_LORA}). Use APEX_ENGINE=llamacpp with llama-server to load a LoRA adapter (e.g. Inkling-2-Mini-pi-lora-F16.gguf for pi / reasoning_effort=none)."
  fi

  if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -q "Inkling-2-Mini"; then
    print -r -- "[stack] Backend Splash $SPLASH_VER already healthy on :$BACKEND_PORT"
  else
    prepare_port "$BACKEND_PORT"
    print -r -- "[stack] Starting Splash $SPLASH_VER (${RAM_GB} GB RAM · ${MAX_CONCURRENT}L · ctx=${MAX_CTX} · DFlash2 + Vision) on :$BACKEND_PORT..."
    DRAFT_ARGS=()
    if [[ -n "$DRAFT_DIR" && -f "$DRAFT_DIR/model.safetensors" ]]; then
      DRAFT_ARGS=(--draft-model "$DRAFT_DIR")
    fi
    MMPROJ_ARGS=()
    if [[ -n "$MMPROJ_FILE" && -f "$MMPROJ_FILE" ]]; then
      MMPROJ_ARGS=(--mmproj "$MMPROJ_FILE")
    fi
    STRICT_THINK_ARGS=()
    if [[ "${APEX_SPLASH_STRICT_THINKING:-1}" != "0" && ( "$SPLASH_VER" == 1.7.<8-> || "$SPLASH_VER" == 1.<8->.* || "$SPLASH_VER" == <2->.* ) ]]; then
      STRICT_THINK_ARGS=(--strict-thinking)
    fi
    (
      cd "$SPLASH_DIR" && exec nohup "$SPLASH_PY" -m install.launcher serve \
        --model "$BACKEND_MODEL" \
        --model-dir "$MODEL_DIR" \
        "${MMPROJ_ARGS[@]}" \
        "${DRAFT_ARGS[@]}" \
        "${STRICT_THINK_ARGS[@]}" \
        --offline --host 127.0.0.1 --port "$BACKEND_PORT" \
        --max-context "$MAX_CTX" --max-concurrent-requests "$MAX_CONCURRENT" \
        --verify-rows all --decode-share 1.0 --no-webui
    ) < /dev/null > "$LOG_DIR/splash-$BACKEND_PORT.log" 2>&1 &
    record_worker "$BACKEND_PORT" "$!"
    for _ in {1..45}; do
      if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -q "Inkling-2-Mini"; then
        break
      fi
      sleep 1
    done
    curl -fsS -m 3 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -q "Inkling-2-Mini" || {
      print -u2 "[stack] Splash $SPLASH_VER failed to start. See $LOG_DIR/splash-$BACKEND_PORT.log"
      exit 1
    }
  fi
fi

if [[ -n "${APEX_FAST_PROFILE:-}" ]]; then
  FAST_PROFILE="$APEX_FAST_PROFILE"
elif [[ "$ENGINE" == "hybrid" && ( -f "$RUNTIME_ROOT/output/models/qwen35-4b-mlx4-dflash/config.json" || -f "$HOME/next-lm_v1.0/output/models/qwen35-4b-mlx4-dflash/config.json" ) ]]; then
  FAST_PROFILE="qwen35-4b"
else
  FAST_PROFILE="clover"
fi
if [[ "$ENGINE" == "clover" || "$ENGINE" == "hybrid" ]]; then
  CLOVER_PORT="${APEX_CLOVER_PORT:-18938}"
  if [[ "$ENGINE" == "hybrid" && "$FAST_PROFILE" == "qwen35-4b" ]]; then
    CLOVER_MODEL="${APEX_CLOVER_MODEL:-qwen35-4b}"
  elif [[ "$ENGINE" == "hybrid" && "$FAST_PROFILE" == "qwen36-35b" ]]; then
    CLOVER_MODEL="${APEX_CLOVER_MODEL:-qwen3.6-35b-a3b}"
  else
    CLOVER_MODEL="${APEX_CLOVER_MODEL:-clover-35b-a3b}"
  fi
  if [[ "$ENGINE" == "clover" ]]; then
    BACKEND_PORT="${APEX_BACKEND_PORT:-$CLOVER_PORT}"
    BACKEND_MODEL="${APEX_BACKEND_MODEL:-$CLOVER_MODEL}"
  else
    FAST_BACKEND_ARGS=(--fast-backend-url "http://127.0.0.1:$CLOVER_PORT" --fast-backend-model "$CLOVER_MODEL")
  fi
  CLOVER_SLOTS="${APEX_CLOVER_SLOTS:-$MAX_CONCURRENT}"
  CLOVER_CTX="${APEX_CLOVER_CONTEXT:-$MAX_CTX}"
  CLOVER_BATCH_ROWS="${APEX_CLOVER_BATCH_ROWS:-32}"
  CLOVER_VCORESET="${APEX_CLOVER_VCORESET:-0.90}"
  CLOVER_WIDE_DEDUP="${APEX_CLOVER_WIDE_DEDUP:-1}"

  KAPITSA_BIN=""
  for cand in \
    "$RUNTIME_ROOT/runtime/ialocal-kapitsa/build-clover-swarm/kapitsa" \
    "$HOME/next-lm_v1.0/runtime/ialocal-kapitsa/build-clover-swarm/kapitsa" \
    "$RUNTIME_ROOT/runtime/ialocal-kapitsa/build-turbo/kapitsa" \
    "$HOME/next-lm_v1.0/runtime/ialocal-kapitsa/build-turbo/kapitsa" \
    "$RUNTIME_ROOT/.runtime/kapitsa-0.2.36/bin/kapitsa" \
    "$HOME/next-lm_v1.0/.runtime/kapitsa-0.2.36/bin/kapitsa"; do
    if [[ -x "$cand" ]]; then
      KAPITSA_BIN="$cand"
      break
    fi
  done
  if [[ -z "$KAPITSA_BIN" ]]; then
    print -u2 "[stack] Kapitsa Clover binary not found. Build runtime/ialocal-kapitsa/build-clover-swarm first."
    exit 1
  fi

  CLOVER_HOME=""
  CLOVER_MODEL_DIR=""
  if [[ "$ENGINE" == "hybrid" && "$FAST_PROFILE" == "qwen35-4b" ]]; then
    for cand_bin in "$RUNTIME_ROOT/.runtime/kapitsa-0.2.39/bin/kapitsa" "$HOME/next-lm_v1.0/.runtime/kapitsa-0.2.39/bin/kapitsa"; do
      [[ -x "$cand_bin" ]] && KAPITSA_BIN="$cand_bin" && break
    done
    for cand_root in "$RUNTIME_ROOT" "$HOME/next-lm_v1.0"; do
      if [[ -f "$cand_root/output/models/qwen35-4b-mlx4-dflash/config.json" ]]; then
        CLOVER_MODEL_DIR="$cand_root/output/models/qwen35-4b-mlx4-dflash"
        break
      fi
    done
    if [[ -z "$CLOVER_MODEL_DIR" ]]; then
      print -u2 "[stack] Qwen3.5-4B fast profile model not found in output/models/qwen35-4b-mlx4-dflash"
      exit 1
    fi
  elif [[ "$ENGINE" == "hybrid" && "$FAST_PROFILE" == "qwen36-35b" ]]; then
    for cand_bin in "$RUNTIME_ROOT/.runtime/kapitsa-0.2.39/bin/kapitsa" "$HOME/next-lm_v1.0/.runtime/kapitsa-0.2.39/bin/kapitsa"; do
      [[ -x "$cand_bin" ]] && KAPITSA_BIN="$cand_bin" && break
    done
    if [[ -f "$HOME/.cache/kapitsa/models/qwen3.6-35b-a3b-4bit/config.json" ]]; then
      CLOVER_MODEL_DIR="$HOME/.cache/kapitsa/models/qwen3.6-35b-a3b-4bit"
    else
      print -u2 "[stack] Qwen3.6-35B-A3B 4-bit model not found in ~/.cache/kapitsa/models/qwen3.6-35b-a3b-4bit (run: kapitsa pull 35b)"
      exit 1
    fi
  else
    for cand_root in "$RUNTIME_ROOT" "$HOME/next-lm_v1.0" "$DATA_DIR"; do
      if [[ -f "$cand_root/.runtime/clover/kapitsa-home/models/clover-35b-a3b-hybrid/config.json" ]]; then
        CLOVER_HOME="$cand_root/.runtime/clover/kapitsa-home"
        CLOVER_MODEL_DIR="$CLOVER_HOME/models/clover-35b-a3b-hybrid"
        break
      fi
    done
    if [[ -z "$CLOVER_MODEL_DIR" ]]; then
      print -u2 "[stack] Clover hybrid model not found in .runtime/clover/kapitsa-home/models/clover-35b-a3b-hybrid"
      exit 1
    fi
  fi

  # Free MLX / v5.2 multi-model (and Splash if pure clover) backends so GPU RAM stays clean
  if [[ "${APEX_KEEP_OTHER_BACKENDS:-0}" != "1" ]]; then
    OTHER_CLOVER_PORTS=(18936 18960 18970 18962 18964 18895 18939)
    [[ "$ENGINE" == "clover" ]] && OTHER_CLOVER_PORTS+=(18888)
    for p_other in "${OTHER_CLOVER_PORTS[@]}"; do
      stop_worker "$p_other"
    done
  fi

  if curl -fsS -m 2 "http://127.0.0.1:$CLOVER_PORT/v1/models" 2>/dev/null | grep -q "$CLOVER_MODEL"; then
    print -r -- "[stack] Backend Kapitsa Fast ($CLOVER_MODEL) already healthy on :$CLOVER_PORT"
  else
    prepare_port "$CLOVER_PORT"
    print -r -- "[stack] Starting Kapitsa Fast ($CLOVER_MODEL · ${CLOVER_SLOTS}L · ctx=${CLOVER_CTX}) on :$CLOVER_PORT..."
    (
      [[ -n "$CLOVER_HOME" ]] && export KAPITSA_HOME="$CLOVER_HOME"
      export KAPITSA_NO_AUTO_UPDATE="1"
      export NI_KFLASH_BLOCK="8"
      export NI_KFLASH_SELUPD="0"
      export NI_CLOVER_VCORESET="$CLOVER_VCORESET"
      export NI_BATCH="1"
      export NI_BATCH_MAX_ROWS="$CLOVER_BATCH_ROWS"
      export NI_KFLASH_WIDE_DEDUP="$CLOVER_WIDE_DEDUP"
      exec nohup "$KAPITSA_BIN" serve \
        --model "$CLOVER_MODEL_DIR" \
        --model-id "$CLOVER_MODEL" \
        --private --local --host 127.0.0.1 --port "$CLOVER_PORT" \
        --context "$CLOVER_CTX" --slots "$CLOVER_SLOTS" --profile fast \
        --dflash "$CLOVER_MODEL_DIR/dflash2"
    ) < /dev/null > "$LOG_DIR/clover-$CLOVER_PORT.log" 2>&1 &
    record_worker "$CLOVER_PORT" "$!"
    for _ in {1..45}; do
      if curl -fsS -m 2 "http://127.0.0.1:$CLOVER_PORT/v1/models" 2>/dev/null | grep -q "$CLOVER_MODEL"; then
        break
      fi
      sleep 1
    done
    curl -fsS -m 3 "http://127.0.0.1:$CLOVER_PORT/v1/models" 2>/dev/null | grep -q "$CLOVER_MODEL" || {
      print -u2 "[stack] Kapitsa Clover Multi-Canal failed to start. See $LOG_DIR/clover-$CLOVER_PORT.log"
      exit 1
    }
  fi
fi

if [[ "$ENGINE" == "mlx" ]]; then
  BACKEND_PORT="${APEX_BACKEND_PORT:-18936}"
  BACKEND_MODEL="${APEX_BACKEND_MODEL:-inkling-apex-0325}"
  if [[ -x "$RUNTIME_ROOT/.runtime/apex-mlx0325/bin/python" ]]; then
    BACKEND_PY="$RUNTIME_ROOT/.runtime/apex-mlx0325/bin/python"
  elif [[ -x "$HOME/next-lm_v1.0/.runtime/apex-mlx0325/bin/python" ]]; then
    BACKEND_PY="$HOME/next-lm_v1.0/.runtime/apex-mlx0325/bin/python"
  else
    BACKEND_PY="$PROXY_PY"
  fi

  # Free Splash / Clover / TensorFold / v5.2 multi-model backends if running so GPU RAM stays clean
  if [[ "${APEX_KEEP_OTHER_BACKENDS:-0}" != "1" ]]; then
    for p_other in 18888 18938 18939 18960 18970 18962 18964 18895; do
      stop_worker "$p_other"
    done
  fi

  if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/health" >/dev/null 2>&1; then
    print -r -- "[stack] Backend inkling_lab.server (MLX 0.32.5) already healthy on :$BACKEND_PORT"
  else
    prepare_port "$BACKEND_PORT"
    MLX_DRAFTER="${APEX_DRAFTER:-dflash2}"
    MLX_DRAFTER_ARGS=(--drafter "$MLX_DRAFTER")
    PHOTON_ADAPTIVE_K="${APEX_PHOTON_ADAPTIVE_K:-}"
    if [[ -z "$PHOTON_ADAPTIVE_K" && "$MLX_DRAFTER" == "photon" ]]; then
      PHOTON_ADAPTIVE_K="1"
    fi
    if [[ "$PHOTON_ADAPTIVE_K" == "1" || "$PHOTON_ADAPTIVE_K" == "true" ]]; then
      MLX_DRAFTER_ARGS+=(--photon-adaptive-k)
    fi
    if [[ -n "${APEX_PHOTON_DRAFT_DIR:-}" ]]; then
      MLX_DRAFTER_ARGS+=(--photon-draft-dir "$APEX_PHOTON_DRAFT_DIR")
    fi
    if [[ -n "${APEX_PHOTON_FUSE_BITS:-}" ]]; then
      MLX_DRAFTER_ARGS+=(--photon-fuse-bits "$APEX_PHOTON_FUSE_BITS")
    fi
    print -r -- "[stack] Starting inkling_lab.server ($BACKEND_PY · drafter=$MLX_DRAFTER · photon_adaptive_k=${PHOTON_ADAPTIVE_K:-0}) on :$BACKEND_PORT..."
    nohup "$BACKEND_PY" -u -m inkling_lab.server \
      --host 127.0.0.1 --port "$BACKEND_PORT" \
      --model-name "$BACKEND_MODEL" \
      "${MLX_DRAFTER_ARGS[@]}" \
      --max-lanes 64 --kv-mode "${APEX_KV_MODE:-tiered}" --sliding-kv-mode "${APEX_SLIDING_KV_MODE:-k8v4}" \
      < /dev/null > "$LOG_DIR/backend-server.log" 2>&1 &
    record_worker "$BACKEND_PORT" "$!"
    for _ in {1..45}; do
      if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/health" >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
    curl -fsS -m 3 "http://127.0.0.1:$BACKEND_PORT/health" >/dev/null || {
      print -u2 "[stack] Backend MLX failed to start. See $LOG_DIR/backend-server.log"
      exit 1
    }
  fi
fi

if [[ "$ENGINE" == "llamacpp" ]]; then
  BACKEND_PORT="${APEX_BACKEND_PORT:-18888}"
  BACKEND_MODEL="${APEX_BACKEND_MODEL:-inkling-2-mini}"

  LLAMA_BIN="${APEX_LLAMA_BIN:-}"
  if [[ -z "$LLAMA_BIN" ]]; then
    for cand in \
      "$(command -v llama-server 2>/dev/null || true)" \
      "/opt/homebrew/bin/llama-server" \
      "/usr/local/bin/llama-server" \
      "$RUNTIME_ROOT/runtime/llamacpp/llama-server" \
      "$DATA_DIR/runtime/llamacpp/llama-server"; do
      if [[ -n "$cand" && -x "$cand" ]]; then
        LLAMA_BIN="$cand"
        break
      fi
    done
  fi
  if [[ -z "$LLAMA_BIN" || ! -x "$LLAMA_BIN" ]]; then
    print -u2 "[stack] llama-server binary not found. Install llama.cpp or set APEX_LLAMA_BIN=/path/to/llama-server."
    exit 1
  fi

  LLAMA_MODEL="${APEX_LLAMA_MODEL:-}"
  LLAMA_MMPROJ=""
  if [[ -z "$LLAMA_MODEL" ]]; then
    for cand_dir in \
      "$DATA_DIR/models/inkling-2-mini-gguf_gsq_iq3s" \
      "$DATA_DIR/models/inkling-2-mini-gguf_gsq_q2" \
      "$DATA_DIR/models/inkling-2-mini-gguf_iq3" \
      "$DATA_DIR/models/inkling-2-mini-gguf_q2" \
      "$DATA_DIR/models/inkling-2-mini"; do
      gfile="$(ls "$cand_dir"/Inkling-2-Mini-*.gguf 2>/dev/null | head -n 1 || true)"
      if [[ -n "$gfile" && -f "$gfile" ]]; then
        LLAMA_MODEL="$gfile"
        if [[ -f "$cand_dir/mmproj-Inkling-2-Mini-BF16.gguf" ]]; then
          LLAMA_MMPROJ="$cand_dir/mmproj-Inkling-2-Mini-BF16.gguf"
        elif [[ -f "$cand_dir/mmproj-F16.gguf" ]]; then
          LLAMA_MMPROJ="$cand_dir/mmproj-F16.gguf"
        fi
        break
      fi
    done
  fi
  if [[ -z "$LLAMA_MODEL" || ! -f "$LLAMA_MODEL" ]]; then
    print -u2 "[stack] GGUF model not found for llamacpp backend. Set APEX_LLAMA_MODEL=/path/to/Inkling-2-Mini.gguf."
    exit 1
  fi

  LLAMA_LORA_ARGS=()
  if [[ -n "${APEX_LLAMA_LORA:-}" ]]; then
    if [[ -f "$APEX_LLAMA_LORA" ]]; then
      LLAMA_LORA_ARGS=(--lora "$APEX_LLAMA_LORA")
      print -r -- "[stack] LoRA adapter enabled (--lora $APEX_LLAMA_LORA) — intended for pi / reasoning_effort=none workflows (e.g. harness-hub/Inkling-2-Mini-pi-adapted-preview-GGUF)."
    else
      print -u2 "[stack] Warning: APEX_LLAMA_LORA file not found at '$APEX_LLAMA_LORA'; continuing without --lora."
    fi
  fi

  LLAMA_MMPROJ_ARGS=()
  if [[ -n "$LLAMA_MMPROJ" && -f "$LLAMA_MMPROJ" ]]; then
    LLAMA_MMPROJ_ARGS=(--mmproj "$LLAMA_MMPROJ")
  fi

  # Free MLX / Clover / TensorFold / v5.2 multi-model backends so unified RAM stays clean
  if [[ "${APEX_KEEP_OTHER_BACKENDS:-0}" != "1" ]]; then
    for p_other in 18936 18938 18939 18960 18970 18962 18964 18895; do
      stop_worker "$p_other"
    done
  fi

  if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" >/dev/null 2>&1; then
    print -r -- "[stack] Backend llama-server already healthy on :$BACKEND_PORT"
  else
    prepare_port "$BACKEND_PORT"
    print -r -- "[stack] Starting llama-server (${MAX_CONCURRENT}L · ctx=${MAX_CTX}) on :$BACKEND_PORT..."
    nohup "$LLAMA_BIN" \
      -m "$LLAMA_MODEL" \
      -ngl 99 \
      -c "$MAX_CTX" \
      -np "$MAX_CONCURRENT" \
      --flash-attn on \
      -ctk q8_0 -ctv q8_0 \
      --alias "$BACKEND_MODEL" \
      "${LLAMA_MMPROJ_ARGS[@]}" \
      "${LLAMA_LORA_ARGS[@]}" \
      --host 127.0.0.1 --port "$BACKEND_PORT" \
      < /dev/null > "$LOG_DIR/llamacpp-$BACKEND_PORT.log" 2>&1 &
    record_worker "$BACKEND_PORT" "$!"
    for _ in {1..60}; do
      if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
    curl -fsS -m 3 "http://127.0.0.1:$BACKEND_PORT/v1/models" >/dev/null || {
      print -u2 "[stack] Backend llama-server failed to start. See $LOG_DIR/llamacpp-$BACKEND_PORT.log"
      exit 1
    }
  fi
fi

if [[ "$ENGINE" == "tensorfold" ]]; then
  BACKEND_PORT="${APEX_BACKEND_PORT:-18960}"
  BACKEND_MODEL="${APEX_BACKEND_MODEL:-inkling-2-mini-exl3}"

  TENSORFOLD_BIN="${APEX_TENSORFOLD_BIN:-}"
  if [[ -z "$TENSORFOLD_BIN" ]]; then
    for cand in \
      "$DATA_DIR/runtime/tensorfold-1.3.10/tensorfold-1.3.10-macos-arm64/bin/tensorfold-native" \
      "$RUNTIME_ROOT/runtime/tensorfold-1.3.10/tensorfold-1.3.10-macos-arm64/bin/tensorfold-native" \
      "${RUNTIME_ROOT:h}/runtime/tensorfold-1.3.10/tensorfold-1.3.10-macos-arm64/bin/tensorfold-native" \
      "$HOME/next-lm_v1.0/runtime/tensorfold-1.3.10/tensorfold-1.3.10-macos-arm64/bin/tensorfold-native" \
      "$DATA_DIR/runtime/tensorfold-inkling2-exl3/bin/tensorfold-native" \
      "$RUNTIME_ROOT/runtime/tensorfold-inkling2-exl3/bin/tensorfold-native" \
      "$RUNTIME_ROOT/.runtime/tensorfold-inkling2-exl3/zig-out/native/bin/tensorfold-native" \
      "$HOME/next-lm_v1.0/.runtime/tensorfold-inkling2-exl3/zig-out/native/bin/tensorfold-native"; do
      if [[ -n "$cand" && -x "$cand" ]]; then
        TENSORFOLD_BIN="$cand"
        break
      fi
    done
  fi
  if [[ -z "$TENSORFOLD_BIN" || ! -x "$TENSORFOLD_BIN" ]]; then
    print -u2 "[stack] TensorFold PR5610 binary not found. Run bootstrap_apexswarm.sh --profile exl3 --install first."
    exit 1
  fi

  EXL3_MODEL_DIR="${APEX_EXL3_MODEL_DIR:-}"
  if [[ -z "$EXL3_MODEL_DIR" ]]; then
    for cand in       "$DATA_DIR/models/inkling-2-mini-exl3"       "$RUNTIME_ROOT/models/Inkling-2-Mini-EXL3"       "$HOME/next-lm_v1.0/models/Inkling-2-Mini-EXL3"; do
      if [[ -f "$cand/config.json" && -f "$cand/exl3-layer-00.safetensors" ]]; then
        EXL3_MODEL_DIR="$cand"
        break
      fi
    done
    if [[ -z "$EXL3_MODEL_DIR" ]]; then
      EXL3_MODEL_DIR="$(ls -d "$HOME"/.cache/huggingface/hub/models--grant-ai--Inkling-2-Mini-EXL3/snapshots/* 2>/dev/null | tail -n 1 || true)"
    fi
  fi
  if [[ -z "$EXL3_MODEL_DIR" || ! -f "$EXL3_MODEL_DIR/config.json" ]]; then
    print -u2 "[stack] Inkling-2-Mini EXL3 2.50bpw model not found. Run bootstrap_apexswarm.sh --profile exl3 --install first."
    exit 1
  fi

  # Practical sweet-spot cap: max 8 parallel DFlash2 lanes (2L on <24 GB, 4L in Eco mode, 8L on >=24 GB)
  TF_PARALLEL="${APEX_TENSORFOLD_PARALLEL:-$MAX_CONCURRENT}"
  if (( TF_PARALLEL > 8 )); then
    TF_PARALLEL=8
  elif (( TF_PARALLEL < 1 )); then
    TF_PARALLEL=1
  fi
  TF_CTX="${APEX_TENSORFOLD_CONTEXT:-$MAX_CTX}"
  if (( RAM_GB < 24 && TF_CTX > 32768 )); then
    TF_CTX=32768
  fi
  TF_VISION_ARGS=()
  if [[ "${APEX_TENSORFOLD_VISION:-1}" != "0" ]]; then
    TF_VISION_ARGS=(--vision)
  fi
  # On >=32 GB Macs avoid macOS level-2 pressure throttling multi-lane concurrency; keep governor on 16-24 GB Macs
  if [[ -n "${APEX_TENSORFOLD_MEMORY_PRESSURE:-}" ]]; then
    TF_MEM_PRESSURE="$APEX_TENSORFOLD_MEMORY_PRESSURE"
  elif (( RAM_GB >= 32 )); then
    TF_MEM_PRESSURE="0"
  else
    TF_MEM_PRESSURE="1"
  fi

  # Free Splash / MLX / Clover / v5.2 multi-model backends so unified RAM stays clean
  if [[ "${APEX_KEEP_OTHER_BACKENDS:-0}" != "1" ]]; then
    for p_other in 18888 18936 18938 18939 18970 18962 18964 18895; do
      stop_worker "$p_other"
    done
  fi

  if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -q "$BACKEND_MODEL"; then
    print -r -- "[stack] Backend TensorFold EXL3 already healthy on :$BACKEND_PORT"
  else
    prepare_port "$BACKEND_PORT"
    TF_STANDALONE_GUARDS=()
    TF_STANDALONE_HELP="$("$TENSORFOLD_BIN" serve --help 2>&1 || true)"
    if [[ "${APEX_TF_LOOP_GUARD:-1}" != "0" && "$TF_STANDALONE_HELP" == *"--loop-guard"* ]]; then
      TF_STANDALONE_GUARDS+=(--loop-guard)
    fi
    if [[ "${APEX_TF_TOOL_THINK_CLOSE:-1}" != "0" && "$TF_STANDALONE_HELP" == *"--tool-think-close"* ]]; then
      TF_STANDALONE_GUARDS+=(--tool-think-close)
    fi
    print -r -- "[stack] Starting TensorFold PR5610 EXL3 2.50bpw (${RAM_GB} GB RAM · ${TF_PARALLEL}L · ctx=${TF_CTX} · DFlash2 ${TF_STANDALONE_GUARDS[*]}) on :$BACKEND_PORT..."
    TENSORFOLD_MEMORY_PRESSURE="$TF_MEM_PRESSURE" nohup "$TENSORFOLD_BIN" serve "$EXL3_MODEL_DIR" --host 127.0.0.1 --port "$BACKEND_PORT" --name "$BACKEND_MODEL" --context "$TF_CTX" --parallel "$TF_PARALLEL" "${TF_VISION_ARGS[@]}" "${TF_STANDALONE_GUARDS[@]}" --no-update-check < /dev/null > "$LOG_DIR/tensorfold-$BACKEND_PORT.log" 2>&1 &
    record_worker "$BACKEND_PORT" "$!"
    for _ in {1..60}; do
      if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -q "$BACKEND_MODEL"; then
        break
      fi
      sleep 1
    done
    curl -fsS -m 3 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -q "$BACKEND_MODEL" || {
      print -u2 "[stack] Backend TensorFold EXL3 failed to start. See $LOG_DIR/tensorfold-$BACKEND_PORT.log"
      exit 1
    }
  fi
fi

SPECIALIST_BACKEND_ARGS=()
ACCENT_BACKEND_ARGS=()
PROXY_ENGINE_ARG="$ENGINE"
if [[ "$ENGINE" == "option2" || "$ENGINE" == "tensorfold_dual" || "$ENGINE" == "v52" ]]; then
  PROXY_ENGINE_ARG="hybrid"
  CPU_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
  SPEC_PORT="${APEX_SPECIALIST_PORT:-18962}"
  SPEC_MODEL="${APEX_SPECIALIST_MODEL:-qwen38-27b-q4g64-dflash2}"
  FLASH125_PORT="${APEX_FLASH125_PORT:-18895}"
  FLASH125_MODEL="${APEX_FLASH125_MODEL:-qwen38-flash-next-4bpw}"
  CLOVER_PORT="${APEX_CLOVER_PORT:-18938}"
  CLOVER_MODEL="${APEX_CLOVER_MODEL:-qwen35-4b}"
  NEXTLM_CAND=""
  for nr in "${RUNTIME_ROOT:h}" "$HOME/Documents/next-lm_v1.0" "$HOME/next-lm_v1.0"; do
    if [[ -d "$nr/output/mtplx/models/Qwen3.8-27B-Q4G64-NextLM" || -d "$nr/models/Inkling-2-Mini-EXL3" ]]; then
      NEXTLM_CAND="$nr"
      break
    fi
  done
  if [[ -z "$NEXTLM_CAND" ]]; then
    print -u2 "[stack] Could not find next-lm_v1.0 root for ENGINE=$ENGINE."
    exit 1
  fi
  TF_QWEN_BIN=""
  for tfb in \
    "$NEXTLM_CAND/runtime/tensorfold-1.3.10/tensorfold-1.3.10-macos-arm64/bin/tensorfold-native" \
    "$NEXTLM_CAND/.runtime/tensorfold-1.3.10/tensorfold-1.3.10-macos-arm64/bin/tensorfold-native" \
    "$NEXTLM_CAND/.runtime/tensorfold-inkling2-exl3/zig-out/native/bin/tensorfold-native" \
    "$NEXTLM_CAND/.runtime/tensorfold-1.3.7/tensorfold-1.3.7-macos-arm64/bin/tensorfold-native" \
    "$NEXTLM_CAND/.runtime/tensorfold-1.3.5/bin/tensorfold-native" \
    "$NEXTLM_CAND/.runtime/tensorfold-1.3.5/bin/tensorfold"; do
    [[ -x "$tfb" ]] && TF_QWEN_BIN="$tfb" && break
  done
  INK_DRAFT="$(ls -d "$HOME"/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/* 2>/dev/null | tail -n 1 || true)"
  QWEN_DRAFT="$(ls -d "$HOME"/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/* 2>/dev/null | tail -n 1 || true)"
  TF_PAR="${APEX_SPLASH_LANES:-$(( RAM_GB >= 64 ? 8 : 3 ))}"
  SPEC_CTX=$(( RAM_GB >= 64 ? 32768 : 32768 ))
  SPEC_IDLE_UNLOAD=0

  # Definitive ApexSwarm v5.2 profiles by unified memory tier:
  # - 128 GB (RAM >= 96 GB): maxiq (97.8 IQ: Splash Inkling 8L + Qwen3.8-Flash-Next 125B + Qwen3.5-9B),
  #                          turbo (94.6 IQ in 22m: M5-NAX EXL3-2.50bpw 8L + Qwen3.8-27B + Qwen3.5-9B),
  #                          council (78.0 Real-Work / 30/30 Tools: Splash Inkling + Qwen3.8-27B + Flash-125B accent + Qwen3.5-9B)
  # - 48 GB (RAM < 96 GB):   Dual-Splash 1.7.3 ANE Eco-VRAM + Aggressive Cascade Turbo (87.4 IQ / 83.5 Real-Work, <1 GiB idle)
  MODE_128="${APEX_128GB_MODE:-auto}"
  FLASH125_MODEL_DIR="${APEX_FLASH125_MODEL_DIR:-}"
  if [[ -z "$FLASH125_MODEL_DIR" ]]; then
    for fm_cand in \
      "$NEXTLM_CAND/output/sushi/models/Qwen3.8-Flash-Next-Sushi-4bpw" \
      "$NEXTLM_CAND/models/Qwen3.8-Flash-Next-EXL3-4bpw"; do
      if [[ -d "$fm_cand" ]]; then
        FLASH125_MODEL_DIR="$fm_cand"
        break
      fi
    done
    FLASH125_MODEL_DIR="${FLASH125_MODEL_DIR:-$NEXTLM_CAND/output/sushi/models/Qwen3.8-Flash-Next-Sushi-4bpw}"
  fi
  SUSHI_BIN="${APEX_SUSHI_BIN:-}"
  if [[ -z "$SUSHI_BIN" ]]; then
    for sb_cand in \
      "$NEXTLM_CAND/output/sushi/runtime-v1.9.2/sushi-macos-arm64/sushi" \
      "$NEXTLM_CAND/output/sushi/runtime-v1.7.0-dev2/sushi-macos-arm64/sushi" \
      "$NEXTLM_CAND/.runtime/sushi/bin/sushi"; do
      if [[ -x "$sb_cand" ]]; then
        SUSHI_BIN="$sb_cand"
        break
      fi
    done
    SUSHI_BIN="${SUSHI_BIN:-$NEXTLM_CAND/output/sushi/runtime-v1.9.2/sushi-macos-arm64/sushi}"
  fi
  if (( RAM_GB >= 96 )); then
    if [[ "$MODE_128" == "auto" ]]; then
      if [[ -x "$SUSHI_BIN" && -d "$FLASH125_MODEL_DIR" ]]; then
        MODE_128="maxiq"
      else
        MODE_128="turbo"
      fi
    fi
    if [[ -d "$NEXTLM_CAND/output/models/qwen35-9b-mlx4-dflash" ]]; then
      CLOVER_PORT="${APEX_CLOVER_PORT:-18939}"
      CLOVER_MODEL="${APEX_CLOVER_MODEL:-qwen35-9b}"
    fi
  else
    MODE_128="eco48"
    export APEX_EXCLUSIVE_SWAP="${APEX_EXCLUSIVE_SWAP:-1}"
    export APEX_ECO48_CASCADE="${APEX_ECO48_CASCADE:-1}"
    export APEX_PHOTON_PERTURB_CACHE_SAFE="${APEX_PHOTON_PERTURB_CACHE_SAFE:-1}"
    export APEX_AGGRESSIVE_CASCADE_EXIT="${APEX_AGGRESSIVE_CASCADE_EXIT:-1}"
  fi

  # Hardware-aware primary engine selection:
  # M5+ Turbo uses grant-ai/Inkling-2-Mini-EXL3 (2.50bpw, 665 agg tok/s on NAX);
  # 128GB Max-IQ / Council and 48GB Eco-VRAM use Splash 1.7.3 NVFP4 + DFlash2.
  USE_EXL3_PRIMARY="${APEX_FORCE_EXL3:-0}"
  if [[ "$ENGINE" == "tensorfold_dual" || "$MODE_128" == "turbo" ]]; then
    USE_EXL3_PRIMARY="1"
    export APEX_AGGRESSIVE_CASCADE_EXIT="${APEX_AGGRESSIVE_CASCADE_EXIT:-1}"
  fi

  if [[ "$USE_EXL3_PRIMARY" == "1" ]]; then
    BACKEND_PORT="${APEX_BACKEND_PORT:-18960}"
    BACKEND_MODEL="${APEX_BACKEND_MODEL:-inkling-2-mini-exl3}"
    TF_CTX=$(( RAM_GB >= 64 ? 65536 : 12288 ))
    INK_LOAD_CAP=$(( RAM_GB >= 96 ? 48 : (RAM_GB >= 64 ? 32 : 26) ))
    TF_INK_BIN="${APEX_TENSORFOLD_BIN:-}"
    for tf_ic in \
      "$NEXTLM_CAND/runtime/tensorfold-1.3.10/tensorfold-1.3.10-macos-arm64/bin/tensorfold-native" \
      "$NEXTLM_CAND/.runtime/tensorfold-1.3.10/tensorfold-1.3.10-macos-arm64/bin/tensorfold-native" \
      "$NEXTLM_CAND/.runtime/tensorfold-inkling2-exl3/zig-out/native/bin/tensorfold-native" \
      "$NEXTLM_CAND/runtime/TensorFold-inkling2-exl3/zig-out/native/native/bin/tensorfold-native"; do
      [[ -x "$tf_ic" ]] && [[ -z "$TF_INK_BIN" ]] && TF_INK_BIN="$tf_ic"
    done
    EXL3_OPT2_DIR="${APEX_EXL3_MODEL_DIR:-}"
    if [[ -z "$EXL3_OPT2_DIR" ]]; then
      EXL3_OPT2_DIR="$NEXTLM_CAND/models/Inkling-2-Mini-EXL3"
    fi
    if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/health" >/dev/null 2>&1; then
      print -r -- "[stack] Inkling-2-Mini EXL3 already healthy on :$BACKEND_PORT"
    else
      prepare_port "$BACKEND_PORT"
      TF_INK_GUARDS=()
      TF_INK_HELP="$("$TF_INK_BIN" serve --help 2>&1 || true)"
      if [[ "${APEX_TF_LOOP_GUARD:-1}" != "0" && "$TF_INK_HELP" == *"--loop-guard"* ]]; then
        TF_INK_GUARDS+=(--loop-guard)
      fi
      if [[ "${APEX_TF_TOOL_THINK_CLOSE:-1}" != "0" && "$TF_INK_HELP" == *"--tool-think-close"* ]]; then
        TF_INK_GUARDS+=(--tool-think-close)
      fi
      print -r -- "[stack] Starting Inkling-2-Mini EXL3 (${TF_PAR}L · ctx=${TF_CTX} · cap=${INK_LOAD_CAP}GB ${TF_INK_GUARDS[*]}) on :$BACKEND_PORT..."
      env INKLING2_LOAD_LIMIT_GB="$INK_LOAD_CAP" TENSORFOLD_MEMORY_PRESSURE=0 nohup "$TF_INK_BIN" serve \
        "$EXL3_OPT2_DIR" \
        --host 127.0.0.1 --port "$BACKEND_PORT" \
        --name "$BACKEND_MODEL" \
        --drafter "$INK_DRAFT" \
        --parallel "$TF_PAR" --context "$TF_CTX" --keep-warm 0 --max-tokens 16384 "${TF_INK_GUARDS[@]}" --no-update-check \
        < /dev/null > "$LOG_DIR/tensorfold-inkling-$BACKEND_PORT.log" 2>&1 &
      record_worker "$BACKEND_PORT" "$!"
      for _ in {1..45}; do
        curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/health" >/dev/null 2>&1 && break
        sleep 1
      done
    fi
  else
    stop_worker 18960 || true
    BACKEND_PORT="${APEX_BACKEND_PORT:-18888}"
    BACKEND_MODEL="${APEX_BACKEND_MODEL:-thinkingmachines/Inkling-2-Mini}"
    # Prefer Splash 1.7.8 (PR #1034 fixes Inkling concurrent shared-prefix crash, +28.7% 8L warm agg tok/s,
    # adds --strict-thinking); fall back to 1.7.3 ahead of 1.7.7.
    SPLASH_DIR=""
    SPLASH_VER="1.7.8"
    for cand in \
      "$NEXTLM_CAND/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
      "$DATA_DIR/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
      "$RUNTIME_ROOT/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
      "$NEXTLM_CAND/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
      "$DATA_DIR/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
      "$RUNTIME_ROOT/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
      "$NEXTLM_CAND/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
      "$DATA_DIR/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
      "$RUNTIME_ROOT/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26"; do
      if [[ -x "$cand/python/bin/python3" ]]; then
        SPLASH_DIR="$cand"
        if [[ "$cand" == *"1.7.8"* ]]; then
          SPLASH_VER="1.7.8"
        elif [[ "$cand" == *"1.7.7"* ]]; then
          SPLASH_VER="1.7.7"
        else
          SPLASH_VER="1.7.3"
        fi
        break
      fi
    done
    # Certified 48 GB Eco-VRAM profile: 3L @ 49152 ctx + --max-cache-disk 0 cuts claim_wait by 98.5% (21.9s vs 1,485s) while passing T4!
    if (( RAM_GB >= 64 )); then
      TF_CTX="${APEX_MAX_CONTEXT:-65536}"
    elif [[ "${APEX_EXCLUSIVE_SWAP:-1}" == "1" ]]; then
      TF_CTX="${APEX_MAX_CONTEXT:-49152}"
    elif [[ "$SPLASH_VER" == 1.7.<4-> || "$SPLASH_VER" == 1.<8->.* || "$SPLASH_VER" == <2->.* ]]; then
      TF_CTX="${APEX_MAX_CONTEXT:-49152}"
    else
      TF_CTX="${APEX_MAX_CONTEXT:-32768}"
    fi
    SPLASH_MODEL_DIR=""
    for m_cand in "$DATA_DIR/models/inkling-2-mini-nvfp4" "$HOME/.cache/kapitsa/models/inkling-2-mini-nvfp4"; do
      [[ -f "$m_cand/config.json" ]] && SPLASH_MODEL_DIR="$m_cand" && break
    done
    if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -q "Inkling-2-Mini"; then
      print -r -- "[stack] Splash ${SPLASH_VER} already healthy on :$BACKEND_PORT"
    else
      prepare_port "$BACKEND_PORT"
      INK_ECO_ARGS=()
      if (( RAM_GB < 64 )); then
        if [[ "${APEX_EXCLUSIVE_SWAP:-1}" == "1" ]]; then
          INK_ECO_ARGS=(--kv-format int8 --idle-release off --max-cache-disk 0)
        else
          INK_ECO_ARGS=(--kv-format int8 --idle-release 30s --max-cache-disk 0)
        fi
      fi
      INK_STRICT_ARGS=()
      if [[ "${APEX_SPLASH_STRICT_THINKING:-1}" != "0" && ( "$SPLASH_VER" == 1.7.<8-> || "$SPLASH_VER" == 1.<8->.* || "$SPLASH_VER" == <2->.* ) ]]; then
        INK_STRICT_ARGS=(--strict-thinking)
      fi
      print -r -- "[stack] Starting Splash ${SPLASH_VER} (${CPU_BRAND} · ${TF_PAR}L · ctx=${TF_CTX} · DFlash2 + Vision${INK_STRICT_ARGS:+ · strict-thinking}) on :$BACKEND_PORT..."
      (
        cd "$SPLASH_DIR" && exec nohup "$SPLASH_DIR/python/bin/python3" -m install.launcher serve \
          --model "$BACKEND_MODEL" \
          --model-dir "$SPLASH_MODEL_DIR" \
          --draft-model "$INK_DRAFT" \
          --offline --host 127.0.0.1 --port "$BACKEND_PORT" \
          --max-context "$TF_CTX" --max-concurrent-requests "$TF_PAR" \
          "${INK_ECO_ARGS[@]}" "${INK_STRICT_ARGS[@]}" --verify-rows all --decode-share 1.0 --no-webui
      ) < /dev/null > "$LOG_DIR/splash-$BACKEND_PORT.log" 2>&1 &
      record_worker "$BACKEND_PORT" "$!"
      for _ in {1..45}; do
        curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -q "Inkling-2-Mini" && break
        sleep 1
      done
    fi
  fi

  USE_48GB_SPEC="1"
  if (( RAM_GB < 64 )) && [[ "${APEX_48GB_SPECIALIST:-0}" != "1" ]]; then
    USE_48GB_SPEC="0"
    print -r -- "[stack] 48GB Eco-VRAM: Mono-Inkling v5.4 (3L · 49K · Eco48-Cascade) active — skipping Qwen3.8-27B specialist (set APEX_48GB_SPECIALIST=1 to enable Exclusive-Swap)."
  fi
  if [[ "$USE_48GB_SPEC" == "0" ]]; then
    :
  elif curl -fsS -m 2 "http://127.0.0.1:$SPEC_PORT/v1/models" 2>/dev/null | grep -q "$SPEC_MODEL"; then
    print -r -- "[stack] Qwen3.8-27B Q4/G64 Specialist already healthy on :$SPEC_PORT"
  else
    # On <= 48 GB Macs with Exclusive-Swap, release Primary weights (~45 ms) before booting Specialist
    # so both engines NEVER overlap in Metal during startup calibration.
    if (( RAM_GB < 64 )) && [[ "${APEX_EXCLUSIVE_SWAP:-1}" == "1" ]]; then
      curl -fsS -m 10 -X POST "http://127.0.0.1:$BACKEND_PORT/v1/memory/release" -H "Content-Type: application/json" -d '{}' >/dev/null 2>&1 || true
    fi
    prepare_port "$SPEC_PORT"
    SPLASH_SPEC_RT=""
    SPLASH_SPEC_VER="1.7.8"
    for sp_cand in \
      "$NEXTLM_CAND/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
      "$DATA_DIR/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
      "$RUNTIME_ROOT/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
      "$NEXTLM_CAND/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
      "$NEXTLM_CAND/.runtime/splash-1.7.7" \
      "$NEXTLM_CAND/.runtime/splash-1.7.3" \
      "$NEXTLM_CAND/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26"; do
      if [[ -x "$sp_cand/engine/splash" && -x "$sp_cand/python/bin/python3" ]]; then
        SPLASH_SPEC_RT="$sp_cand"
        if [[ "$sp_cand" == *"1.7.8"* ]]; then
          SPLASH_SPEC_VER="1.7.8"
        elif [[ "$sp_cand" == *"1.7.7"* ]]; then
          SPLASH_SPEC_VER="1.7.7"
        else
          SPLASH_SPEC_VER="1.7.3"
        fi
        break
      fi
    done
    SPEC_ENGINE="${APEX_SPECIALIST_ENGINE:-}"
    if [[ -z "$SPEC_ENGINE" ]]; then
      if [[ "$USE_EXL3_PRIMARY" == "1" ]]; then
        SPEC_ENGINE="tensorfold"
      elif [[ -n "$SPLASH_SPEC_RT" && -f "$NEXTLM_CAND/scripts/serve_qwen38_splash.py" ]]; then
        SPEC_ENGINE="splash"
      else
        SPEC_ENGINE="tensorfold"
      fi
    fi
    if [[ "$SPEC_ENGINE" == "splash" ]]; then
      SPLASH_SPEC_RT="${SPLASH_SPEC_RT:-$NEXTLM_CAND/.runtime/splash-1.7.3}"
      IDLE_REL_ARGS=()
      if (( SPEC_IDLE_UNLOAD > 0 )); then
        IDLE_REL_ARGS=(--idle-release "${SPEC_IDLE_UNLOAD}s")
      else
        IDLE_REL_ARGS=(--idle-release off)
      fi
      print -r -- "[stack] Starting Qwen3.8-27B Q4/G64 Specialist via Splash ${SPLASH_SPEC_VER} (1L · ctx=${SPEC_CTX} · text-only · int8-KV · ANE-FFN · idle-release=${SPEC_IDLE_UNLOAD}s) on :$SPEC_PORT..."
      PREP_SPEC_JSON="$(PYTHONPATH="$SPLASH_SPEC_RT" "$SPLASH_SPEC_RT/python/bin/python3" "$NEXTLM_CAND/scripts/serve_qwen38_splash.py" --variant q4g64 --language-only --prepare-only)"
      PREP_SPEC_DIR="$(print -r -- "$PREP_SPEC_JSON" | "$SPLASH_SPEC_RT/python/bin/python3" -c 'import sys,json; print(json.load(sys.stdin)["model"])')"
      env PYTHONPATH="$SPLASH_SPEC_RT" nohup "$SPLASH_SPEC_RT/python/bin/python3" -P -m server.server "$PREP_SPEC_DIR" \
        --model mlx-community/Qwen3.8-27B-4bit \
        --served-model-name "$SPEC_MODEL" --announce-served-name \
        --binary "$SPLASH_SPEC_RT/engine/splash" \
        --host 127.0.0.1 --port "$SPEC_PORT" \
        --max-context "$SPEC_CTX" --max-concurrent-requests 1 \
        --kv-format int8 --state-format bf16 --verify-rows all \
        --default-reasoning-effort none --max-cache-disk 0 "${IDLE_REL_ARGS[@]}" --no-webui \
        < /dev/null > "$LOG_DIR/splash-qwen27b-$SPEC_PORT.log" 2>&1 &
      record_worker "$SPEC_PORT" "$!"
    else
      SPEC_CACHE_GIB="${APEX_SPEC_PROMPT_CACHE_GIB:-$( (( RAM_GB >= 96 )) && print 8 || print 0.5 )}"
      TF_SPEC_GUARDS=()
      TF_SPEC_HELP="$("$TF_QWEN_BIN" serve --help 2>&1 || true)"
      if [[ "${APEX_TF_LOOP_GUARD:-1}" != "0" && "$TF_SPEC_HELP" == *"--loop-guard"* ]]; then
        TF_SPEC_GUARDS+=(--loop-guard)
      fi
      if [[ "${APEX_TF_TOOL_THINK_CLOSE:-1}" != "0" && "$TF_SPEC_HELP" == *"--tool-think-close"* ]]; then
        TF_SPEC_GUARDS+=(--tool-think-close)
      fi
      print -r -- "[stack] Starting Qwen3.8-27B Q4/G64 Specialist via TensorFold (1L · ctx=${SPEC_CTX} · cache=${SPEC_CACHE_GIB}GiB · idle-unload=${SPEC_IDLE_UNLOAD}s · DFlash2 ${TF_SPEC_GUARDS[*]}) on :$SPEC_PORT..."
      env TENSORFOLD_MEMORY_PRESSURE=0 nohup "$TF_QWEN_BIN" serve \
        "${QWEN_OPT2_DIR:-$(ls -d "$NEXTLM_CAND/output/mtplx/models/Qwen3.8-27B-Q4G64-NextLM" "$HOME"/.cache/huggingface/hub/models--mlx-community--Qwen3.8-27B-4bit/snapshots/* 2>/dev/null | head -n 1)}" \
        --host 127.0.0.1 --port "$SPEC_PORT" \
        --name "$SPEC_MODEL" \
        --drafter "$QWEN_DRAFT" --drafter-bits 4 \
        --parallel 1 --context "$SPEC_CTX" --prompt-cache-gib "$SPEC_CACHE_GIB" --keep-warm 0 --idle-unload "$SPEC_IDLE_UNLOAD" --max-tokens 16384 "${TF_SPEC_GUARDS[@]}" --no-update-check \
        < /dev/null > "$LOG_DIR/tensorfold-qwen27b-$SPEC_PORT.log" 2>&1 &
      record_worker "$SPEC_PORT" "$!"
    fi
    for _ in {1..120}; do
      curl -fsS -m 2 "http://127.0.0.1:$SPEC_PORT/v1/models" 2>/dev/null | grep -q "$SPEC_MODEL" && break
      sleep 1
    done
    # On <= 48 GB Macs with Exclusive-Swap, immediately release Specialist weights (<0.5 GiB idle) so Primary owns 100% of Metal!
    if (( RAM_GB < 64 )) && [[ "${APEX_EXCLUSIVE_SWAP:-1}" == "1" ]]; then
      curl -fsS -m 10 -X POST "http://127.0.0.1:$SPEC_PORT/v1/memory/release" -H "Content-Type: application/json" -d '{}' >/dev/null 2>&1 || true
      print -r -- "[stack] Exclusive-Swap: released Qwen3.8-27B weights (<0.5 GiB idle until on-demand rescue)."
    fi
  fi

  # Default-auto Qwen4-35B-A3B + RadixArk/DFlash2 via Splash 1.7.8 (fallback 1.7.7) with StateTier (fp32 running + int8 cached).
  # Set APEX_QWEN4_PRESET=eco48|iq3_xxs to select ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS (-10.7 GB GPU VRAM, +5.4% DFlash2 tok/s).
  # Auto-enabled only on >= 96 GB Macs; on <= 48 GB Macs, co-launching a 3rd large model causes Metal OOM/swap.
  QWEN4_FAST_READY="0"
  QWEN4_PORT="${APEX_QWEN4_PORT:-18970}"
  QWEN4_PRESET="${APEX_QWEN4_PRESET:-auto}"
  if [[ -n "${APEX_QWEN4_MODEL:-}" ]]; then
    QWEN4_MODEL="$APEX_QWEN4_MODEL"
  elif [[ "$QWEN4_PRESET" == "eco48" || "$QWEN4_PRESET" == "iq3_xxs" || "$QWEN4_PRESET" == "gsq_rco" ]]; then
    QWEN4_MODEL="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS"
  else
    QWEN4_MODEL="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"
  fi
  if (( RAM_GB >= 96 )); then
    QWEN4_MODE="${APEX_QWEN4_FAST:-auto}"
  else
    QWEN4_MODE="${APEX_QWEN4_FAST:-0}"
  fi
  if [[ "$QWEN4_MODE" != "0" && "$QWEN4_MODE" != "false" && "$QWEN4_MODE" != "no" ]]; then
    SPLASH_Q4_RT=""
    SPLASH_Q4_VER="1.7.8"
    for sq_cand in \
      "$NEXTLM_CAND/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
      "$DATA_DIR/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
      "$RUNTIME_ROOT/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
      "$NEXTLM_CAND/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
      "$DATA_DIR/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
      "$RUNTIME_ROOT/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26"; do
      if [[ -x "$sq_cand/engine/splash" && -x "$sq_cand/python/bin/python3" ]]; then
        SPLASH_Q4_RT="$sq_cand"
        [[ "$sq_cand" == *"1.7.7"* ]] && SPLASH_Q4_VER="1.7.7"
        break
      fi
    done
    if [[ -n "$SPLASH_Q4_RT" ]]; then
      QWEN4_INSTALLED="0"
      Q4_LINK="$(cd "$SPLASH_Q4_RT" && "$SPLASH_Q4_RT/python/bin/python3" -m install.models --model "$QWEN4_MODEL" --language-only link 2>/dev/null || true)"
      [[ -n "$Q4_LINK" && -e "$Q4_LINK" ]] && QWEN4_INSTALLED="1"
      if curl -fsS -m 2 "http://127.0.0.1:$QWEN4_PORT/v1/models" 2>/dev/null | grep -qi "Qwen4"; then
        print -r -- "[stack] Qwen4-35B-A3B Fast Backend already healthy on :$QWEN4_PORT"
        QWEN4_FAST_READY="1"
      elif [[ "$QWEN4_INSTALLED" == "1" ]]; then
        prepare_port "$QWEN4_PORT"
        Q4_CONC="${APEX_QWEN4_LANES:-$(( RAM_GB >= 96 ? 8 : 4 ))}"
        Q4_CTX="${APEX_QWEN4_CONTEXT:-32768}"
        Q4_STATE_FMT="${APEX_QWEN4_STATE_FORMAT:-fp32}"
        Q4_CACHED_STATES="${APEX_QWEN4_CACHED_STATES:-int8}"
        if (( RAM_GB >= 96 )); then
          Q4_HW_ARGS=(--ple-memory off --expert-memory off --activations auto --verify-rows auto --idle-release off)
        else
          Q4_HW_ARGS=(--ple-memory 2G --expert-memory off --activations bf16 --verify-rows all --idle-release 12s)
        fi
        print -r -- "[stack] Starting Qwen4-35B-A3B Fast Backend via Splash ${SPLASH_Q4_VER} (${Q4_CONC}L · ctx=${Q4_CTX} · StateTier=${Q4_STATE_FMT}/${Q4_CACHED_STATES} · DFlash2 · thinking=off) on :$QWEN4_PORT..."
        (
          cd "$SPLASH_Q4_RT" && exec nohup "$SPLASH_Q4_RT/python/bin/python3" -u -m install.launcher serve \
            --model "$QWEN4_MODEL" --language-only --offline \
            --host 127.0.0.1 --port "$QWEN4_PORT" \
            --max-context "$Q4_CTX" --max-concurrent-requests "$Q4_CONC" \
            --kv-format int8 --state-format "$Q4_STATE_FMT" --cached-states "$Q4_CACHED_STATES" --reasoning-effort none \
            --max-cache-disk 0 --no-webui "${Q4_HW_ARGS[@]}"
        ) < /dev/null > "$LOG_DIR/splash-qwen4-$QWEN4_PORT.log" 2>&1 &
        record_worker "$QWEN4_PORT" "$!"
        for _ in {1..90}; do
          if curl -fsS -m 2 "http://127.0.0.1:$QWEN4_PORT/v1/models" 2>/dev/null | grep -qi "Qwen4"; then
            QWEN4_FAST_READY="1"
            break
          fi
          sleep 1
        done
      elif [[ "$QWEN4_MODE" == "1" || "$QWEN4_MODE" == "true" ]]; then
        print -u2 "[stack] Warning: APEX_QWEN4_FAST=1 requested but ${QWEN4_MODEL} is not installed locally in Splash ${SPLASH_Q4_VER}; falling back to ${CLOVER_MODEL}."
      fi
    elif [[ "$QWEN4_MODE" == "1" || "$QWEN4_MODE" == "true" ]]; then
      print -u2 "[stack] Warning: APEX_QWEN4_FAST=1 requested but Splash 1.7.8/1.7.7 runtime not found; falling back to ${CLOVER_MODEL}."
    fi
  fi

  HAS_PHOTON_JEV="0"
  if [[ -f "$RUNTIME_ROOT/assets/photon_jev/model.safetensors" || -f "$RUNTIME_ROOT/output/photon_jev/model.safetensors" ]]; then
    HAS_PHOTON_JEV="1"
  fi
  SKIP_SMALL_FAST_ON_48GB="0"
  if (( RAM_GB < 96 )) && [[ "$QWEN4_FAST_READY" != "1" && "$HAS_PHOTON_JEV" == "1" && "${APEX_FORCE_4B_ROUTER:-0}" != "1" ]]; then
    SKIP_SMALL_FAST_ON_48GB="1"
    print -r -- "[stack] 48GB Eco-VRAM: skipping 5 GiB ${CLOVER_MODEL} Kapitsa server (PHOTON-JEV 9 MB handles routing; warm Inkling handles Tier-0)."
  fi

  if [[ "$QWEN4_FAST_READY" != "1" && "$SKIP_SMALL_FAST_ON_48GB" != "1" ]] && ! curl -fsS -m 2 "http://127.0.0.1:$CLOVER_PORT/v1/models" >/dev/null 2>&1; then
    KAP_BIN=""
    for kb in "$NEXTLM_CAND/.runtime/kapitsa-0.2.40/bin/kapitsa" "$NEXTLM_CAND/.runtime/kapitsa-0.2.39/bin/kapitsa"; do
      [[ -x "$kb" ]] && KAP_BIN="$kb" && break
    done
    KAP_MODEL_DIR="$NEXTLM_CAND/output/models/qwen35-4b-mlx4-dflash"
    if [[ "$CLOVER_MODEL" == "qwen35-9b" && -d "$NEXTLM_CAND/output/models/qwen35-9b-mlx4-dflash" ]]; then
      KAP_MODEL_DIR="$NEXTLM_CAND/output/models/qwen35-9b-mlx4-dflash"
    fi
    if [[ -n "$KAP_BIN" && -d "$KAP_MODEL_DIR" ]]; then
      prepare_port "$CLOVER_PORT"
      print -r -- "[stack] Starting ${CLOVER_MODEL} JEV Router on :$CLOVER_PORT..."
      nohup "$KAP_BIN" serve \
        --model "$KAP_MODEL_DIR" \
        --model-id "$CLOVER_MODEL" --private --local --host 127.0.0.1 --port "$CLOVER_PORT" \
        --context 32768 --slots 4 --profile fast \
        --dflash "$KAP_MODEL_DIR/dflash2" \
        < /dev/null > "$LOG_DIR/kapitsa-jev-$CLOVER_PORT.log" 2>&1 &
      record_worker "$CLOVER_PORT" "$!"
      for _ in {1..25}; do
        curl -fsS -m 2 "http://127.0.0.1:$CLOVER_PORT/v1/models" >/dev/null 2>&1 && break
        sleep 1
      done
    fi
  fi

  # Optional Qwen3.8-Flash-Next 125B-A6B (4bpw Sushi) for 128 GB Max-IQ (specialist) or Council (accent)
  # Skip auto-launching 64 GB Flash-125B when Qwen4 Triad (80 GB) is active unless APEX_128GB_MODE was set explicitly.
  if [[ ("$MODE_128" == "maxiq" || "$MODE_128" == "council") && ("$QWEN4_FAST_READY" != "1" || -n "${APEX_128GB_MODE:-}") ]] && [[ -x "$SUSHI_BIN" && -d "$FLASH125_MODEL_DIR" ]]; then
    if ! curl -fsS -m 2 "http://127.0.0.1:$FLASH125_PORT/v1/models" >/dev/null 2>&1; then
      prepare_port "$FLASH125_PORT"
      print -r -- "[stack] Starting Qwen3.8-Flash-Next 125B 4bpw (Sushi MTP) on :$FLASH125_PORT..."
      nohup "$SUSHI_BIN" serve --model "$FLASH125_MODEL_DIR" --model-id "$FLASH125_MODEL" \
        --host 127.0.0.1 --port "$FLASH125_PORT" --context 65536 \
        < /dev/null > "$LOG_DIR/sushi-flash125b-$FLASH125_PORT.log" 2>&1 &
      record_worker "$FLASH125_PORT" "$!"
      for _ in {1..60}; do
        curl -fsS -m 2 "http://127.0.0.1:$FLASH125_PORT/v1/models" >/dev/null 2>&1 && break
        sleep 1
      done
    fi
  fi

  export APEX_MAX_CONTEXT="$TF_CTX"
  export APEX_SPECIALIST_MAX_CONTEXT="$SPEC_CTX"
  export APEX_V4_ENABLED="${APEX_V4_ENABLED:-1}"
  if [[ "$QWEN4_FAST_READY" == "1" ]]; then
    export APEX_FAST_SWARM_ALLOW="${APEX_FAST_SWARM_ALLOW:-1}"
    export APEX_AGGRESSIVE_CASCADE_EXIT="${APEX_AGGRESSIVE_CASCADE_EXIT:-0}"
    FAST_BACKEND_ARGS=(--fast-backend-url "http://127.0.0.1:$QWEN4_PORT" --fast-backend-model "$QWEN4_MODEL")
  elif [[ "$SKIP_SMALL_FAST_ON_48GB" == "1" ]]; then
    export APEX_FAST_SWARM_ALLOW="${APEX_FAST_SWARM_ALLOW:-0}"
    FAST_BACKEND_ARGS=()
  else
    export APEX_FAST_SWARM_ALLOW="${APEX_FAST_SWARM_ALLOW:-0}"
    FAST_BACKEND_ARGS=(--fast-backend-url "http://127.0.0.1:$CLOVER_PORT" --fast-backend-model "$CLOVER_MODEL")
  fi
  export APEX_TURBO_DIRECT_PRIMARY="${APEX_TURBO_DIRECT_PRIMARY:-1}"
  if [[ "$QWEN4_FAST_READY" == "1" ]]; then
    # Zero-GPU-Contention sequential waves: avoids 4x Metal bandwidth thrashing across 3 co-resident models
    export APEX_PARALLEL_SPECIALIST="${APEX_PARALLEL_SPECIALIST:-0}"
  elif (( RAM_GB >= 96 )); then
    export APEX_PARALLEL_SPECIALIST="${APEX_PARALLEL_SPECIALIST:-1}"
  else
    export APEX_PARALLEL_SPECIALIST="${APEX_PARALLEL_SPECIALIST:-0}"
  fi
  if [[ "$USE_48GB_SPEC" == "0" ]]; then
    SPECIALIST_BACKEND_ARGS=()
  elif [[ "$MODE_128" == "maxiq" ]] && curl -fsS -m 2 "http://127.0.0.1:$FLASH125_PORT/v1/models" >/dev/null 2>&1; then
    export APEX_SPECIALIST_MAX_CONTEXT="65536"
    SPECIALIST_BACKEND_ARGS=(--specialist-backend-url "http://127.0.0.1:$FLASH125_PORT" --specialist-backend-model "$FLASH125_MODEL")
  else
    SPECIALIST_BACKEND_ARGS=(--specialist-backend-url "http://127.0.0.1:$SPEC_PORT" --specialist-backend-model "$SPEC_MODEL")
    if [[ "$MODE_128" == "council" ]] && curl -fsS -m 2 "http://127.0.0.1:$FLASH125_PORT/v1/models" >/dev/null 2>&1; then
      export APEX_ACCENT_MAX_CONTEXT="65536"
      ACCENT_BACKEND_ARGS=(--accent-backend-url "http://127.0.0.1:$FLASH125_PORT" --accent-backend-model "$FLASH125_MODEL")
    fi
  fi
  DEEP_LANES="${APEX_DEEP_LANES:-$(( RAM_GB >= 64 ? 8 : 4 ))}"
  TOOL_LANES="${APEX_TOOL_LANES:-$(( RAM_GB >= 64 ? 6 : 4 ))}"
fi

# First-class Qwen4-35B-A3B Primary + optional Cross-Family Exclusive-Swap (Inkling-2-Mini NVFP4 Specialist)
# Certified 48 GB Eco-VRAM profile: ~20.2 GiB active RAM (--ple-memory 2G, 8L @ 64K, Selective-Think, 0 claim_wait)
if [[ "$ENGINE" == "qwen4" || "$ENGINE" == "qwen4_xswap" ]]; then
  PROXY_ENGINE_ARG="splash"
  BACKEND_PORT="${APEX_BACKEND_PORT:-18970}"
  SPEC_PORT="${APEX_SPECIALIST_PORT:-18888}"
  NEXTLM_Q4_ROOT=""
  for nr in "${RUNTIME_ROOT:h}" "$HOME/Documents/next-lm_v1.0" "$HOME/next-lm_v1.0"; do
    if [[ -d "$nr/runtime/splash-1.7.8" || -d "$nr/runtime/splash-1.7.7" ]]; then
      NEXTLM_Q4_ROOT="$nr"
      break
    fi
  done
  SPLASH_Q4_RT=""
  SPLASH_Q4_VER="1.7.8"
  for sq_cand in \
    "${NEXTLM_Q4_ROOT:+$NEXTLM_Q4_ROOT/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26}" \
    "$DATA_DIR/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "${NEXTLM_Q4_ROOT:+$NEXTLM_Q4_ROOT/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26}" \
    "$DATA_DIR/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.7/splash-1.7.7-arm64-macos26"; do
    if [[ -n "$sq_cand" && -x "$sq_cand/engine/splash" && -x "$sq_cand/python/bin/python3" ]]; then
      SPLASH_Q4_RT="$sq_cand"
      [[ "$sq_cand" == *"1.7.7"* ]] && SPLASH_Q4_VER="1.7.7"
      break
    fi
  done
  if [[ -z "$SPLASH_Q4_RT" ]]; then
    print -u2 "[stack] Splash 1.7.8/1.7.7 runtime not found for ENGINE=$ENGINE."
    exit 1
  fi
  BACKEND_MODEL="${APEX_QWEN4_MODEL:-}"
  QWEN4_PRESET="${APEX_QWEN4_PRESET:-auto}"
  if [[ -z "$BACKEND_MODEL" && ( "$QWEN4_PRESET" == "eco48" || "$QWEN4_PRESET" == "iq3_xxs" || "$QWEN4_PRESET" == "gsq_rco" ) ]]; then
    BACKEND_MODEL="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS"
  fi
  Q4_LINK=""
  if [[ -n "$BACKEND_MODEL" ]]; then
    Q4_LINK="$(cd "$SPLASH_Q4_RT" && "$SPLASH_Q4_RT/python/bin/python3" -m install.models --model "$BACKEND_MODEL" --language-only link 2>/dev/null || true)"
  else
    if (( RAM_GB < 64 )); then
      Q4_CANDS=("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS" "unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL" "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL")
    else
      Q4_CANDS=("unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL" "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL" "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS")
    fi
    for cand_q4 in "${Q4_CANDS[@]}"; do
      cand_link="$(cd "$SPLASH_Q4_RT" && "$SPLASH_Q4_RT/python/bin/python3" -m install.models --model "$cand_q4" --language-only link 2>/dev/null || true)"
      if [[ -n "$cand_link" && -e "$cand_link" ]]; then
        BACKEND_MODEL="$cand_q4"
        Q4_LINK="$cand_link"
        break
      fi
    done
  fi
  if [[ -z "$BACKEND_MODEL" || -z "$Q4_LINK" || ! -e "$Q4_LINK" ]]; then
    print -u2 "[stack] Qwen4-35B-A3B GGUF (IQ3_XXS, UD-Q6_K_XL or UD-Q4_K_XL) not installed in Splash ${SPLASH_Q4_VER}."
    exit 1
  fi
  Q4_CTX="${APEX_MAX_CONTEXT:-65536}"
  Q4_CONC="${APEX_SPLASH_LANES:-8}"
  Q4_STATE_FMT="${APEX_QWEN4_STATE_FORMAT:-fp32}"
  Q4_CACHED_STATES="${APEX_QWEN4_CACHED_STATES:-int8}"
  Q4_PLE="${APEX_QWEN4_PLE_MEMORY:-$(( RAM_GB >= 96 ? 0 : 1 ))}"
  Q4_PLE_ARG=(--ple-memory 2G)
  [[ "$Q4_PLE" == "0" || "$Q4_PLE" == "off" ]] && Q4_PLE_ARG=(--ple-memory off)
  [[ "$Q4_PLE" != "0" && "$Q4_PLE" != "1" && "$Q4_PLE" != "off" ]] && Q4_PLE_ARG=(--ple-memory "$Q4_PLE")
  if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -qi "Qwen4"; then
    print -r -- "[stack] Qwen4-35B-A3B Primary already healthy on :$BACKEND_PORT ($BACKEND_MODEL)"
  else
    prepare_port "$BACKEND_PORT"
    print -r -- "[stack] Starting Qwen4-35B-A3B Primary via Splash ${SPLASH_Q4_VER} (${Q4_CONC}L · ctx=${Q4_CTX} · ${Q4_PLE_ARG[*]} · StateTier=${Q4_STATE_FMT}/${Q4_CACHED_STATES} · Selective-Think) on :$BACKEND_PORT..."
    env PYTHONPATH="$SPLASH_Q4_RT" nohup "$SPLASH_Q4_RT/python/bin/python3" -u -P -m server.server "$Q4_LINK" \
      --model "$BACKEND_MODEL" \
      --binary "$SPLASH_Q4_RT/engine/splash" \
      --host 127.0.0.1 --port "$BACKEND_PORT" \
      --max-context "$Q4_CTX" --max-concurrent-requests "$Q4_CONC" \
      "${Q4_PLE_ARG[@]}" --expert-memory off \
      --kv-format int8 --state-format "$Q4_STATE_FMT" --cached-states "$Q4_CACHED_STATES" \
      --idle-release off --max-cache-disk 0 \
      --default-reasoning-effort none --activations auto --no-webui \
      < /dev/null > "$LOG_DIR/splash-qwen4-primary-$BACKEND_PORT.log" 2>&1 &
    record_worker "$BACKEND_PORT" "$!"
    for _ in {1..120}; do
      curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -qi "Qwen4" && break
      sleep 1
    done
  fi
  export APEX_MAX_CONTEXT="$Q4_CTX"
  export APEX_ECO48_CASCADE="${APEX_ECO48_CASCADE:-1}"
  export APEX_PHOTON_PERTURB_CACHE_SAFE="${APEX_PHOTON_PERTURB_CACHE_SAFE:-1}"
  export APEX_AGGRESSIVE_CASCADE_EXIT="${APEX_AGGRESSIVE_CASCADE_EXIT:-0}"
  DEEP_LANES="${APEX_DEEP_LANES:-8}"
  TOOL_LANES="${APEX_TOOL_LANES:-6}"
  # Optional Cross-Family Exclusive-Swap Specialist: Inkling-2-Mini NVFP4 (peak <= 21 GiB RAM via POST /v1/memory/release)
  XSWAP_SPEC="${APEX_QWEN4_XSWAP:-$( [[ "$ENGINE" == "qwen4_xswap" ]] && print 1 || print auto )}"
  INK_SPEC_DIR=""
  for m_cand in "$DATA_DIR/models/inkling-2-mini-nvfp4" "$HOME/.cache/kapitsa/models/inkling-2-mini-nvfp4"; do
    [[ -f "$m_cand/config.json" ]] && INK_SPEC_DIR="$m_cand" && break
  done
  SPLASH_INK_RT=""
  SPLASH_INK_VER="1.7.8"
  for sp_cand in \
    "$DATA_DIR/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "${RUNTIME_ROOT:h}/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "$HOME/next-lm_v1.0/runtime/splash-1.7.8/splash-1.7.8-arm64-macos26" \
    "$DATA_DIR/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "${RUNTIME_ROOT:h}/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "$HOME/next-lm_v1.0/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26"; do
    if [[ -x "$sp_cand/python/bin/python3" ]]; then
      SPLASH_INK_RT="$sp_cand"
      [[ "$sp_cand" == *"1.7.3"* ]] && SPLASH_INK_VER="1.7.3"
      break
    fi
  done
  if [[ "$XSWAP_SPEC" != "0" && "$XSWAP_SPEC" != "false" && -n "$INK_SPEC_DIR" && -n "$SPLASH_INK_RT" ]]; then
    INK_SPEC_CTX="${APEX_SPECIALIST_MAX_CONTEXT:-49152}"
    INK_SPEC_DRAFT="$(ls -d "$HOME"/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/* 2>/dev/null | tail -n 1 || true)"
    INK_SPEC_STRICT_ARGS=()
    if [[ "${APEX_SPLASH_STRICT_THINKING:-1}" != "0" && ( "$SPLASH_INK_VER" == 1.7.<8-> || "$SPLASH_INK_VER" == 1.<8->.* || "$SPLASH_INK_VER" == <2->.* ) ]]; then
      INK_SPEC_STRICT_ARGS=(--strict-thinking)
    fi
    if ! curl -fsS -m 2 "http://127.0.0.1:$SPEC_PORT/v1/models" 2>/dev/null | grep -q "Inkling-2-Mini"; then
      if (( RAM_GB < 64 )); then
        curl -fsS -m 10 -X POST "http://127.0.0.1:$BACKEND_PORT/v1/memory/release" -H "Content-Type: application/json" -d {} >/dev/null 2>&1 || true
      fi
      prepare_port "$SPEC_PORT"
      print -r -- "[stack] Starting Inkling-2-Mini NVFP4 Cross-Family Specialist via Splash ${SPLASH_INK_VER} (Exclusive-Swap · 2L · ctx=${INK_SPEC_CTX}${INK_SPEC_STRICT_ARGS:+ · strict-thinking}) on :$SPEC_PORT..."
      (
        cd "$SPLASH_INK_RT" && exec nohup "$SPLASH_INK_RT/python/bin/python3" -m install.launcher serve \
          --model "thinkingmachines/Inkling-2-Mini" \
          --model-dir "$INK_SPEC_DIR" \
          ${INK_SPEC_DRAFT:+--draft-model "$INK_SPEC_DRAFT"} \
          "${INK_SPEC_STRICT_ARGS[@]}" \
          --offline --host 127.0.0.1 --port "$SPEC_PORT" \
          --max-context "$INK_SPEC_CTX" --max-concurrent-requests 2 \
          --kv-format int8 --idle-release off --max-cache-disk 0 \
          --verify-rows all --decode-share 1.0 --no-webui
      ) < /dev/null > "$LOG_DIR/splash-inkling-spec-$SPEC_PORT.log" 2>&1 &
      record_worker "$SPEC_PORT" "$!"
      for _ in {1..60}; do
        curl -fsS -m 2 "http://127.0.0.1:$SPEC_PORT/v1/models" 2>/dev/null | grep -q "Inkling-2-Mini" && break
        sleep 1
      done
    fi
    if (( RAM_GB < 64 )); then
      curl -fsS -m 10 -X POST "http://127.0.0.1:$SPEC_PORT/v1/memory/release" -H "Content-Type: application/json" -d {} >/dev/null 2>&1 || true
      export APEX_EXCLUSIVE_SWAP="${APEX_EXCLUSIVE_SWAP:-1}"
      export APEX_PARALLEL_SPECIALIST="${APEX_PARALLEL_SPECIALIST:-0}"
    fi
    export APEX_SPECIALIST_MAX_CONTEXT="$INK_SPEC_CTX"
    SPECIALIST_BACKEND_ARGS=(--specialist-backend-url "http://127.0.0.1:$SPEC_PORT" --specialist-backend-model "thinkingmachines/Inkling-2-Mini")
  fi
fi

JEV_ROUTER_ARGS=()
if [[ -n "${APEX_JEV_ROUTER_URL:-}" ]]; then
  JEV_ROUTER_ARGS+=(--jev-router-url "$APEX_JEV_ROUTER_URL")
elif [[ "$ENGINE" == "splash" || "$ENGINE" == "hybrid" || "$ENGINE" == "option2" || "$ENGINE" == "tensorfold_dual" || "$ENGINE" == "v52" || "$ENGINE" == "qwen4" || "$ENGINE" == "qwen4_xswap" ]]; then
  # Prefer local MLX PHOTON-JEV (<2 ms, 9 MB, death-spiral detector) when trained checkpoint is present; fallback to self openai_1tok
  if [[ -z "${APEX_JEV_MODE:-}" ]] && ([[ -f "$RUNTIME_ROOT/assets/photon_jev/model.safetensors" ]] || [[ -f "$RUNTIME_ROOT/output/photon_jev/model.safetensors" ]]); then
    JEV_ROUTER_ARGS+=(--jev-router-url self --jev-mode photon)
  else
    JEV_ROUTER_ARGS+=(--jev-router-url self --jev-mode openai_1tok)
  fi
fi
[[ -n "${APEX_JEV_POLICY:-}" ]] && JEV_ROUTER_ARGS+=(--jev-policy "$APEX_JEV_POLICY")
[[ -n "${APEX_JEV_MODE:-}" ]] && JEV_ROUTER_ARGS+=(--jev-mode "$APEX_JEV_MODE")

# Extract expected auxiliary backend URLs & runtime profile for strict proxy reuse check
EXPECTED_FAST_URL=""
EXPECTED_SPEC_URL=""
EXPECTED_ACCENT_URL=""
(( ${#FAST_BACKEND_ARGS[@]} >= 2 )) && EXPECTED_FAST_URL="${FAST_BACKEND_ARGS[2]}"
(( ${#SPECIALIST_BACKEND_ARGS[@]} >= 2 )) && EXPECTED_SPEC_URL="${SPECIALIST_BACKEND_ARGS[2]}"
(( ${#ACCENT_BACKEND_ARGS[@]} >= 2 )) && EXPECTED_ACCENT_URL="${ACCENT_BACKEND_ARGS[2]}"
export APEX_ACTIVE_QWEN4_FAST="${QWEN4_MODE:-${APEX_QWEN4_FAST:-auto}}"
export APEX_ACTIVE_128GB_MODE="${MODE_128:-${APEX_128GB_MODE:-}}"

proxy_matches_config() {
  local health_json
  health_json="$(curl -fsS -m 2 "http://127.0.0.1:$PROXY_PORT/health" 2>/dev/null || true)"
  [[ -n "$health_json" ]] || return 1
  "$PROXY_PY" - "$health_json"     "$PROXY_ENGINE_ARG" "http://127.0.0.1:$BACKEND_PORT" "$BACKEND_MODEL"     "$EXPECTED_FAST_URL" "$EXPECTED_SPEC_URL" "$EXPECTED_ACCENT_URL"     "$DEEP_LANES" "$TOOL_LANES" "${ECO_MODE:-0}"     "$APEX_ACTIVE_QWEN4_FAST" "$APEX_ACTIVE_128GB_MODE" <<'CHK_PY'
import json, sys
try:
    h = json.loads(sys.argv[1])
except Exception:
    sys.exit(1)
(
    exp_eng, exp_url, exp_model,
    exp_fast, exp_spec, exp_acc,
    exp_deep, exp_tool, exp_eco,
    exp_qwen4, exp_mode128,
) = sys.argv[2:13]
rc = h.get("runtime_config") or {}
def norm_url(v):
    return str(v or "").rstrip("/")
ok = (
    str(h.get("backend_engine") or "") == exp_eng
    and norm_url(h.get("backend_url")) == norm_url(exp_url)
    and str(h.get("backend_model") or "") == exp_model
    and norm_url(rc.get("fast_backend_url")) == norm_url(exp_fast)
    and norm_url(rc.get("specialist_backend_url")) == norm_url(exp_spec)
    and norm_url(rc.get("accent_backend_url")) == norm_url(exp_acc)
    and int(rc.get("deep_lanes") or -1) == int(exp_deep)
    and int(rc.get("tool_lanes") or -1) == int(exp_tool)
    and bool(rc.get("eco_mode")) == (exp_eco in ("1", "true", "yes"))
    and str(rc.get("qwen4_fast") or "") == exp_qwen4
    and str(rc.get("mode_128") or "") == exp_mode128
)
sys.exit(0 if ok else 1)
CHK_PY
}

# Always ensure proxy points to the exact chosen engine, URLs, lanes, eco mode & v5.2 profile
if proxy_matches_config; then
  print -r -- "[stack] ApexSwarm proxy already healthy on :$PROXY_PORT -> :$BACKEND_PORT ($ENGINE)"
else
  prepare_port "$PROXY_PORT"
  print -r -- "[stack] Starting inkling_lab.apex_server on :$PROXY_PORT -> :$BACKEND_PORT ($ENGINE)..."
  (
    cd "$RUNTIME_ROOT" && exec nohup "$PROXY_PY" -u -m inkling_lab.apex_server \
      --host 127.0.0.1 --port "$PROXY_PORT" \
      --backend-url "http://127.0.0.1:$BACKEND_PORT" \
      --backend-model "$BACKEND_MODEL" \
      --backend-engine "$PROXY_ENGINE_ARG" \
      "${FAST_BACKEND_ARGS[@]}" \
      "${SPECIALIST_BACKEND_ARGS[@]}" \
      "${ACCENT_BACKEND_ARGS[@]}" \
      "${JEV_ROUTER_ARGS[@]}" \
      --deep-lanes "$DEEP_LANES" --tool-lanes "$TOOL_LANES" \
      "${ECO_FLAG[@]}"
  ) < /dev/null > "$LOG_DIR/apex-proxy.log" 2>&1 &
  record_worker "$PROXY_PORT" "$!"
  for _ in {1..15}; do
    if curl -fsS -m 2 "http://127.0.0.1:$PROXY_PORT/health" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
  curl -fsS -m 3 "http://127.0.0.1:$PROXY_PORT/health" >/dev/null || {
    print -u2 "[stack] ApexSwarm proxy failed to start. See $LOG_DIR/apex-proxy.log"
    exit 1
  }
fi

print -r -- ""
print -r -- "ApexSwarm Stack READY -> http://127.0.0.1:$PROXY_PORT/v1 (engine=$ENGINE, backend=:$BACKEND_PORT)"
print -r -- "  Models:   apex-swarm-auto | apex-swarm-max | apex-swarm-fast"
if [[ "${APEX_PHOTON_CODET:-0}" == "1" || "${APEX_PHOTON_CODET:-0}" == "true" || "${APEX_PHOTON_CODET:-0}" == "auto_long" ]]; then
  print -r -- "  PHOTON-CodeT: ON (mode=${APEX_PHOTON_CODET}, lanes=${APEX_PHOTON_CODET_LANES:-16})"
fi
if [[ "${APEX_DRAFTER:-dflash2}" == "photon" || "${APEX_PHOTON_ADAPTIVE_K:-0}" == "1" ]]; then
  print -r -- "  PHOTON-Draft: drafter=${APEX_DRAFTER:-dflash2}, adaptive_k=${APEX_PHOTON_ADAPTIVE_K:-1}, fuse_bits=${APEX_PHOTON_FUSE_BITS:-4}"
fi
