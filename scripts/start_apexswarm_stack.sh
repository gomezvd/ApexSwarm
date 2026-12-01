#!/usr/bin/env zsh
# Start (or reuse) the full ApexSwarm local stack — works identically both in
# the dev workspace AND inside the standalone bundled ApexSwarm Control.app!
#
#   1. Backend Engine (`APEX_ENGINE=splash` default: Splash 1.7.3 8L Metal + DFlash2 + Vision on :18888;
#                      `APEX_ENGINE=clover`: Kapitsa Clover 35B-A3B Multi-Canal Wide Verify + VCORESET on :18938;
#                      `APEX_ENGINE=tensorfold`: TensorFold PR5610 EXL3 2.50bpw + DFlash2 + Vision (8L máx · ~9.6 GB) on :18960;
#                      `APEX_ENGINE=llamacpp`: llama-server GGUF on :18888 (optional APEX_LLAMA_LORA for pi / effort=none);
#                      `APEX_ENGINE=mlx`: inkling_lab.server MLX 0.32.5 64L on :18936)
#   2. ApexSwarm OpenAI proxy (`inkling_lab.apex_server` on :18940)

set -euo pipefail

RUNTIME_ROOT="${0:A:h:h}"
DATA_DIR="${APEX_DATA_DIR:-$HOME/Library/Application Support/ApexSwarm}"
ENGINE="${APEX_ENGINE:-splash}"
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

  SPLASH_DIR=""
  SPLASH_VER="1.7.3"
  for cand in \
    "$DATA_DIR/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "$HOME/next-lm_v1.0/runtime/splash-1.7.3/splash-1.7.3-arm64-macos26" \
    "$DATA_DIR/runtime/splash-1.7.2/splash-1.7.2-arm64-macos26" \
    "$RUNTIME_ROOT/runtime/splash-1.7.2/splash-1.7.2-arm64-macos26"; do
    if [[ -x "$cand/python/bin/python3" ]]; then
      SPLASH_DIR="$cand"
      [[ "$cand" == *"1.7.2"* ]] && SPLASH_VER="1.7.2"
      break
    fi
  done
  if [[ -z "$SPLASH_DIR" ]]; then
    print -u2 "[stack] Splash 1.7.3 not installed. Run bootstrap_apexswarm.sh --install first."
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
    OTHER_PORTS=(18936 18960)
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
    (
      cd "$SPLASH_DIR" && exec nohup "$SPLASH_PY" -m install.launcher serve \
        --model "$BACKEND_MODEL" \
        --model-dir "$MODEL_DIR" \
        "${MMPROJ_ARGS[@]}" \
        "${DRAFT_ARGS[@]}" \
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

  # Free MLX (and Splash if pure clover) backends so GPU RAM stays clean
  OTHER_CLOVER_PORTS=(18936)
  [[ "$ENGINE" == "clover" ]] && OTHER_CLOVER_PORTS+=(18888)
  for p_other in "${OTHER_CLOVER_PORTS[@]}"; do
    stop_worker "$p_other"
  done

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

  # Free Splash / Clover / TensorFold backends if running so GPU RAM stays clean
  if [[ "${APEX_KEEP_OTHER_BACKENDS:-0}" != "1" ]]; then
    for p_other in 18888 18938 18960; do
      stop_worker "$p_other"
    done
  fi

  if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/health" >/dev/null 2>&1; then
    print -r -- "[stack] Backend inkling_lab.server (MLX 0.32.5) already healthy on :$BACKEND_PORT"
  else
    prepare_port "$BACKEND_PORT"
    print -r -- "[stack] Starting inkling_lab.server ($BACKEND_PY) on :$BACKEND_PORT..."
    nohup "$BACKEND_PY" -u -m inkling_lab.server \
      --host 127.0.0.1 --port "$BACKEND_PORT" \
      --model-name "$BACKEND_MODEL" \
      --drafter "${APEX_DRAFTER:-dflash2}" \
      --max-lanes 64 --kv-mode tiered --sliding-kv-mode k8v4 \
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

  # Free MLX / Clover / TensorFold backends so unified RAM stays clean
  if [[ "${APEX_KEEP_OTHER_BACKENDS:-0}" != "1" ]]; then
    for p_other in 18936 18938 18960; do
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
    for cand in       "$DATA_DIR/runtime/tensorfold-inkling2-exl3/bin/tensorfold-native"       "$RUNTIME_ROOT/runtime/tensorfold-inkling2-exl3/bin/tensorfold-native"       "$RUNTIME_ROOT/.runtime/tensorfold-inkling2-exl3/zig-out/native/bin/tensorfold-native"       "$HOME/next-lm_v1.0/.runtime/tensorfold-inkling2-exl3/zig-out/native/bin/tensorfold-native"; do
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

  # Free Splash / MLX / Clover backends so unified RAM stays clean
  if [[ "${APEX_KEEP_OTHER_BACKENDS:-0}" != "1" ]]; then
    for p_other in 18888 18936 18938; do
      stop_worker "$p_other"
    done
  fi

  if curl -fsS -m 2 "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | grep -q "$BACKEND_MODEL"; then
    print -r -- "[stack] Backend TensorFold EXL3 already healthy on :$BACKEND_PORT"
  else
    prepare_port "$BACKEND_PORT"
    print -r -- "[stack] Starting TensorFold PR5610 EXL3 2.50bpw (${RAM_GB} GB RAM · ${TF_PARALLEL}L · ctx=${TF_CTX} · DFlash2) on :$BACKEND_PORT..."
    TENSORFOLD_MEMORY_PRESSURE="$TF_MEM_PRESSURE" nohup "$TENSORFOLD_BIN" serve       "$EXL3_MODEL_DIR"       --host 127.0.0.1       --port "$BACKEND_PORT"       --name "$BACKEND_MODEL"       --context "$TF_CTX"       --parallel "$TF_PARALLEL"       "${TF_VISION_ARGS[@]}"       --no-update-check       < /dev/null > "$LOG_DIR/tensorfold-$BACKEND_PORT.log" 2>&1 &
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

JEV_ROUTER_ARGS=()
if [[ -n "${APEX_JEV_ROUTER_URL:-}" ]]; then
  JEV_ROUTER_ARGS+=(--jev-router-url "$APEX_JEV_ROUTER_URL")
elif [[ "$ENGINE" == "hybrid" ]]; then
  # Unified single-process Jev System-1 router: reuses the fast Kapitsa backend (0 extra RAM, ~61 ms p50!)
  JEV_ROUTER_ARGS+=(--jev-router-url self --jev-mode openai_1tok)
fi
[[ -n "${APEX_JEV_POLICY:-}" ]] && JEV_ROUTER_ARGS+=(--jev-policy "$APEX_JEV_POLICY")
[[ -n "${APEX_JEV_MODE:-}" ]] && JEV_ROUTER_ARGS+=(--jev-mode "$APEX_JEV_MODE")

# Always ensure proxy points to the chosen backend engine/port
if curl -fsS -m 2 "http://127.0.0.1:$PROXY_PORT/health" 2>/dev/null | grep -q "\"backend_engine\":\"$ENGINE\""; then
  print -r -- "[stack] ApexSwarm proxy already healthy on :$PROXY_PORT -> :$BACKEND_PORT ($ENGINE)"
else
  prepare_port "$PROXY_PORT"
  print -r -- "[stack] Starting inkling_lab.apex_server on :$PROXY_PORT -> :$BACKEND_PORT ($ENGINE)..."
  nohup "$PROXY_PY" -u -m inkling_lab.apex_server \
    --host 127.0.0.1 --port "$PROXY_PORT" \
    --backend-url "http://127.0.0.1:$BACKEND_PORT" \
    --backend-model "$BACKEND_MODEL" \
    --backend-engine "$ENGINE" \
    "${FAST_BACKEND_ARGS[@]}" \
    "${JEV_ROUTER_ARGS[@]}" \
    --deep-lanes "$DEEP_LANES" --tool-lanes "$TOOL_LANES" \
    "${ECO_FLAG[@]}" \
    < /dev/null > "$LOG_DIR/apex-proxy.log" 2>&1 &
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
