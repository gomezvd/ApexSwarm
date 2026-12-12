"""ApexSwarm OpenAI-Compatible Model Server for Coding Harnesses (OpenCode 2, Pi, Oh My Pi, Aider, SDKs).

Exposes ApexSwarm as drop-in OpenAI chat models on `/v1/chat/completions` backed by a high-concurrency
local inference engine (`inkling_lab.server`, 20-64 parallel lanes with Zero-Copy Shared Prefix KV):

Virtual Models (`/v1/models`):
  - `apex-swarm-auto` (default for harnesses): Compute-Optimal 3-tier adaptive turn router:
      * Tier 0 (FAST, 1-lane passthrough): title/summary turns, micro replies, trivial read/list/glob
        tool continuations -> instant streaming at full DSpark/DFlash2 speed.
      * Tier 1 (TOOL-SWARM, 4-8 parallel lanes sharing 100% Zero-Copy Prefix KV): high-impact
        tool-using turns (initial task, test/build failure in tool output, critical edits/writes/bash).
        Validates every `tool_call` against the JSON Schema of `tools` + Python/JS syntax checks,
        then selects the winning action via structural consensus + position-swapped pairwise judge.
      * Tier 2 (APEX-DEEP, 12-20 parallel lanes): full ApexSwarm (PlanSearch + Sandbox Execution +
        Blind CodeT Matrix + S* Discriminator + Literal-Spec Audit + Contract Review) for hard
        coding, algorithms, math, logic, debugging, and patch synthesis.
  - `apex-swarm-max`: always runs deep swarm (Tier 2 without tools, or deep Tier 1 with tools).
  - `apex-swarm-fast`: always runs 1-lane direct streaming passthrough (ideal for `PI_SMOL_MODEL`
    and OpenCode's `agents.title`).

Zero-Timeout Live SSE:
  Streams live wave progress updates inside `delta.reasoning_content` (with periodic heartbeats) so
  harnesses like OpenCode 2, Pi, and Oh My Pi display real-time swarm deliberation and never time out,
  then emits the final verified answer cleanly in `delta.content` or `delta.tool_calls`.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, OrderedDict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlparse
import uuid

import aiohttp
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import uvicorn

# Allow importing `scripts/apex_swarm.py` cleanly whether launched as module or script
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import apex_sandbox  # noqa: E402
import apex_swarm

try:
    import apex_patch_swarm
except Exception:
    apex_patch_swarm = None

try:
    import apex_longctx_swarm
except Exception:
    apex_longctx_swarm = None  # noqa: E402
from apex_utils import extract_json_object, resolve_node_bin  # noqa: E402
from inkling_lab import api_mutation_audit, code_presubmit_gate, compute_tables, ipc_photon, jev_router, memory_autocapture, memory_store, projects, metal_swap, research_pipeline, tool_opt, tool_swarm, visual_judge, web_playtester, web_svg_pipeline  # noqa: E402
from inkling_lab.routing import (  # noqa: E402
    MODEL_AUTO,
    MODEL_FAST,
    MODEL_MAX,
    RouteDecision,
    _BASH_WRITE_OR_EXEC_RE,
    _DEVNULL_REDIR_RE,
    _ERROR_RE,
    _HARD_PROMPT_RE,
    _NODE_BIN,
    _NON_ENGLISH_HINT_RE,
    _QLMANAGE_BIN,
    _QUANT_REASONING_RE,
    _READ_ONLY_BASH_PREFIX_RE,
    _READ_ONLY_TOOL_HINTS,
    _RUN_PYTHON_TOOL,
    _SVG_RE,
    _TITLE_PROMPT_RE,
    _WEB_APP_RE,
    _WRITE_TOOL_HINTS,
    _add_swarm_usage,
    _candidate_signature,
    _extract_canonical_answer,
    _extract_reasoning_text,
    _image_parts_of,
    _inject_death_spiral_backtrack,
    _is_read_only_bash,
    _last_tool_command,
    _last_tool_name,
    _last_user_image_parts,
    _last_user_text,
    _looks_quantitative_reasoning,
    _maybe_inject_antiloop_nudge,
    _messages_have_images,
    _node_syntax_check,
    _node_web_runtime_smoke,
    _replace_text_preserving_images,
    _text_of,
    classify_turn,
    detect_death_spiral,
    looks_non_english,
    rasterize_svg_to_png_data_url,
    resolve_compute_profile,
    select_general_angles,
    should_skip_english_pivot,
    validate_svg_artifact,
    validate_tool_calls,
    validate_web_artifact,
)
from inkling_lab.web_svg_pipeline import (  # noqa: E402
    _PLAN_ANGLES,
    _SVG_ANGLES,
    _WEB_APP_ANGLES,
)



def _should_skip_prose_stage_b(
    *,
    is_quant: bool,
    stage_a_all_truncated: bool,
    has_images: bool,
    level: str,
    a_texts: list[str],
    a_finishes: list[str],
    allow_fast_wave1a: bool,
) -> bool:
    """v5.3.2 Open-Ended Prose Fast-Synthesis Gate.

    When Stage A already produced >=2 complete, non-truncated, substantial drafts
    on the primary strong model for a balanced non-quantitative open-ended prompt
    (with no short-answer/MCQ canonical conflict), skip redundant Stage-B high-effort
    lanes and go straight to minimal-effort synthesis.
    """
    if os.environ.get("APEX_PROSE_FAST_SYNTH", "1").strip().lower() in ("0", "false", "no"):
        return False
    if allow_fast_wave1a or is_quant or stage_a_all_truncated or has_images:
        return False
    if level != "balanced":
        return False
    if len(a_texts) < 2 or not a_finishes or any(f == "length" for f in a_finishes):
        return False
    if min(len(t) for t in a_texts[:2]) < 400:
        return False
    if _extract_canonical_answer(a_texts[0]) is not None or _extract_canonical_answer(a_texts[1]) is not None:
        return False
    return True



_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)\s*$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^\\"])*)"')


def _parse_prometheus_metrics(text: str) -> tuple[dict[str, float], list[tuple[str, dict[str, str], float]]]:
    """Parse Prometheus text exposition format into unlabeled gauges/counters and labeled samples."""
    plain: dict[str, float] = {}
    labeled: list[tuple[str, dict[str, str], float]] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, lbl_str, val_str = m.group(1), m.group(2), m.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if val != val or val in (float("inf"), float("-inf")):
            continue
        if lbl_str:
            lbls = {lm.group(1): lm.group(2) for lm in _PROM_LABEL_RE.finditer(lbl_str)}
            labeled.append((name, lbls, val))
        else:
            plain[name] = val
    return plain, labeled


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    s = sorted(samples)
    if len(s) == 1:
        return round(float(s[0]), 2)
    idx = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(float(s[lo] * (1.0 - frac) + s[hi] * frac), 2)


def _canonicalize_tools_order(tools: list[Any] | None) -> list[Any] | None:
    """Deterministically sort OpenAI tool specs by function name to prevent Zone-2 prefix cache busts."""
    if not isinstance(tools, list) or len(tools) <= 1:
        return tools

    def _tool_sort_key(t: Any) -> str:
        if isinstance(t, dict):
            fn = t.get("function")
            if isinstance(fn, dict) and fn.get("name"):
                return str(fn["name"])
            if t.get("name"):
                return str(t["name"])
        return json.dumps(t, sort_keys=True, ensure_ascii=False, default=str)

    return sorted(tools, key=_tool_sort_key)



_STT_DEFAULT_MODEL = "mlx-community/cohere-transcribe-2.0-nano-8bit"
_STT_WORKER_CODE = r"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

def _to_wav_16k(src_path: str, tmp_dir: str) -> tuple[str, bool]:
    ext = Path(src_path).suffix.lower()
    if ext in (".wav", ".flac", ".ogg"):
        return src_path, False
    out_wav = str(Path(tmp_dir) / (Path(src_path).stem + "_16k.wav"))
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        r = subprocess.run([ffmpeg, "-y", "-i", src_path, "-ar", "16000", "-ac", "1", out_wav], capture_output=True, timeout=20)
        if r.returncode == 0 and Path(out_wav).is_file():
            return out_wav, True
    afconvert = shutil.which("afconvert") or ("/usr/bin/afconvert" if Path("/usr/bin/afconvert").is_file() else None)
    if afconvert and ext in (".m4a", ".mp4", ".aac", ".caf", ".mp3", ".aiff"):
        r = subprocess.run([afconvert, "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", src_path, out_wav], capture_output=True, timeout=20)
        if r.returncode == 0 and Path(out_wav).is_file():
            return out_wav, True
    return src_path, False

def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/cohere-transcribe-2.0-nano-8bit"
    from mlx_audio.stt.utils import load_model
    t0 = time.perf_counter()
    model = load_model(model_id)
    load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    sys.stdout.write(json.dumps({"ready": True, "model": model_id, "load_ms": load_ms}) + "\n")
    sys.stdout.flush()
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception:
            continue
        if req.get("cmd") == "quit":
            break
        audio_path = str(req.get("audio_path") or "")
        lang = str(req.get("language") or "").strip().lower()
        tmp_dir = str(Path(audio_path).parent)
        conv_path, created = _to_wav_16k(audio_path, tmp_dir)
        t1 = time.perf_counter()
        try:
            kwargs = {"punctuation": True}
            if lang and lang not in ("auto", "detect"):
                kwargs["language"] = lang
            out = model.generate(conv_path, **kwargs)
            raw_text = getattr(out, "text", None)
            text = (raw_text if isinstance(raw_text, str) else str(out)).strip()
            dt_ms = round((time.perf_counter() - t1) * 1000.0, 1)
            sys.stdout.write(json.dumps({
                "ok": True,
                "text": text,
                "language": getattr(out, "language", None) or (lang or "auto"),
                "latency_ms": dt_ms,
                "model": model_id,
            }, ensure_ascii=False) + "\n")
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False) + "\n")
        finally:
            if created:
                try:
                    os.unlink(conv_path)
                except OSError:
                    pass
        sys.stdout.flush()

if __name__ == "__main__":
    main()
"""


class _LocalAudioTranscriber:
    """Lazy-loading, idle-unloading local STT manager (Cohere Transcribe 2 Nano / mlx-audio)."""

    def __init__(self, *, idle_unload_sec: float | None = None) -> None:
        env_idle = os.environ.get("APEX_AUDIO_IDLE_UNLOAD_SEC", "180").strip()
        self.idle_unload_sec = max(10.0, float(idle_unload_sec if idle_unload_sec is not None else (env_idle or "180")))
        self.default_model = os.environ.get("APEX_AUDIO_MODEL", _STT_DEFAULT_MODEL).strip() or _STT_DEFAULT_MODEL
        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._loaded_model: str | None = None
        self._last_used_ts: float = 0.0
        self._idle_task: asyncio.Task[Any] | None = None
        self.transcriptions_total: int = 0
        self.last_latency_ms: float = 0.0
        self.last_load_ms: float = 0.0

    def resolve_python_bin(self) -> Path | None:
        candidates: list[Path] = []
        env_py = os.environ.get("APEX_AUDIO_PYTHON", "").strip()
        if env_py:
            candidates.append(Path(env_py).expanduser())
        home = Path.home()
        candidates.extend([
            _REPO_ROOT / ".venv-audio" / "bin" / "python",
            _REPO_ROOT.parent / ".venv-audio" / "bin" / "python",
            _REPO_ROOT / "output" / "rd_apps_eval" / "audio" / ".venv-audio" / "bin" / "python",
            home / "Library" / "Application Support" / "ApexSwarm" / ".venv-audio" / "bin" / "python",
            home / "Documents" / "next-lm_v1.0" / ".venv-audio" / "bin" / "python",
            home / "next-lm_v1.0" / ".venv-audio" / "bin" / "python",
            home / "next-lm_v1.0" / "ApexSwarm" / "output" / "rd_apps_eval" / "audio" / ".venv-audio" / "bin" / "python",
        ])
        for c in candidates:
            if c.is_file() and os.access(c, os.X_OK):
                return c
        if importlib.util.find_spec("mlx_audio") is not None:
            cur_py = Path(sys.executable)
            if cur_py.is_file() and os.access(cur_py, os.X_OK):
                return cur_py
        return None

    def status(self) -> dict[str, Any]:
        py = self.resolve_python_bin()
        loaded = self._proc is not None and self._proc.returncode is None
        return {
            "available": py is not None,
            "python_bin": str(py) if py is not None else None,
            "loaded": loaded,
            "model": self._loaded_model or self.default_model,
            "idle_unload_sec": self.idle_unload_sec,
            "transcriptions_total": self.transcriptions_total,
            "last_latency_ms": self.last_latency_ms,
            "last_load_ms": self.last_load_ms,
        }

    async def unload(self) -> None:
        proc = self._proc
        self._proc = None
        self._loaded_model = None
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    await proc.stdin.drain()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass

    def _schedule_idle_unload(self) -> None:
        if self._idle_task is not None and not self._idle_task.done():
            self._idle_task.cancel()

        async def _watchdog() -> None:
            try:
                await asyncio.sleep(self.idle_unload_sec)
                async with self._lock:
                    if self._proc is not None and (time.monotonic() - self._last_used_ts) >= (self.idle_unload_sec - 0.5):
                        await self.unload()
            except asyncio.CancelledError:
                return

        self._idle_task = asyncio.create_task(_watchdog())

    async def _ensure_worker(self, model_id: str) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None and self._loaded_model == model_id:
            return self._proc
        await self.unload()
        py = self.resolve_python_bin()
        if py is None:
            raise RuntimeError("Local STT runtime (.venv-audio with mlx-audio>=0.6.10) is not installed")
        proc = await asyncio.create_subprocess_exec(
            str(py),
            "-u",
            "-c",
            _STT_WORKER_CODE,
            model_id,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdout is not None
        try:
            ready_line = await asyncio.wait_for(proc.stdout.readline(), timeout=45.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise RuntimeError("Timed out loading local Cohere Transcribe 2 Nano worker")
        if not ready_line:
            err_b = await proc.stderr.read() if proc.stderr else b""
            raise RuntimeError(f"Local STT worker exited during startup: {err_b.decode('utf-8', errors='replace')[:300]}")
        info = json.loads(ready_line.decode("utf-8", errors="replace"))
        self.last_load_ms = float(info.get("load_ms") or 0.0)
        self._proc = proc
        self._loaded_model = model_id
        return proc

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        model: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        eff_model = (model or "").strip()
        low = eff_model.lower()
        if (
            not eff_model
            or low in ("whisper-1", "cohere-transcribe", "cohere-transcribe-2-nano", "cohere-transcribe-2.0-nano", "cohere-transcribe-2.0-nano-8bit", "default", "auto")
            or ("/" not in eff_model and low.startswith("cohere-transcribe"))
        ):
            eff_model = self.default_model
        if sys.platform == "darwin":
            tmp_dir = Path.home() / "Library" / "Application Support" / "ApexSwarm" / "stt_tmp"
        elif sys.platform == "win32":
            lad = os.environ.get("LOCALAPPDATA", "").strip()
            tmp_dir = (Path(lad) if lad else (Path.home() / "AppData" / "Local")) / "ApexSwarm" / "stt_tmp"
        else:
            tmp_dir = Path.home() / ".local" / "share" / "ApexSwarm" / "stt_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        head = audio_bytes[:16]
        if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
            suffix = ".wav"
        elif len(head) >= 8 and head[4:8] == b"ftyp":
            suffix = ".m4a"
        elif head[:4] == b"OggS":
            suffix = ".ogg"
        elif head[:4] == b"fLaC":
            suffix = ".flac"
        elif head[:4] == b"\x1a\x45\xdf\xa3":
            suffix = ".webm"
        elif head[:3] == b"ID3":
            suffix = ".mp3"
        else:
            suffix = Path(filename or "audio.wav").suffix or ".wav"
        tmp_path = tmp_dir / f"stt_{uuid.uuid4().hex[:12]}{suffix}"
        tmp_path.write_bytes(audio_bytes)
        try:
            async with self._lock:
                proc = await self._ensure_worker(eff_model)
                assert proc.stdin is not None and proc.stdout is not None
                req_line = json.dumps({
                    "audio_path": str(tmp_path),
                    "language": (language or "").strip(),
                }, ensure_ascii=False) + "\n"
                proc.stdin.write(req_line.encode("utf-8"))
                await proc.stdin.drain()
                resp_line = await asyncio.wait_for(proc.stdout.readline(), timeout=60.0)
                if not resp_line:
                    await self.unload()
                    raise RuntimeError("Local STT worker closed unexpectedly")
                res = json.loads(resp_line.decode("utf-8", errors="replace"))
                self._last_used_ts = time.monotonic()
                self._schedule_idle_unload()
                if not res.get("ok"):
                    raise RuntimeError(str(res.get("error") or "Transcription failed"))
                self.transcriptions_total += 1
                self.last_latency_ms = float(res.get("latency_ms") or 0.0)
                return res
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


@dataclass
class ProxyStats:
    tier0_fast: int = 0
    tier1_tool_swarm: int = 0
    tier2_apex_deep: int = 0
    invalid_tool_calls_rejected: int = 0
    death_spiral_rescues: int = 0
    jev_routed: int = 0
    jev_fast_direct: int = 0
    jev_hybrid_cascade: int = 0
    jev_strong_direct: int = 0
    jev_fallbacks: int = 0
    total_requests: int = 0
    cascade_fast_hits: int = 0
    sandbox_verified_count: int = 0
    total_wall_sec: float = 0.0
    last_wall_sec: float = 0.0
    last_tier: str = "idle"
    last_kind: str = "general"
    last_verified_badge: str = "Listo"
    active_status: str = "Listo"
    active_stage: str = "idle"
    recent_runs: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)


class ApexSwarmProxy:
    def __init__(
        self,
        backend_url: str,
        backend_model: str,
        *,
        default_deep_lanes: int = 20,
        default_tool_lanes: int = 6,
        backend_engine: str = "auto",
        eco_mode: bool = False,
        fast_backend_url: str | None = None,
        fast_backend_model: str | None = None,
        specialist_backend_url: str | None = None,
        specialist_backend_model: str | None = None,
        accent_backend_url: str | None = None,
        accent_backend_model: str | None = None,
        jev_router_url: str | None = None,
        jev_policy: str = "balanced",
        jev_mode: str = "auto",
    ):
        self.backend_url = backend_url.rstrip("/")
        self.backend_model = backend_model
        self.fast_backend_url = fast_backend_url.rstrip("/") if fast_backend_url else None
        self.fast_backend_model = fast_backend_model or None
        self.specialist_backend_url = specialist_backend_url.rstrip("/") if specialist_backend_url else None
        self.specialist_backend_model = specialist_backend_model or None
        self._specialist_lock = asyncio.Lock()
        self.accent_backend_url = accent_backend_url.rstrip("/") if accent_backend_url else None
        self.accent_backend_model = accent_backend_model or None
        self._accent_lock = asyncio.Lock()
        raw_jev = (jev_router_url or "").strip()
        if raw_jev.lower() in ("off", "none", "disabled"):
            resolved_jev_url = None
        elif raw_jev.lower() == "self":
            resolved_jev_url = self.fast_backend_url
        else:
            resolved_jev_url = raw_jev.rstrip("/") if raw_jev else None
        self.jev_router_url = resolved_jev_url
        self.jev_policy = jev_policy if jev_policy in jev_router.VALID_POLICIES else "balanced"
        self.jev_mode = jev_mode if jev_mode in jev_router.VALID_MODES else "auto"
        self.jev_router = (
            jev_router.JevRouterClient(
                self.jev_router_url,
                model=self.fast_backend_model or "qwen35-4b",
                mode=self.jev_mode,
                policy=self.jev_policy,
            )
            if (self.jev_router_url or self.jev_mode == "photon")
            else None
        )
        self.eco_mode = bool(eco_mode)
        self.auto_visual_qa = os.environ.get("APEX_AUTO_VISUAL_QA", "1").strip().lower() not in ("0", "false", "no", "off")
        self.default_deep_lanes = min(default_deep_lanes, 6) if self.eco_mode else default_deep_lanes
        self.default_tool_lanes = min(default_tool_lanes, 4) if self.eco_mode else default_tool_lanes
        eng = (backend_engine or "auto").strip().lower()
        self.backend_engine = (
            eng if eng in ("auto", "splash", "mlx", "clover", "hybrid", "strata", "llamacpp", "tensorfold") else "auto"
        )
        self._resolved_engine: str = self.backend_engine
        self.stats = ProxyStats()
        self._session: aiohttp.ClientSession | None = None
        self._fast_ok_cache: bool = False
        self._fast_cache_ts: float = 0.0

        # Native telemetry trackers for Splash, Kapitsa Clover, Strata-Inkling, and llama.cpp
        self._inflight: dict[str, dict[str, Any]] = {}
        self._splash_tps_ema: float = 0.0
        self._splash_last_tps: float = 0.0
        self._splash_tok_per_step_ema: float = 0.0
        self._splash_step_ms_ema: float = 0.0
        self._splash_total_tokens: int = 0
        self._splash_peak_gb: float = 0.0
        self._kapitsa_telemetry: dict[str, Any] = {}
        self._llamacpp_active_slots: int = 0
        self._gpu_name_cache: str = ""
        self._total_vram_gb = 0.0
        if sys.platform == "darwin":
            self._total_vram_gb = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)
        self._models_ok_cache: bool = False
        self._models_cache_ts: float = 0.0
        self._backend_context_length: int | None = None
        self._backend_max_output_tokens: int | None = None
        self._fast_backend_context_length: int | None = None
        self._backend_pid_cache: int | None = None
        self._backend_mem_cache_gb: float = 0.0
        self._backend_rss_cache_gb: float = 0.0
        self._backend_mem_ts: float = 0.0
        self._ttft_samples_ms: deque[float] = deque(maxlen=256)
        self._primary_prom_cache: dict[str, Any] = {}
        self._primary_prom_ts: float = 0.0
        self._fast_prom_cache: dict[str, Any] = {}
        self._fast_prom_ts: float = 0.0
        self._specialist_tel_cache: dict[str, Any] = {}
        self._specialist_tel_ts: float = 0.0
        # IPC-PHOTON Layer 1 (4-Zone Prefix Compiler + Cache-Bust Auditor)
        self._ipc_prev_prompts: OrderedDict[str, ipc_photon.CompiledFourZonePrompt] = OrderedDict()
        self._ipc_audits_total: int = 0
        self._ipc_cache_bust_count: int = 0
        self._ipc_busts_by_zone: dict[str, int] = {"zone1": 0, "zone2": 0, "zone3": 0}
        self._ipc_volatile_leaks_total: int = 0
        self._ipc_hit_ratio_sum: float = 0.0
        self._ipc_hit_ratio_n: int = 0
        self._ipc_last_report: dict[str, Any] | None = None
        self.audio_transcriber = _LocalAudioTranscriber()
        self._heavy_stage_b_sems: dict[int, asyncio.Semaphore] = {}
        self._memory_stores: OrderedDict[str, memory_store.MemoryStore] = OrderedDict()
        self._memory_store_namespaces: dict[str, str] = {}
        self._memory_store_pool_max: int = 4
        self._memory_auth: memory_store.LocalMemoryAuth | None = None
        self._project_store: projects.ProjectStore | None = None
        self._project_store_cfg: tuple[str, str] | None = None
        try:
            self.soft_deadline_s: float = max(120.0, float(os.environ.get("APEX_SOFT_DEADLINE_S", "540") or "540"))
        except Exception:
            self.soft_deadline_s = 540.0

    def effective_context_length(self, *, use_fast: bool = False) -> int:
        try:
            env_ctx = int(os.environ.get("APEX_MAX_CONTEXT", "0") or 0)
        except Exception:
            env_ctx = 0
        fallback = 65536 if self.resolved_engine in ("splash", "clover", "hybrid", "strata", "llamacpp", "tensorfold") else 131072
        if use_fast:
            fast_cap = self._fast_backend_context_length or self._backend_context_length or fallback
            if env_ctx >= 16384:
                return min(env_ctx, fast_cap) if self._fast_backend_context_length else env_ctx
            return fast_cap
        backend_cap = self._backend_context_length
        if env_ctx >= 16384:
            return min(env_ctx, backend_cap) if backend_cap else env_ctx
        return backend_cap or fallback

    def effective_max_output_tokens(self) -> int:
        if self._backend_max_output_tokens and self._backend_max_output_tokens >= 4096:
            return min(32768, self._backend_max_output_tokens)
        return 32768

    def _get_heavy_stage_b_sem(self) -> asyncio.Semaphore:
        loop_id = id(asyncio.get_running_loop())
        sem = self._heavy_stage_b_sems.get(loop_id)
        if sem is None:
            try:
                heavy_cap = max(1, int(os.environ.get("APEX_HEAVY_CONCURRENCY", "1") or "1"))
            except Exception:
                heavy_cap = 1
            sem = asyncio.Semaphore(heavy_cap)
            self._heavy_stage_b_sems[loop_id] = sem
        return sem

    @property
    def resolved_engine(self) -> str:
        return (
            self._resolved_engine
            if self._resolved_engine in ("splash", "mlx", "clover", "hybrid", "strata", "llamacpp", "tensorfold")
            else "mlx"
        )

    @property
    def is_hybrid(self) -> bool:
        return bool(self.resolved_engine == "hybrid" and self.fast_backend_url and self.fast_backend_model)

    def _backend_port(self) -> int:
        parsed = urlparse(self.backend_url)
        if parsed.port:
            return int(parsed.port)
        return 443 if parsed.scheme == "https" else 80

    def _alloc_slot(self, max_slots: int = 8) -> int:
        used = {int(v.get("slot", 0)) for v in self._inflight.values()}
        for s in range(max_slots):
            if s not in used:
                return s
        return len(self._inflight)

    def _register_inflight(self, think_budget: int = 0) -> tuple[str, int]:
        rid = f"sp-{uuid.uuid4().hex[:8]}"
        max_slots = (
            16
            if self.resolved_engine == "hybrid"
            else (8 if self.resolved_engine in ("splash", "clover", "strata", "llamacpp") else 64)
        )
        slot = self._alloc_slot(max_slots)
        self._inflight[rid] = {
            "slot": slot,
            "started_at": time.perf_counter(),
            "think_budget": int(think_budget or 0),
        }
        return rid, len(self._inflight)

    def _record_splash_timings(self, out: dict[str, Any], conc_at_start: int = 1) -> None:
        if not isinstance(out, dict):
            return
        t = out.get("timings")
        u = out.get("usage") or {}
        pred_n = int((t or {}).get("predicted_n") or u.get("completion_tokens") or 0)
        if pred_n > 0:
            self._splash_total_tokens += pred_n
        if not isinstance(t, dict) or not t:
            return
        prompt_ms = float(t.get("prompt_ms") or t.get("ttft_ms") or 0.0)
        if prompt_ms > 0.0:
            self._record_ttft_ms(prompt_ms)
        pred_ms = float(t.get("predicted_ms") or 0.0)
        lane_tps = float(t.get("predicted_per_second") or 0.0)
        if lane_tps <= 0.0 and pred_n > 0 and pred_ms > 0.0:
            lane_tps = pred_n * 1000.0 / pred_ms
        if lane_tps > 0.0:
            scale = max(1, min(8, int(conc_at_start or 1)))
            agg_tps = lane_tps * scale
            self._splash_last_tps = round(agg_tps, 1)
            self._splash_tps_ema = round(
                agg_tps if self._splash_tps_ema <= 0.0 else (0.45 * agg_tps + 0.55 * self._splash_tps_ema),
                1,
            )
        draft_acc = int(t.get("draft_n_accepted") or 0)
        if pred_n > 0 and draft_acc > 0:
            target_steps = max(1, pred_n - draft_acc)
            tok_per_step = pred_n / target_steps
            self._splash_tok_per_step_ema = round(
                tok_per_step
                if self._splash_tok_per_step_ema <= 0.0
                else (0.45 * tok_per_step + 0.55 * self._splash_tok_per_step_ema),
                2,
            )
            if pred_ms > 0.0:
                step_ms = pred_ms / target_steps
                self._splash_step_ms_ema = round(
                    step_ms
                    if self._splash_step_ms_ema <= 0.0
                    else (0.45 * step_ms + 0.55 * self._splash_step_ms_ema),
                    2,
                )

    def _read_backend_memory_sync(self) -> tuple[float, float]:
        if sys.platform != "darwin":
            # Windows & Linux CUDA/ROCm: query live GPU VRAM via nvidia-smi (no lsof/top dependency!)
            try:
                nv = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,memory.total,name",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0,
                )
                if nv.returncode == 0 and nv.stdout.strip():
                    used_mib = 0.0
                    total_mib = 0.0
                    names: list[str] = []
                    for ln in nv.stdout.splitlines():
                        parts = [x.strip() for x in ln.split(",")]
                        if len(parts) >= 2:
                            try:
                                used_mib += float(parts[0])
                                total_mib += float(parts[1])
                                if len(parts) >= 3 and parts[2]:
                                    names.append(parts[2])
                            except ValueError:
                                continue
                    if total_mib > 0.0:
                        self._total_vram_gb = round(total_mib / 1024.0, 1)
                    if names:
                        self._gpu_name_cache = names[0] if len(names) == 1 else f"{len(names)}x {names[0]}"
                    used_gb = round(used_mib / 1024.0, 2)
                    return used_gb, used_gb
            except Exception:
                pass
            return self._backend_mem_cache_gb, self._backend_rss_cache_gb

        port = self._backend_port()
        pid = self._backend_pid_cache
        rss_kb = 0
        if pid:
            try:
                p = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=1.0)
                if p.returncode == 0 and p.stdout.strip().isdigit():
                    rss_kb = int(p.stdout.strip())
                else:
                    pid = None
            except Exception:
                pid = None
        if not pid:
            try:
                lp = subprocess.run(
                    ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                for line in lp.stdout.splitlines():
                    if line.strip().isdigit():
                        pid = int(line.strip())
                        break
                self._backend_pid_cache = pid
                if pid:
                    p = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=1.0)
                    if p.returncode == 0 and p.stdout.strip().isdigit():
                        rss_kb = int(p.stdout.strip())
            except Exception:
                pass
        rss_gb = round(rss_kb / (1024.0 * 1024.0), 2) if rss_kb > 0 else 0.0
        active_gb = rss_gb
        if pid and self._resolved_engine in ("splash", "clover", "hybrid", "tensorfold"):
            # Metal buffers (Splash NVFP4 / Kapitsa Clover / TensorFold EXL3) live in phys_footprint while ps rss can under-report.
            parsed_top_gb = 0.0
            try:
                tp = subprocess.run(
                    ["top", "-l", "1", "-pid", str(pid), "-stats", "mem"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                for ln in reversed(tp.stdout.splitlines()):
                    m = re.search(r"(\d+(?:\.\d+)?)([KMG])", ln.strip())
                    if m:
                        val = float(m.group(1))
                        unit = m.group(2)
                        parsed_top_gb = val if unit == "G" else (val / 1024.0 if unit == "M" else val / (1024.0 * 1024.0))
                        break
            except Exception:
                pass
            if parsed_top_gb >= 6.0:
                active_gb = round(parsed_top_gb, 2)
            elif rss_gb > 0.0:
                active_gb = round(rss_gb, 2)
        return active_gb, rss_gb

    async def _get_backend_memory_gb(self) -> tuple[float, float]:
        now = time.monotonic()
        if now - self._backend_mem_ts < 5.0 and self._backend_mem_ts > 0.0:
            return self._backend_mem_cache_gb, self._backend_rss_cache_gb
        active_gb, rss_gb = await asyncio.to_thread(self._read_backend_memory_sync)
        self._backend_mem_cache_gb = active_gb
        self._backend_rss_cache_gb = rss_gb
        self._backend_mem_ts = now
        if active_gb > self._splash_peak_gb:
            self._splash_peak_gb = active_gb
        return active_gb, rss_gb

    async def _probe_splash_ready(self) -> bool:
        now = time.monotonic()
        if now - self._models_cache_ts < 2.0 and self._models_cache_ts > 0.0:
            return self._models_ok_cache
        ok = False
        try:
            sess = await self.session()
            async with sess.get(f"{self.backend_url}/v1/models", timeout=aiohttp.ClientTimeout(total=2)) as r:
                if r.status == 200:
                    ok = True
                    data = await r.json()
                    rows = data.get("data") or []
                    matched_ctx = 0
                    matched_out = 0
                    first_ctx = 0
                    first_out = 0
                    target_mid = (self.backend_model or "").strip().lower()
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        if isinstance(row.get("telemetry"), dict):
                            self._kapitsa_telemetry = dict(row["telemetry"])
                        row_ctx = int(row.get("context_length") or row.get("max_input_tokens") or 0)
                        row_out = int(row.get("max_output_tokens") or 0)
                        row_mid = str(row.get("id") or "").strip().lower()
                        if row_ctx > 0:
                            if first_ctx == 0:
                                first_ctx = row_ctx
                                first_out = row_out
                            if target_mid and row_mid == target_mid:
                                matched_ctx = row_ctx
                                matched_out = row_out
                        if self._resolved_engine == "auto":
                            ob = str(row.get("owned_by") or "").lower()
                            mid = row_mid
                            if ob == "tensorfold":
                                self._resolved_engine = "tensorfold"
                            elif ob == "strata":
                                self._resolved_engine = "strata"
                            elif ob == "llamacpp":
                                self._resolved_engine = "llamacpp"
                            elif "clover" in mid or ob == "kapitsa":
                                self._resolved_engine = "clover"
                            elif ob == "splash" or "thinkingmachines/" in mid:
                                self._resolved_engine = "splash"
                            elif sys.platform != "darwin":
                                self._resolved_engine = "llamacpp"
                    disc_ctx = matched_ctx or first_ctx
                    disc_out = matched_out or first_out
                    if disc_ctx >= 16384:
                        self._backend_context_length = disc_ctx
                    if disc_out >= 4096:
                        self._backend_max_output_tokens = disc_out
        except Exception:
            ok = False
        self._models_ok_cache = ok
        self._models_cache_ts = now
        return ok

    async def _probe_llamacpp_slots(self) -> int:
        if self.resolved_engine != "llamacpp":
            return 0
        try:
            sess = await self.session()
            async with sess.get(f"{self.backend_url}/slots", timeout=aiohttp.ClientTimeout(total=1.5)) as r:
                if r.status == 200:
                    slots = await r.json()
                    if isinstance(slots, list):
                        active = sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing"))
                        self._llamacpp_active_slots = active
                        return active
        except Exception:
            pass
        return self._llamacpp_active_slots

    async def _probe_fast_ready(self) -> bool:
        if not self.fast_backend_url:
            return False
        now = time.monotonic()
        if now - self._fast_cache_ts < 2.0 and self._fast_cache_ts > 0.0:
            return self._fast_ok_cache
        ok = False
        try:
            sess = await self.session()
            async with sess.get(f"{self.fast_backend_url}/v1/models", timeout=aiohttp.ClientTimeout(total=2)) as r:
                if r.status == 200:
                    ok = True
                    try:
                        data = await r.json()
                        rows = data.get("data") or []
                        fast_mid = (self.fast_backend_model or "").strip().lower()
                        matched_ctx = 0
                        first_ctx = 0
                        for row in rows:
                            if not isinstance(row, dict):
                                continue
                            row_ctx = int(row.get("context_length") or row.get("max_input_tokens") or 0)
                            if row_ctx > 0:
                                if first_ctx == 0:
                                    first_ctx = row_ctx
                                if fast_mid and str(row.get("id") or "").strip().lower() == fast_mid:
                                    matched_ctx = row_ctx
                        disc_fast = matched_ctx or first_ctx
                        if disc_fast >= 16384:
                            self._fast_backend_context_length = disc_fast
                    except Exception:
                        pass
        except Exception:
            ok = False
        self._fast_ok_cache = ok
        self._fast_cache_ts = now
        return ok

    def _record_ttft_ms(self, ttft_ms: float) -> None:
        if ttft_ms > 0.0 and ttft_ms < 3_600_000.0:
            self._ttft_samples_ms.append(float(ttft_ms))

    def _ttft_percentiles_ms(self, fallback_p50: float = 0.0, fallback_p95: float = 0.0) -> tuple[float, float]:
        if self._ttft_samples_ms:
            vals = list(self._ttft_samples_ms)
            return _percentile(vals, 50.0), _percentile(vals, 95.0)
        return round(float(fallback_p50 or 0.0), 2), round(float(fallback_p95 or 0.0), 2)

    def _audit_four_zone_prefix(
        self,
        payload: dict[str, Any],
        *,
        lane_key: str,
        session_key: str | None = None,
    ) -> dict[str, Any] | None:
        """Compile payload into IPC-PHOTON 4-Zone contract and audit consecutive turns for cache busts."""
        if not isinstance(payload, dict):
            return None
        msgs = payload.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return None
        sys_parts: list[str] = []
        non_sys: list[dict[str, Any]] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            if role == "system":
                sys_parts.append(_text_of(m.get("content")))
            else:
                non_sys.append({"role": role, "content": _text_of(m.get("content"))})
        history_turns = non_sys[:-1] if len(non_sys) > 1 else []
        volatile_tail = non_sys[-1]["content"] if non_sys else ""
        model_cfg = {
            "model": str(payload.get("model") or ""),
            "reasoning_effort": str(payload.get("reasoning_effort") or ""),
            "enable_thinking": (payload.get("chat_template_kwargs") or {}).get("enable_thinking")
            if isinstance(payload.get("chat_template_kwargs"), dict)
            else None,
        }
        tools = payload.get("tools") if isinstance(payload.get("tools"), list) else ()
        compiled = ipc_photon.FourZonePrefixCompiler.compile(
            model_config=model_cfg,
            tools=tools,
            system_instruction="\n\n".join(p for p in sys_parts if p),
            history_turns=history_turns,
            volatile_tail=volatile_tail,
        )
        leaks = ipc_photon.CacheBustAuditor.scan_volatile_leaks(compiled)
        if leaks:
            self._ipc_volatile_leaks_total += len(leaks)
        if session_key:
            skey = f"{lane_key}:{session_key}"
        else:
            root_seed = str(payload.get("user") or payload.get("session_id") or "")
            if not root_seed:
                first_txt = non_sys[0]["content"][:256] if non_sys else ""
                root_seed = hashlib.sha256(
                    (str(payload.get("model") or "") + "|" + first_txt).encode("utf-8", errors="replace")
                ).hexdigest()[:16]
            skey = f"{lane_key}:{root_seed}"
        prev = self._ipc_prev_prompts.get(skey)
        self._ipc_prev_prompts[skey] = compiled
        self._ipc_prev_prompts.move_to_end(skey)
        while len(self._ipc_prev_prompts) > 64:
            self._ipc_prev_prompts.popitem(last=False)

        self._ipc_audits_total += 1
        if prev is None:
            rep_dict = {
                "lane": lane_key,
                "cache_healthy": True,
                "busted_zone": "none",
                "prefix_hit_ratio": 1.0,
                "warnings": list(leaks),
                "first_turn": True,
            }
            self._ipc_last_report = rep_dict
            return rep_dict

        rep = ipc_photon.CacheBustAuditor.audit(prev, compiled)
        self._ipc_hit_ratio_sum += float(rep.prefix_hit_ratio)
        self._ipc_hit_ratio_n += 1
        if not rep.cache_healthy:
            self._ipc_cache_bust_count += 1
            bz = str(rep.busted_zone or "")
            zkey = "zone1" if bz.startswith("zone1") else ("zone2" if bz.startswith("zone2") else ("zone3" if bz.startswith("zone3") else bz))
            if zkey in self._ipc_busts_by_zone:
                self._ipc_busts_by_zone[zkey] += 1
        rep_dict = rep.to_dict()
        rep_dict["lane"] = lane_key
        rep_dict["first_turn"] = False
        self._ipc_last_report = rep_dict
        return rep_dict

    def ipc_photon_telemetry(self) -> dict[str, Any]:
        audited_ratio = (
            round(self._ipc_hit_ratio_sum / self._ipc_hit_ratio_n, 4)
            if self._ipc_hit_ratio_n > 0
            else None
        )
        return {
            "enabled": True,
            "audits_total": self._ipc_audits_total,
            "consecutive_turn_audits": self._ipc_hit_ratio_n,
            "cache_bust_count": self._ipc_cache_bust_count,
            "busts_by_zone": dict(self._ipc_busts_by_zone),
            "volatile_leak_warnings": self._ipc_volatile_leaks_total,
            "audited_prefix_hit_ratio": audited_ratio,
            "tracked_sessions": len(self._ipc_prev_prompts),
            "last_report": self._ipc_last_report,
        }

    async def _probe_splash_prometheus(self, base_url: str | None, *, cache_kind: str) -> dict[str, Any]:
        """Query Splash `/metrics` Prometheus exposition for real VRAM, cache hit rate, and TTFT."""
        if not base_url:
            return {}
        now = time.monotonic()
        if cache_kind == "primary":
            if now - self._primary_prom_ts < 2.0 and self._primary_prom_ts > 0.0:
                return self._primary_prom_cache
        else:
            if now - self._fast_prom_ts < 2.0 and self._fast_prom_ts > 0.0:
                return self._fast_prom_cache
        out: dict[str, Any] = {}
        try:
            sess = await self.session()
            async with sess.get(f"{base_url.rstrip('/')}/metrics", timeout=aiohttp.ClientTimeout(total=1.5)) as r:
                if r.status == 200:
                    text = await r.text()
                    plain, labeled = _parse_prometheus_metrics(text)
                    if "splash_memory_current_bytes" in plain or "splash_ready" in plain:
                        mem_cur = plain.get("splash_memory_current_bytes", 0.0)
                        mem_peak = plain.get("splash_memory_peak_bytes", 0.0)
                        kv_bytes = plain.get("splash_kv_allocated_bytes", 0.0)
                        reused = plain.get("splash_cache_reused_tokens_total", 0.0)
                        prefill_rows = plain.get(
                            "splash_target_prefill_rows_total",
                            plain.get("splash_scheduler_prefill_rows_total", 0.0),
                        )
                        c_hits = plain.get("splash_cache_hits_total", 0.0)
                        c_miss = plain.get("splash_cache_cold_misses_total", 0.0)
                        pressure = "normal"
                        thermal = "nominal"
                        for name, lbls, val in labeled:
                            if name == "splash_memory_pressure" and val >= 0.5:
                                pressure = lbls.get("state", pressure)
                            elif name == "splash_thermal_state" and val >= 0.5:
                                thermal = lbls.get("state", thermal)
                        hit_ratio: float | None = None
                        if (reused + prefill_rows) > 0.0:
                            hit_ratio = round(reused / (reused + prefill_rows), 4)
                        elif (c_hits + c_miss) > 0.0:
                            hit_ratio = round(c_hits / (c_hits + c_miss), 4)
                        out = {
                            "ok": bool(plain.get("splash_ready", 1.0) >= 0.5),
                            "vram_gb": round(mem_cur / (1024.0 ** 3), 2),
                            "peak_gb": round(mem_peak / (1024.0 ** 3), 2),
                            "kv_gb": round(kv_bytes / (1024.0 ** 3), 2),
                            "active_lanes": int(plain.get("splash_frontend_active", 0.0)),
                            "waiting_lanes": int(plain.get("splash_frontend_waiting", 0.0)),
                            "cache_hits_total": int(c_hits),
                            "cache_misses_total": int(c_miss),
                            "cache_reused_tokens": int(reused),
                            "prefill_rows_total": int(prefill_rows),
                            "prefix_hit_ratio": hit_ratio,
                            "ttft_p50_ms": round(plain.get("splash_ttft_p50_milliseconds", 0.0), 2),
                            "ttft_p95_ms": round(plain.get("splash_ttft_p95_milliseconds", 0.0), 2),
                            "memory_pressure": pressure,
                            "thermal_state": thermal,
                        }
                    elif "tensorfold:requests_running" in plain:
                        q_tot = plain.get("tensorfold:prefix_cache_queries_total", 0.0)
                        h_tot = plain.get("tensorfold:prefix_cache_hits_total", 0.0)
                        d_tot = plain.get("tensorfold:spec_decode_num_draft_tokens_total", 0.0)
                        a_tot = plain.get("tensorfold:spec_decode_num_accepted_tokens_total", 0.0)
                        out = {
                            "ok": True,
                            "active_lanes": int(plain.get("tensorfold:requests_running", 0.0)),
                            "waiting_lanes": int(plain.get("tensorfold:requests_waiting", 0.0)),
                            "cache_reused_tokens": int(h_tot),
                            "prefill_rows_total": int(q_tot),
                            "prefix_hit_ratio": round(h_tot / q_tot, 4) if q_tot > 0 else None,
                            "spec_accept_rate": round(a_tot / d_tot, 4) if d_tot > 0 else None,
                        }
        except Exception:
            out = {}
        if cache_kind == "primary":
            self._primary_prom_cache = out
            self._primary_prom_ts = now
        else:
            self._fast_prom_cache = out
            self._fast_prom_ts = now
        return out

    async def _probe_specialist_telemetry(self) -> dict[str, Any]:
        """Query specialist backend (TensorFold /health + /metrics or Splash /metrics) for real VRAM & spec stats."""
        if not self.specialist_backend_url:
            return {}
        now = time.monotonic()
        if now - self._specialist_tel_ts < 2.0 and self._specialist_tel_ts > 0.0:
            return self._specialist_tel_cache
        base = self.specialist_backend_url.rstrip("/")
        out: dict[str, Any] = {"ok": False, "url": base, "model": self.specialist_backend_model or ""}
        try:
            sess = await self.session()
            async with sess.get(f"{base}/health", timeout=aiohttp.ClientTimeout(total=1.5)) as r:
                if r.status == 200:
                    h = await r.json()
                    if isinstance(h, dict):
                        out["ok"] = str(h.get("status") or "ok").lower() == "ok"
                        out["version"] = h.get("version") or ""
                        out["backend"] = h.get("backend") or ""
                        out["max_batch_size"] = int(h.get("max_batch_size") or 0)
                        mem = h.get("memory")
                        if isinstance(mem, dict):
                            act = float(mem.get("active") or 0.0)
                            pk = float(mem.get("peak") or act)
                            if act > 0:
                                out["vram_gb"] = round(act / (1024.0 ** 3), 2)
                                out["peak_gb"] = round(pk / (1024.0 ** 3), 2)
                        live = h.get("live")
                        if isinstance(live, dict):
                            out["decode_tps"] = round(float(live.get("decode_tokens_per_second") or 0.0), 1)
                            out["prefill_tps"] = round(float(live.get("prefill_tokens_per_second") or 0.0), 1)
                            out["active_lanes"] = int(live.get("connections") or 0)
                            out["waiting_lanes"] = int(live.get("waiting") or 0)
            async with sess.get(f"{base}/metrics", timeout=aiohttp.ClientTimeout(total=1.5)) as rm:
                if rm.status == 200:
                    plain, labeled = _parse_prometheus_metrics(await rm.text())
                    if "tensorfold:requests_running" in plain or "tensorfold:prompt_tokens_total" in plain:
                        out["ok"] = True
                        out["active_lanes"] = int(plain.get("tensorfold:requests_running", out.get("active_lanes", 0)))
                        out["waiting_lanes"] = int(plain.get("tensorfold:requests_waiting", out.get("waiting_lanes", 0)))
                        q_tot = plain.get("tensorfold:prefix_cache_queries_total", 0.0)
                        h_tot = plain.get("tensorfold:prefix_cache_hits_total", 0.0)
                        d_tot = plain.get("tensorfold:spec_decode_num_draft_tokens_total", 0.0)
                        a_tot = plain.get("tensorfold:spec_decode_num_accepted_tokens_total", 0.0)
                        out["prefix_queries_total"] = int(q_tot)
                        out["prefix_hits_total"] = int(h_tot)
                        out["prefix_hit_ratio"] = round(h_tot / q_tot, 4) if q_tot > 0 else None
                        out["spec_draft_tokens_total"] = int(d_tot)
                        out["spec_accepted_tokens_total"] = int(a_tot)
                        out["spec_accept_rate"] = round(a_tot / d_tot, 4) if d_tot > 0 else None
                        lost_changed = 0
                        bust_lookups = 0
                        for name, lbls, val in labeled:
                            if name == "tensorfold:prompt_cache_lost_tokens_total" and lbls.get("reason") == "prompt_changed":
                                lost_changed += int(val)
                            elif name == "tensorfold:prompt_cache_lookups_total" and lbls.get("reason") == "prompt_changed":
                                bust_lookups += int(val)
                        out["prompt_cache_lost_tokens"] = lost_changed
                        out["prompt_changed_busts"] = bust_lookups
                    elif "splash_memory_current_bytes" in plain:
                        out["ok"] = bool(plain.get("splash_ready", 1.0) >= 0.5)
                        out["vram_gb"] = round(plain.get("splash_memory_current_bytes", 0.0) / (1024.0 ** 3), 2)
                        out["peak_gb"] = round(plain.get("splash_memory_peak_bytes", 0.0) / (1024.0 ** 3), 2)
                        reused = plain.get("splash_cache_reused_tokens_total", 0.0)
                        p_rows = plain.get("splash_target_prefill_rows_total", 0.0)
                        out["prefix_hit_ratio"] = round(reused / (reused + p_rows), 4) if (reused + p_rows) > 0 else None
        except Exception:
            pass
        self._specialist_tel_cache = out
        self._specialist_tel_ts = now
        return out

    async def _splash_metrics_snapshot(self, ready: bool) -> dict[str, Any]:
        is_clover = self.resolved_engine == "clover"
        is_strata = self.resolved_engine == "strata"
        is_llamacpp = self.resolved_engine == "llamacpp"
        is_tensorfold = self.resolved_engine == "tensorfold"
        is_hyb = self.is_hybrid

        # Query real Prometheus / health metrics across all configured Triad backends in parallel!
        prim_prom_coro = self._probe_splash_prometheus(self.backend_url, cache_kind="primary") if ready else asyncio.sleep(0, result={})
        fast_ready_coro = self._probe_fast_ready() if is_hyb else asyncio.sleep(0, result=False)
        fast_prom_coro = self._probe_splash_prometheus(self.fast_backend_url, cache_kind="fast") if (is_hyb and self.fast_backend_url) else asyncio.sleep(0, result={})
        spec_tel_coro = self._probe_specialist_telemetry() if self.specialist_backend_url else asyncio.sleep(0, result={})
        prim_prom, fast_ready, fast_prom, spec_tel = await asyncio.gather(
            prim_prom_coro, fast_ready_coro, fast_prom_coro, spec_tel_coro
        )

        os_active_gb, rss_gb = (0.0, 0.0)
        if ready and not prim_prom.get("vram_gb"):
            os_active_gb, rss_gb = await self._get_backend_memory_gb()
        primary_vram_gb = float(prim_prom.get("vram_gb") or os_active_gb or 0.0)
        fast_vram_gb = float(fast_prom.get("vram_gb") or 0.0) if fast_ready else 0.0
        specialist_vram_gb = float(spec_tel.get("vram_gb") or 0.0) if spec_tel.get("ok") else 0.0
        active_gb = round(primary_vram_gb + fast_vram_gb + specialist_vram_gb, 2)
        if active_gb > self._splash_peak_gb:
            self._splash_peak_gb = active_gb
        peak_sum = round(
            float(prim_prom.get("peak_gb") or primary_vram_gb)
            + (float(fast_prom.get("peak_gb") or fast_vram_gb) if fast_ready else 0.0)
            + (float(spec_tel.get("peak_gb") or specialist_vram_gb) if spec_tel.get("ok") else 0.0),
            2,
        )

        kt = self._kapitsa_telemetry if is_clover else {}
        llama_slots = (await self._probe_llamacpp_slots()) if (is_llamacpp and ready) else 0
        backend_live_lanes = (
            int(prim_prom.get("active_lanes") or 0)
            + int(fast_prom.get("active_lanes") or 0)
            + int(spec_tel.get("active_lanes") or 0)
        )
        if is_clover:
            n_active = max(len(self._inflight), int(kt.get("active_requests") or 0))
        elif is_llamacpp:
            n_active = max(len(self._inflight), llama_slots)
        else:
            n_active = max(len(self._inflight), backend_live_lanes)

        if is_clover and kt:
            k_dec = float(kt.get("decode_tok_s") or 0.0)
            k_cyc = int(kt.get("cycles") or 0)
            k_comp = int(kt.get("last_completion_tokens") or 0)
            k_tps_step = round(k_comp / k_cyc, 2) if k_cyc > 0 and k_comp > 0 else self._splash_tok_per_step_ema
            k_served = int(kt.get("tokens_served") or 0)
            if k_dec > 0.0:
                self._splash_last_tps = round(k_dec * max(1, min(8, n_active or 1)), 1) if n_active > 1 else round(k_dec, 1)
                if self._splash_tps_ema <= 0.0:
                    self._splash_tps_ema = self._splash_last_tps
            if k_tps_step > 0.0:
                self._splash_tok_per_step_ema = k_tps_step
            if k_served > self._splash_total_tokens:
                self._splash_total_tokens = k_served

        # Real observed TPS only (never fabricate synthetic n_active * 140.0)
        spec_live_tps = float(spec_tel.get("decode_tps") or 0.0)
        if n_active > 0:
            if self._splash_tps_ema > 0.0:
                live_tps = self._splash_tps_ema
            elif self._splash_last_tps > 0.0:
                live_tps = self._splash_last_tps
            elif spec_live_tps > 0.0:
                live_tps = spec_live_tps
            else:
                live_tps = 0.0
        else:
            live_tps = 0.0
        per_lane_tps = round(live_tps / max(1, n_active), 1) if n_active > 0 else 0.0
        lanes_out = [
            {
                "slot": info["slot"],
                "req_id": rid,
                "state": "decode",
                "tokens": 0,
                "think_tokens": info["think_budget"],
                "tps": per_lane_tps,
                "tok_per_step": round(self._splash_tok_per_step_ema, 2),
            }
            for rid, info in sorted(self._inflight.items(), key=lambda kv: kv[1]["slot"])
        ]

        kv_real = round(float(prim_prom.get("kv_gb") or 0.0) + float(fast_prom.get("kv_gb") or 0.0), 2)
        weights_gb = round(max(0.0, active_gb - kv_real), 2) if active_gb > 0.0 else 0.0
        kv_est = kv_real if kv_real > 0.0 else round(rss_gb, 2)

        # Real prefix cache hit ratio aggregated across Triad backends (never hardcoded 1.0)
        cached_tok = (
            int(prim_prom.get("cache_reused_tokens") or 0)
            + int(fast_prom.get("cache_reused_tokens") or 0)
            + int(spec_tel.get("prefix_hits_total") or 0)
            + (int((kt.get("live") or {}).get("cached_tokens") or kt.get("last_cached_tokens") or 0) if is_clover else 0)
        )
        total_prefill_denom = (
            int(prim_prom.get("cache_reused_tokens") or 0)
            + int(prim_prom.get("prefill_rows_total") or 0)
            + int(fast_prom.get("cache_reused_tokens") or 0)
            + int(fast_prom.get("prefill_rows_total") or 0)
            + int(spec_tel.get("prefix_queries_total") or 0)
        )
        ipc_tel = self.ipc_photon_telemetry()
        if total_prefill_denom > 0:
            real_prefix_hit_ratio = round(cached_tok / total_prefill_denom, 4)
        elif ipc_tel.get("audited_prefix_hit_ratio") is not None:
            real_prefix_hit_ratio = float(ipc_tel["audited_prefix_hit_ratio"])
        else:
            real_prefix_hit_ratio = 0.0

        # Real TTFT p50/p95 (proxy observed window, falling back to real Splash Prometheus percentiles)
        fb_p50 = float(prim_prom.get("ttft_p50_ms") or fast_prom.get("ttft_p50_ms") or 0.0)
        fb_p95 = float(prim_prom.get("ttft_p95_ms") or fast_prom.get("ttft_p95_ms") or 0.0)
        ttft_p50_ms, ttft_p95_ms = self._ttft_percentiles_ms(fallback_p50=fb_p50, fallback_p95=fb_p95)

        spec_accept_rate = spec_tel.get("spec_accept_rate")
        if spec_accept_rate is None and prim_prom.get("spec_accept_rate") is not None:
            spec_accept_rate = prim_prom.get("spec_accept_rate")

        swap_stats = metal_swap.get_metal_swap_coordinator().stats()
        total_cache_busts = int(ipc_tel["cache_bust_count"]) + int(spec_tel.get("prompt_changed_busts") or 0)

        if is_hyb:
            if sys.platform != "darwin":
                drafter_label = f"Dual-Brain CUDA (Strata-Inkling 8L + {'Fast 8L' if fast_ready else 'Fast offline'} · DSpark + Visión)"
            else:
                drafter_label = (
                    f"Triad Metal (Splash 8L + {'Fast 8L' if fast_ready else 'Fast offline'}"
                    + (" + Specialist" if spec_tel.get("ok") else "")
                    + " · DFlash2)"
                )
        elif is_strata:
            drafter_label = "Strata-Inkling 0.1.70 (CUDA/HIP · DSpark + KV k8v4 + Visión)"
        elif is_llamacpp:
            drafter_label = "llama.cpp CUDA/Vulkan (DFlash2/DSpark + FlashAttn)"
        elif is_tensorfold:
            drafter_label = "dflash2-nvfp4-32k (TensorFold Metal)"
        elif is_clover:
            drafter_label = "dflash2-b8 + VCORESET (Kapitsa Clover Multi-Canal)"
        else:
            drafter_label = "dflash2-5L-top16 (Splash Metal · Visión)"
        max_l = (8 if self.eco_mode else 16) if is_hyb else (4 if self.eco_mode else 8)
        model_label = f"{self.fast_backend_model} + {self.backend_model}" if is_hyb else self.backend_model
        return {
            "engine": {
                "model": model_label,
                "drafter": drafter_label,
                "active_lanes": n_active,
                "max_lanes": max_l,
                "aggregate_tps": round(live_tps, 1),
                "last_aggregate_tps": round(self._splash_last_tps, 1),
                "dflash2_avg_tok_per_step": round(self._splash_tok_per_step_ema, 2),
                "spec_accept_rate": spec_accept_rate,
                "step_ms_ema": round(self._splash_step_ms_ema, 2),
                "ttft_p50_ms": ttft_p50_ms,
                "ttft_p95_ms": ttft_p95_ms,
                "total_tokens_emitted": self._splash_total_tokens,
            },
            "memory": {
                "active_gb": active_gb,
                "peak_gb": round(max(self._splash_peak_gb, active_gb), 2),
                "weights_gb": weights_gb,
                "pool_kv_gb": kv_est,
                "primary_vram_gb": round(primary_vram_gb, 2),
                "fast_vram_gb": round(fast_vram_gb, 2),
                "specialist_vram_gb": round(specialist_vram_gb, 2),
                "prefix_cached_tokens": cached_tok,
                "prefix_hit_ratio": real_prefix_hit_ratio,
                "cache_bust_count": total_cache_busts,
                "idle_shrink_events": 0,
                "memory_pressure": prim_prom.get("memory_pressure") or fast_prom.get("memory_pressure") or "normal",
                "thermal_state": prim_prom.get("thermal_state") or fast_prom.get("thermal_state") or "nominal",
            },
            "metal_swap": swap_stats,
            "ipc_photon": ipc_tel,
            "backends": {
                "primary": {"url": self.backend_url, "model": self.backend_model, "ready": ready, **prim_prom},
                "fast": {"url": self.fast_backend_url, "model": self.fast_backend_model, "ready": fast_ready, **fast_prom} if self.fast_backend_url else None,
                "specialist": spec_tel if self.specialist_backend_url else None,
            },
            "lanes": lanes_out,
        }

    async def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=1800)
            connector = aiohttp.TCPConnector(limit=128)
            self._session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        return self._session

    def get_memory_auth(self) -> memory_store.LocalMemoryAuth:
        env_path = os.environ.get("APEX_MEMORY_TOKEN_PATH", "").strip()
        expected = (
            Path(env_path).expanduser()
            if env_path
            else (memory_store.get_app_support_dir() / "runtime" / "memory.token")
        )
        if self._memory_auth is None or self._memory_auth.token_path != expected:
            self._memory_auth = memory_store.LocalMemoryAuth(token_path=expected, auto_create=True)
        return self._memory_auth

    def get_memory_store(self, namespace: str) -> memory_store.MemoryStore:
        ns = str(namespace or "default").strip() or "default"
        db_path = memory_store.default_memory_db_path(ns)
        cache_key = str(db_path)
        store = self._memory_stores.get(cache_key)
        if store is not None:
            self._memory_stores.move_to_end(cache_key)
            return store
        while len(self._memory_stores) >= max(1, int(self._memory_store_pool_max)):
            evicted_key, evicted_store = self._memory_stores.popitem(last=False)
            self._memory_store_namespaces.pop(evicted_key, None)
            try:
                evicted_store.close()
            except Exception:
                pass
        store = memory_store.MemoryStore(db_path=db_path, namespace=ns)
        self._memory_stores[cache_key] = store
        self._memory_store_namespaces[cache_key] = ns
        return store

    def get_project_store(self) -> projects.ProjectStore:
        cfg = (
            os.environ.get("APEX_PROJECTS_DIR", "").strip(),
            os.environ.get("APEX_MEMORY_DIR", "").strip(),
        )
        if self._project_store is None or self._project_store_cfg != cfg:
            self._project_store = projects.ProjectStore(enterprise_mode=False)
            self._project_store_cfg = cfg
        return self._project_store

    def delete_memory_namespace_db(self, namespace: str) -> list[str]:
        ns = str(namespace or "").strip()
        if not ns:
            return []
        db_path = memory_store.default_memory_db_path(ns)
        cache_key = str(db_path)
        evicted = self._memory_stores.pop(cache_key, None)
        self._memory_store_namespaces.pop(cache_key, None)
        if evicted is not None:
            try:
                evicted.close()
            except Exception:
                pass
        removed: list[str] = []
        for cand in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
            if cand.is_file():
                try:
                    cand.unlink()
                    removed.append(cand.name)
                except OSError:
                    pass
        return removed

    @staticmethod
    def _encode_captured_header(captured: list[dict[str, Any]]) -> str:
        compact = [
            {
                "id": str(c.get("id") or ""),
                "text": str(c.get("text") or "")[:220],
                "category": str(c.get("category") or "project_fact"),
                "action": str(c.get("action") or "saved"),
                "namespace": str(c.get("namespace") or ""),
                "project_id": str(c.get("project_id") or ""),
            }
            for c in captured[:3]
            if isinstance(c, dict) and c.get("id") and c.get("text")
        ]
        if not compact:
            return ""
        return json.dumps(compact, ensure_ascii=True, separators=(",", ":"))

    @staticmethod
    def _append_zone4_user_tail(messages: list[dict[str, Any]], block: str) -> list[dict[str, Any]]:
        if not block or not messages:
            return messages
        out = [dict(m) for m in messages]
        for idx in range(len(out) - 1, -1, -1):
            if out[idx].get("role") == "user":
                content = out[idx].get("content")
                if isinstance(content, list):
                    out[idx]["content"] = [*list(content), {"type": "text", "text": f"\n\n{block}"}]
                else:
                    out[idx]["content"] = f"{str(content or '')}\n\n{block}"
                break
        return out

    def _build_zone4_memory_block(
        self,
        body: dict[str, Any],
        bound_project: dict[str, Any] | None = None,
    ) -> tuple[str, list[str]]:
        if memory_store.get_memory_mode() != "deterministic":
            return "", []
        mem_ns = str(body.get("apex_memory_namespace") or "").strip()
        if not mem_ns:
            return "", []
        messages = body.get("messages") or []
        non_sys = [m for m in messages if m.get("role") != "system"]
        user_msgs = [m for m in non_sys if m.get("role") == "user"]
        current_q = _text_of(user_msgs[-1].get("content")).strip() if user_msgs else ""
        if not current_q:
            return "", []
        mem_repo = str(body.get("apex_memory_repo_root") or "").strip() or None
        sess_id = str(body.get("apex_session_id") or body.get("session_id") or "").strip()
        raw_turn = body.get("apex_turn_index")
        if raw_turn is not None:
            try:
                turn_idx = int(raw_turn)
            except (TypeError, ValueError):
                turn_idx = len(user_msgs)
        else:
            turn_idx = len(user_msgs)
        parts: list[str] = []
        pb_ids: list[str] = []
        recalled_ids: set[str] = set()
        try:
            store = self.get_memory_store(mem_ns)
            recalled = store.recall(
                current_q,
                mem_ns,
                limit=memory_store.AUTO_INJECT_MAX_LIMIT,
                min_score=memory_store.AUTO_INJECT_MIN_SCORE,
                repo_root=mem_repo,
                include_stale=False,
                auto_inject=True,
                update_hits=False,
                session_id=sess_id,
                turn_index=turn_idx,
                enable_bilingual=True,
            )
            recalled_ids = {str(it.get("id") or "") for it in recalled if it.get("id")}
            pb_ids = [
                str(it.get("id") or "")
                for it in recalled
                if (it.get("type") or it.get("item_type")) == "playbook" and it.get("id")
            ]
            recalled_xml = memory_store.format_recalled_context(
                recalled, max_chars=1200, constraints_only=True
            )
            if recalled_xml:
                parts.append(recalled_xml)
        except Exception:
            pass
        if bound_project:
            instr = str(bound_project.get("instructions") or "").strip()
            instr_fid = str(bound_project.get("instructions_fact_id") or "").strip()
            if instr and (not instr_fid or instr_fid not in recalled_ids):
                safe_instr = instr[:500].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                parts.insert(
                    0,
                    f'<project_instructions role="active_specification">{safe_instr}</project_instructions>',
                )
        combined = "\n\n".join(p for p in parts if p).strip()
        if len(combined) > 1400:
            combined = combined[:1400]
        return combined, pb_ids

    def _record_deep_turn_memory(
        self,
        namespace: str,
        repo_root: str | None,
        session_id: str,
        request_text: str,
        answer_text: str,
        *,
        verified_by_oracle: bool = False,
    ) -> None:
        if not namespace or not answer_text or not answer_text.strip():
            return
        try:
            store = self.get_memory_store(namespace)
            if verified_by_oracle:
                snippet = f"Request: {request_text[:600]}\nVerified Output: {answer_text.strip()[:1400]}"
                ep_kind = "verified_turn"
                ep_trust = "verified_oracle"
                ep_verifier = "deterministic_oracle"
            else:
                snippet = f"Request: {request_text[:600]}\nResponse: {answer_text.strip()[:1400]}"
                ep_kind = "unverified_turn"
                ep_trust = "assistant_observed"
                ep_verifier = ""
            store.store_episode(
                namespace,
                snippet,
                kind=ep_kind,
                session_id=session_id,
                trust_level=ep_trust,
                verified_by=ep_verifier,
                repo_root=repo_root,
            )
        except Exception:
            pass

    def _record_deep_oracle_lesson(
        self,
        namespace: str,
        repo_root: str | None,
        session_id: str,
        swarm_obj: Any,
        problem_kind: str = "general",
        recalled_playbook_ids: list[str] | None = None,
    ) -> None:
        if not namespace:
            return
        try:
            store = self.get_memory_store(namespace)
            oracle_ok = bool(getattr(swarm_obj, "last_oracle_verified", False))
            oracle_failed = bool(getattr(swarm_obj, "last_oracle_failed", False))
            for pb_id in recalled_playbook_ids or []:
                if not pb_id:
                    continue
                if oracle_ok:
                    try:
                        store.record_playbook_outcome(pb_id, True, source="deterministic_oracle")
                    except Exception:
                        pass
                elif oracle_failed:
                    try:
                        store.record_playbook_outcome(pb_id, False, source="deterministic_oracle")
                    except Exception:
                        pass
            if not oracle_ok:
                return
            err_sig = str(getattr(swarm_obj, "recovered_error_signature", "") or "").strip()
            guardrail = str(getattr(swarm_obj, "recovered_guardrail", "") or "").strip()
            if not err_sig:
                trace = getattr(swarm_obj, "trace", None) or []
                for row in trace:
                    if not isinstance(row, dict):
                        continue
                    row_err = str(row.get("error") or row.get("stderr") or row.get("fail_reason") or "").strip()
                    row_rc = row.get("returncode")
                    row_failed = (
                        (row.get("ok") is False)
                        or (isinstance(row_rc, int) and row_rc != 0)
                        or bool(row_err)
                    )
                    if row_failed and row_err:
                        lines = [ln.strip() for ln in row_err.splitlines() if ln.strip()]
                        err_sig = (lines[-1] if lines else row_err)[:160]
                        break
            if not err_sig:
                return
            pk = str(problem_kind or "general").strip() or "general"
            if not guardrail:
                guardrail = f"Avoid recurring {pk} oracle failure ({err_sig[:120]}); verify edge cases before finalizing."
            store.record_oracle_lesson(
                namespace,
                error_signature=err_sig[:180],
                guardrail=guardrail[:240],
                scope_pattern=f"apex_deep:{pk}",
                session_id=session_id,
                verified_by="deterministic_oracle",
                repo_root=repo_root,
            )
        except Exception:
            pass

    async def close(self):
        await self.audio_transcriber.unload()
        for _st in list(self._memory_stores.values()):
            try:
                _st.close()
            except Exception:
                pass
        self._memory_stores.clear()
        self._memory_store_namespaces.clear()
        if self._session is not None and not self._session.closed:
            await self._session.close()

    def _fast_model_supports_vision(self) -> bool:
        """Return True if the configured fast backend model supports multimodal image_url inputs."""
        if not self.is_hybrid:
            return False
        fm = str(self.fast_backend_model or "").lower()
        if not fm or "clover" in fm or "text-only" in fm:
            return False
        # Qwen3.5 / Qwen3.6 / Qwen2.5-VL / Gemini / GPT-4o / Claude / Pixtral / Gemma-3 are natively multimodal
        return any(
            k in fm
            for k in (
                "qwen3-6",
                "qwen3.6",
                "qwen36",
                "qwen3-5",
                "qwen3.5",
                "qwen35",
                "qwen2.5-vl",
                "qwen2-vl",
                "vl",
                "vision",
                "gemini",
                "gpt-4o",
                "gpt-5",
                "claude",
                "pixtral",
                "gemma-3",
            )
        )

    def _primary_model_is_text_only(self) -> bool:
        bm_low = str(self.backend_model or "").lower()
        return any(
            k in bm_low
            for k in ("deepseek", "muse", "clover", "codestral", "qwen3-coder", "kimi-k3", "inkling-small")
        )

    def _prepare_backend_payload(self, payload: dict[str, Any], *, use_fast: bool = False) -> dict[str, Any]:
        p = dict(payload)
        for _mem_k in (
            "apex_memory_namespace",
            "apex_memory_repo_root",
            "apex_memory_record",
            "apex_session_id",
            "apex_turn_index",
            "apex_memory_playbook_ids",
            "apex_project_id",
        ):
            p.pop(_mem_k, None)
        routed_fast = bool(use_fast and self.is_hybrid)
        target_model = self.fast_backend_model if routed_fast else self.backend_model
        p["model"] = target_model
        tm_low = str(target_model or "").lower()
        is_fast_nonthink = (self.resolved_engine == "clover") or routed_fast
        is_text_only_target = (
            (self.resolved_engine == "clover")
            or (routed_fast and ("clover" in tm_low) and not self._fast_model_supports_vision())
            or (not routed_fast and self._primary_model_is_text_only())
        )
        _mlx_only_keys = ("k_schedule", "moe_top_k", "loop_cd", "omega_max", "apc_beta", "expert_profile")
        if is_fast_nonthink:
            # Fast backend optimal settings: non-thinking mode + recommended sampling (top_p=0.95, top_k=20)
            p["reasoning_effort"] = "none"
            if self.resolved_engine == "mlx":
                p["thinking_token_budget"] = 0
            else:
                p.pop("thinking_token_budget", None)
            p.pop("thinking_budget", None)
            for _mk in _mlx_only_keys:
                p.pop(_mk, None)
            p.setdefault("top_p", 0.95)
            p.setdefault("top_k", 20)
        elif (self.resolved_engine == "tensorfold" or "exl3" in tm_low or "qwen" in tm_low) and not routed_fast:
            # TensorFold / EXL3 / Qwen backends use `thinking_budget`; strip unknown MLX fields on TensorFold/EXL3.
            is_tf_target = self.resolved_engine == "tensorfold" or "exl3" in tm_low
            tb = p.pop("thinking_token_budget", None) if is_tf_target else p.get("thinking_token_budget")
            if tb is not None and "thinking_budget" not in p:
                try:
                    tb_int = int(tb)
                    if tb_int > 0:
                        p["thinking_budget"] = tb_int
                except (TypeError, ValueError):
                    pass
            if is_tf_target:
                for _mk in _mlx_only_keys:
                    p.pop(_mk, None)
        elif self.resolved_engine == "mlx":
            if str(p.get("reasoning_effort") or "").strip().lower() in ("none", "off", "0", "false"):
                p.setdefault("thinking_token_budget", 0)
        elif self.resolved_engine != "mlx":
            for _mk in _mlx_only_keys:
                if _mk != "k_schedule":
                    p.pop(_mk, None)
        if p.get("tools") and ("qwen" in tm_low):
            ctk = dict(p.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = False
            p["chat_template_kwargs"] = ctk
            p.pop("reasoning_effort", None)
            p.pop("thinking_token_budget", None)
            p.pop("thinking_budget", None)
        if is_text_only_target:
            # Strip multimodal image blocks gracefully if any (text-only MoE fast backends like Clover)
            msgs = p.get("messages")
            if isinstance(msgs, list):
                clean_msgs = []
                for m in msgs:
                    if isinstance(m, dict) and isinstance(m.get("content"), list):
                        mc = dict(m)
                        mc["content"] = _text_of(m["content"])
                        clean_msgs.append(mc)
                    else:
                        clean_msgs.append(m)
                p["messages"] = clean_msgs
        if p.get("tools") and os.environ.get("APEX_IPC_CANONICAL_TOOLS", "1").strip().lower() not in ("0", "false", "no", "off"):
            p["tools"] = _canonicalize_tools_order(p["tools"])
        _max_ctx = self.effective_context_length(use_fast=use_fast)
        if _max_ctx > 0 and isinstance(p.get("messages"), list):
            _orig_msgs_prep = list(p["messages"])
            p, _ctx_meta = tool_opt.fit_request_to_context(p, max_context=_max_ctx, min_completion=1024, safety_margin=512)
            if apex_longctx_swarm is not None and apex_longctx_swarm.is_longctx_swarm_enabled():
                p["messages"] = apex_longctx_swarm.guard_messages_no_lossy_active_compaction(_orig_msgs_prep, p["messages"])
        return p

    async def _backend_accent_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Serialized 1-stream call to optional 3rd accent/architect backend (e.g. Qwen3.8-Flash-Next / DaisyRose / Gemma)."""
        if not (self.accent_backend_url and self.accent_backend_model):
            return await self._backend_chat(payload, use_fast=False)
        sess = await self.session()
        p = dict(payload)
        p["model"] = self.accent_backend_model
        p["stream"] = False
        for _mk in ("k_schedule", "moe_top_k", "loop_cd", "omega_max", "apc_beta", "expert_profile"):
            p.pop(_mk, None)
        tb = int(p.get("thinking_token_budget") or p.get("thinking_budget") or 0)
        p.pop("thinking_token_budget", None)
        if p.get("tools"):
            p["chat_template_kwargs"] = {"enable_thinking": False}
            p.pop("reasoning_effort", None)
            p.pop("thinking_budget", None)
        elif tb > 0:
            p["thinking_budget"] = tb
        _par_acc = os.environ.get("APEX_PARALLEL_SPECIALIST", "").strip().lower() in ("1", "true", "yes")
        _default_acc_ctx = "0" if _par_acc else "32768"
        _max_ctx = int(os.environ.get("APEX_ACCENT_MAX_CONTEXT", _default_acc_ctx) or 0)
        if _max_ctx > 0 and isinstance(p.get("messages"), list):
            p, _ = tool_opt.fit_request_to_context(p, max_context=_max_ctx, min_completion=1024, safety_margin=512)

        async def _do_accent_post() -> dict[str, Any]:
            for attempt in range(2):
                try:
                    async with sess.post(f"{self.accent_backend_url}/v1/chat/completions", json=p) as resp:
                        if resp.status == 200:
                            return await resp.json()
                except Exception:
                    if attempt == 0:
                        await asyncio.sleep(0.4)
            return await self._backend_chat(payload, use_fast=False)

        if _par_acc:
            return await _do_accent_post()
        async with self._accent_lock:
            return await _do_accent_post()

    async def _backend_specialist_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Serialized 1-stream call to the optional cross-family specialist backend (e.g. Qwen3.8-27B Q4/G64)."""
        if not (self.specialist_backend_url and self.specialist_backend_model):
            return await self._backend_chat(payload, use_fast=False)
        sess = await self.session()
        p = dict(payload)
        p["model"] = self.specialist_backend_model
        p["stream"] = False
        for _mk in ("k_schedule", "moe_top_k", "loop_cd", "omega_max", "apc_beta", "expert_profile"):
            p.pop(_mk, None)
        eff = str(p.get("reasoning_effort") or "").strip().lower()
        tb = int(p.get("thinking_token_budget") or p.get("thinking_budget") or 0)
        if (bool(p.get("tools")) or eff in ("none", "off")) and "qwen" in self.specialist_backend_model.lower():
            p["chat_template_kwargs"] = {"enable_thinking": False}
            p["thinking_budget"] = 0
            p["thinking_token_budget"] = 0
        elif tb > 0:
            p["thinking_budget"] = tb
            p["thinking_token_budget"] = tb
        p.setdefault("top_p", 0.95)
        p.setdefault("top_k", 20)
        _max_ctx = int(os.environ.get("APEX_SPECIALIST_MAX_CONTEXT", os.environ.get("APEX_MAX_CONTEXT", "24576")) or 24576)
        if _max_ctx > 0 and isinstance(p.get("messages"), list):
            _orig_spec_msgs = list(p["messages"])
            p, _ = tool_opt.fit_request_to_context(p, max_context=_max_ctx, min_completion=1024, safety_margin=512)
            if apex_longctx_swarm is not None and apex_longctx_swarm.is_longctx_swarm_enabled():
                p["messages"] = apex_longctx_swarm.guard_messages_no_lossy_active_compaction(_orig_spec_msgs, p["messages"])
                if apex_longctx_swarm.estimate_prompt_tokens(p["messages"]) + 1536 > _max_ctx:
                    for _mi in range(len(p["messages"]) - 1, -1, -1):
                        if isinstance(p["messages"][_mi], dict) and p["messages"][_mi].get("role") == "user":
                            _u_raw = _text_of(p["messages"][_mi].get("content"))
                            if len(_u_raw) > 6000:
                                _sl = apex_longctx_swarm.slice_for_context_window(
                                    _u_raw, _max_ctx, min_completion=1536, safety_margin=512
                                )
                                if _sl.sliced_prompt:
                                    _mc = dict(p["messages"][_mi])
                                    _mc["content"] = _replace_text_preserving_images(_mc.get("content"), _sl.sliced_prompt)
                                    p["messages"][_mi] = _mc
                            break
        if p.get("tools") and os.environ.get("APEX_IPC_CANONICAL_TOOLS", "1").strip().lower() not in ("0", "false", "no", "off"):
            p["tools"] = _canonicalize_tools_order(p["tools"])
        self._audit_four_zone_prefix(p, lane_key="specialist")

        async def _do_specialist_post() -> dict[str, Any]:
            t_spec0 = time.perf_counter()
            for attempt in range(3):
                try:
                    async with sess.post(f"{self.specialist_backend_url}/v1/chat/completions", json=p) as resp:
                        if resp.status in (429, 502, 503, 504) and attempt < 2:
                            await asyncio.sleep(0.5 * (attempt + 1))
                            continue
                        if resp.status != 200:
                            raise RuntimeError(f"Specialist HTTP {resp.status}: {(await resp.text())[:300]}")
                        out = await resp.json()
                        t_info = out.get("timings") if isinstance(out, dict) else None
                        if isinstance(t_info, dict) and float(t_info.get("prompt_ms") or 0.0) > 0.0:
                            self._record_ttft_ms(float(t_info["prompt_ms"]))
                        else:
                            self._record_ttft_ms((time.perf_counter() - t_spec0) * 1000.0)
                        return out
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.5 * (attempt + 1))
            raise RuntimeError("Specialist backend chat failed")

        _is_cloud_spec = any(
            h in str(self.specialist_backend_model or "").lower()
            for h in ("beam-", "muse", "deepseek", "kimi")
        )
        _par_spec = _is_cloud_spec or (
            os.environ.get("APEX_PARALLEL_SPECIALIST", "").strip().lower() in ("1", "true", "yes")
        )
        _excl_swap = bool(
            metal_swap.is_exclusive_swap_enabled()
            and self.specialist_backend_url
            and self.specialist_backend_model
        )
        if _excl_swap:
            async with metal_swap.get_metal_swap_coordinator().lease(
                "specialist", sess, peer_base_url=self.backend_url, enabled=True
            ):
                async with self._specialist_lock:
                    return await _do_specialist_post()
        if _par_spec:
            return await _do_specialist_post()
        async with self._specialist_lock:
            return await _do_specialist_post()

    async def vision_backend_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Route multimodal image_url calls to the Vision-capable lane (preferring multimodal fast lane when primary is text-only)."""
        if self._primary_model_is_text_only() and self._fast_model_supports_vision():
            return await self._backend_chat(payload, use_fast=True)
        if self._fast_model_supports_vision() and payload.get("prefer_fast_vision"):
            p2 = dict(payload)
            p2.pop("prefer_fast_vision", None)
            return await self._backend_chat(p2, use_fast=True)
        p2 = dict(payload)
        p2.pop("prefer_fast_vision", None)
        return await self._backend_chat(p2, use_fast=False)

    async def _backend_chat(self, payload: dict[str, Any], *, use_fast: bool = False) -> dict[str, Any]:
        sess = await self.session()
        routed_fast = bool(use_fast and self.is_hybrid)
        if self._backend_context_length is None:
            await self._probe_splash_ready()
        if routed_fast and self._fast_backend_context_length is None:
            await self._probe_fast_ready()
        target_url = self.fast_backend_url if routed_fast else self.backend_url
        p = self._prepare_backend_payload(payload, use_fast=routed_fast)
        p["stream"] = False
        self._audit_four_zone_prefix(p, lane_key="fast" if routed_fast else "primary")
        rid, conc = self._register_inflight(int(p.get("thinking_token_budget") or 0))
        t0 = time.perf_counter()
        last_err: Exception | None = None
        _excl_swap_prim = bool(
            (not routed_fast)
            and metal_swap.is_exclusive_swap_enabled()
            and self.specialist_backend_url
            and self.specialist_backend_model
        )
        async with metal_swap.get_metal_swap_coordinator().lease(
            "primary", sess, peer_base_url=self.specialist_backend_url, enabled=_excl_swap_prim
        ):
            try:
                for attempt in range(3):
                    try:
                        async with sess.post(f"{target_url}/v1/chat/completions", json=p) as resp:
                            if resp.status in (429, 502, 503, 504) and attempt < 2:
                                await asyncio.sleep(0.5 * (attempt + 1))
                                continue
                            if resp.status != 200:
                                raise RuntimeError(f"Backend HTTP {resp.status}: {(await resp.text())[:300]}")
                            out = await resp.json()
                            if not isinstance(out.get("timings"), dict):
                                dt_ms = max(1.0, (time.perf_counter() - t0) * 1000.0)
                                c_tok = int((out.get("usage") or {}).get("completion_tokens") or 0)
                                if c_tok > 0:
                                    out["timings"] = {
                                        "predicted_n": c_tok,
                                        "predicted_ms": dt_ms,
                                        "predicted_per_second": c_tok * 1000.0 / dt_ms,
                                    }
                            self._record_splash_timings(out, conc_at_start=conc)
                            return out
                    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                        last_err = exc
                        if attempt < 2:
                            await asyncio.sleep(0.5 * (attempt + 1))
                            continue
                        raise
                raise last_err or RuntimeError("Backend chat failed after retries")
            finally:
                self._inflight.pop(rid, None)

    async def run_tool_swarm(
        self,
        body: dict[str, Any],
        lanes: int,
        on_progress,
        route_reason: str = "",
        blackboard: Any = None,
        mem_store: Any = None,
        memory_namespace: str = "",
    ) -> tuple[dict[str, Any], str, dict[str, int]]:
        """Tier 1: Parallel Tool-Swarm sharing 100% of conversation + tools prefix via Zero-Copy KV."""
        _ts_ns = str(memory_namespace or body.get("apex_memory_namespace") or "").strip()
        _ts_store = mem_store
        if _ts_store is None and _ts_ns and memory_store.get_memory_mode() == "deterministic":
            try:
                _ts_store = self.get_memory_store(_ts_ns)
            except Exception:
                _ts_store = None
        return await tool_swarm.run_tool_swarm(
            self,
            body,
            lanes,
            on_progress,
            route_reason=route_reason,
            blackboard=blackboard,
            memory_store=_ts_store,
            memory_namespace=_ts_ns if _ts_store is not None else "",
        )

    async def maybe_pivot_to_english(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Language-agnostic English pivot (~0.4s with DFlash2, 0ms for English prompts).

        Translates non-English user prompts into clean English for stronger internal reasoning and
        routing while instructing the swarm to deliver all user-facing UI/text in the user's language.
        """
        req_model = str(body.get("model") or MODEL_AUTO).strip().rsplit("/", 1)[-1]
        if req_model == MODEL_FAST:
            return body, None
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        if max_tokens <= 256:
            return body, None
        messages = body.get("messages") or []
        if not messages or messages[-1].get("role") != "user":
            return body, None
        last_user = _text_of(messages[-1].get("content")).strip()
        user_head, art_sep, art_tail = last_user.partition("\n\n[Active Studio Artifact")
        user_head = user_head.strip()
        if not user_head or len(user_head) > 16000 or not looks_non_english(user_head):
            return body, None
        # Never expand trivial greetings/short conversational turns ("hola", "ok", "gracias") before routing!
        if len(user_head) < 24 and not _WEB_APP_RE.search(user_head) and not _SVG_RE.search(user_head):
            return body, None
        if _TITLE_PROMPT_RE.search(user_head) or should_skip_english_pivot(user_head):
            return body, None

        try:
            res = await self._backend_chat(
                {
                    "model": self.backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Translate the user request accurately into English and classify its intent. "
                            'Return ONLY a compact JSON object: {"lang":"<original language name>","english_prompt":"<faithful English translation>","kind":"web_app|svg|python|js|json|patch|research|general"}. '
                            "Use kind='web_app' for any interactive HTML/CSS/JS app, webpage, UI, dashboard, visualization, simulator, or browser game/clone (e.g. Pac-Man, Tetris, Snake).",
                        },
                        {"role": "user", "content": user_head},
                    ],
                    "max_tokens": min(4096, max(1024, len(user_head) // 2)),
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                },
                use_fast=bool(self.is_hybrid),
            )
            raw = (((res.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            meta = extract_json_object(raw)
            if not isinstance(meta, dict) or not isinstance(meta.get("english_prompt"), str):
                return body, None
            eng = meta["english_prompt"].strip()
            lang = str(meta.get("lang") or "the user's original language").strip()
            if not eng or lang.lower() in ("english", "en"):
                return body, None
            new_body = dict(body)
            new_msgs = [dict(m) for m in messages]
            pivoted_txt = (
                f"{eng}\n\n[Output language requirement: Write all user-facing UI text, labels, "
                f"messages, and explanations in {lang}.]"
            )
            if art_sep:
                pivoted_txt = f"{pivoted_txt}{art_sep}{art_tail}"
            new_msgs[-1]["content"] = _replace_text_preserving_images(messages[-1].get("content"), pivoted_txt)
            new_body["messages"] = new_msgs
            return new_body, {"lang": lang, "kind": str(meta.get("kind") or "").strip().lower(), "english_prompt": eng}
        except Exception:
            return body, None

    async def _recover_truncated_scratchpad(
        self,
        prompt: str,
        reasoning_text: str,
        agg_usage: dict[str, int],
    ) -> str:
        """Recover a concrete final answer when a reasoning lane hits max_tokens inside <think> with empty content."""
        if not reasoning_text or len(reasoning_text) < 40:
            return ""
        tail = reasoning_text[-4500:]
        out = await self._backend_chat(
            {
                "model": self.backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "A reasoning trace was cut off before emitting the final formatted answer. "
                        "Read the problem and the end of the scratchpad carefully, finish the final step concisely "
                        "without restarting from scratch, and output the concrete computed answer in the exact format "
                        "requested by the problem (using the actual number, expression, or option letter — NEVER output "
                        "literal placeholder tokens such as ellipses, question marks, TBD, or N/A).",
                    },
                    {
                        "role": "user",
                        "content": f"Problem:\n{prompt[:2500]}\n\nEnd of reasoning scratchpad:\n{tail}\n\n"
                        "Commit the concrete final answer now:",
                    },
                ],
                "max_tokens": 1024,
                "temperature": 0.0,
                "reasoning_effort": "minimal",
                "thinking_token_budget": 256,
            }
        )
        u = out.get("usage") or {}
        _add_swarm_usage(agg_usage, u)
        choice = (out.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            return ""
        ans = ((choice.get("message") or {}).get("content") or "").strip()
        if not ans:
            return ""
        # Reject placeholder-only boxed outputs like \boxed{...} or \boxed{?}
        bm = re.search(r"\\boxed\{([^{}]*)\}", ans)
        if bm and bm.group(1).strip().lower() in ("", "...", "…", "?", "tbd", "n/a", "none", "x"):
            return ""
        return ans

    async def _run_python_verifier_lanes(
        self,
        prompt: str,
        on_progress,
        agg_usage: dict[str, int],
        n_lanes: int = 2,
        max_turns: int = 3,
    ) -> tuple[list[tuple[str, str]], list[str]]:
        """Run independent multi-turn Python REPL sessions via tool-calling `run_python` in apex_sandbox."""
        return await tool_swarm.run_python_verifier_lanes(
            self, prompt, on_progress, agg_usage, n_lanes=n_lanes, max_turns=max_turns
        )

    async def _parallel_plan_search(
        self,
        prompt: str,
        contract: str,
        kind: str,
        on_progress,
        *,
        plan_lanes: int = 3,
        plan_effort: str = "minimal",
    ) -> tuple[str, dict[str, int]]:
        """Domain-agnostic Parallel PlanSearch: k orthogonal compact plans -> 1 winning merged blueprint."""
        return await web_svg_pipeline.plan_search_blueprint(
            self, prompt, contract, kind, on_progress, plan_lanes=plan_lanes, plan_effort=plan_effort
        )

    async def run_apex_deep(
        self,
        body: dict[str, Any],
        decision: RouteDecision,
        on_progress,
    ) -> tuple[dict[str, Any], str, dict[str, int]]:
        """Tier 2: Full ApexSwarm (PlanSearch + Sandbox CodeT + S* + Literal-Spec Audit + Contract Review)."""
        messages = body.get("messages") or []
        sys_parts = [_text_of(m.get("content")) for m in messages if m.get("role") in ("system", "developer")]
        non_sys = [m for m in messages if m.get("role") not in ("system", "developer")]

        _cur_q_hint = _text_of(non_sys[-1].get("content")).strip()[:1000] if non_sys else ""

        def _compact_prior_turn(role_s: str, text_s: str) -> str:
            t = (text_s or "").strip()
            if role_s == "assistant":
                # Strip large code/HTML/SVG blocks from older turns so unrelated past artifacts never contaminate a new task.
                t = re.sub(
                    r"```[a-zA-Z0-9_+-]*\s*\n[\s\S]{600,}?```",
                    "[Previous generated code/artifact omitted]",
                    t,
                )
                low = t.lower()
                if len(t) > 900 and ("<!doctype html" in low or "<html" in low or low.startswith("<svg")):
                    t = "[Previous generated HTML/SVG artifact omitted]"
            if len(t) > 1600:
                try:
                    from inkling_lab.photon_context import compact_text_with_engram

                    t = compact_text_with_engram(t, query=_cur_q_hint, max_chars=1600)
                except Exception:
                    t = t[:1600] + " ...[trimmed]"
            return t

        current_request = ""
        prior_parts: list[str] = []
        if non_sys:
            last_m = non_sys[-1]
            cur_txt = _text_of(last_m.get("content")).strip()
            if last_m.get("role") == "user" and cur_txt.lower().startswith(("/apex ", "/swarm ", "/research ", "/investiga ")):
                cur_txt = cur_txt.split(" ", 1)[1].strip()
            current_request = cur_txt
            for m in non_sys[:-1][-6:]:
                r_s = str(m.get("role") or "user")
                ct = _compact_prior_turn(r_s, _text_of(m.get("content")))
                if ct:
                    prior_parts.append(f"[{r_s}]\n{ct}")

        contract = "\n".join(p for p in sys_parts if p.strip())
        if not contract:
            _patch_default = "Return exact SEARCH/REPLACE blocks using <<<<<<< SEARCH, =======, and >>>>>>> REPLACE."
            if (
                decision.problem_kind == "patch"
                and apex_patch_swarm is not None
                and os.environ.get("APEX_PATCH_SWARM", "1").strip().lower() not in ("0", "false", "no")
            ):
                try:
                    if apex_patch_swarm.detect_patch_request(current_request, "").output_format == "unified_diff":
                        _patch_default = "Return ONLY a valid standard unified diff (--- a/<file>, +++ b/<file>, @@ ... @@)."
                except Exception:
                    pass
            contract = {
                "python": "Return only self-contained Python 3 code using the standard library.",
                "js": "Return only self-contained JavaScript for Node.js.",
                "json": "Return only a valid JSON object matching the request.",
                "patch": _patch_default,
            }.get(decision.problem_kind, "Provide a thorough, verified, exact engineering answer.")

        if prior_parts:
            prior_blob = "\n\n".join(prior_parts)[-2600:]
            # Put CURRENT USER REQUEST first so slicing (e.g. prompt[:3000] in PlanSearch/Judge) NEVER cuts off the active request!
            prompt = (
                f"### CURRENT USER REQUEST (primary task — fulfill this completely; do NOT mix unrelated themes, palettes, or code from earlier turns):\n"
                f"{current_request}\n\n"
                f"### OPTIONAL EARLIER CONVERSATION CONTEXT (use ONLY if the current request explicitly references something above):\n"
                f"{prior_blob}"
            )
        else:
            prompt = current_request
        # Strictly opt-in Zone-4 deterministic memory recall (APEX_MEMORY_MODE == deterministic + explicit namespace).
        # Zone 1-3 (`contract`, tools, prior history) stay 100% invariant to preserve KV prefix cache purity.
        _mem_mode = memory_store.get_memory_mode()
        _mem_ns = str(body.get("apex_memory_namespace") or "").strip()
        _mem_repo = str(body.get("apex_memory_repo_root") or "").strip() or None
        _mem_session_id = str(body.get("apex_session_id") or body.get("session_id") or "").strip()
        _mem_enabled = _mem_mode == "deterministic" and bool(_mem_ns)
        _recalled_playbook_ids: list[str] = []
        if _mem_enabled and current_request:
            try:
                _raw_turn = body.get("apex_turn_index")
                if _raw_turn is not None:
                    try:
                        _turn_idx = int(_raw_turn)
                    except (TypeError, ValueError):
                        _turn_idx = sum(1 for m in non_sys if m.get("role") == "user")
                else:
                    _turn_idx = sum(1 for m in non_sys if m.get("role") == "user")
                _mstore = self.get_memory_store(_mem_ns)
                _recalled = _mstore.recall(
                    current_request,
                    _mem_ns,
                    limit=memory_store.AUTO_INJECT_MAX_LIMIT,
                    min_score=memory_store.AUTO_INJECT_MIN_SCORE,
                    repo_root=_mem_repo,
                    include_stale=False,
                    auto_inject=True,
                    update_hits=False,
                    session_id=_mem_session_id,
                    turn_index=_turn_idx,
                    enable_bilingual=True,
                )
                _recalled_playbook_ids = [
                    str(it.get("id") or "")
                    for it in _recalled
                    if (it.get("type") or it.get("item_type")) == "playbook" and it.get("id")
                ]
                _recalled_xml = memory_store.format_recalled_context(
                    _recalled, max_chars=1200, constraints_only=True
                )
                _recalled_ids = {str(it.get("id") or "") for it in _recalled if it.get("id")}
                _z4_parts: list[str] = []
                _proj_id = str(body.get("apex_project_id") or "").strip()
                _bproj = self.get_project_store().get_project(_proj_id) if _proj_id else self.get_project_store().get_by_namespace(_mem_ns)
                if _bproj:
                    _pinstr = str(_bproj.get("instructions") or "").strip()
                    _pfid = str(_bproj.get("instructions_fact_id") or "").strip()
                    if _pinstr and (not _pfid or _pfid not in _recalled_ids):
                        _safe_pi = _pinstr[:500].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                        _z4_parts.append(f'<project_instructions role="active_specification">{_safe_pi}</project_instructions>')
                if _recalled_xml:
                    _z4_parts.append(_recalled_xml)
                if os.environ.get("APEX_PLAYBOOKS", "1").strip().lower() not in ("0", "false", "no", "off"):
                    _pb_proj = _proj_id or (str(_bproj.get("id") or "").strip() if _bproj else "")
                    if _pb_proj:
                        try:
                            from inkling_lab import playbook_evolution as _pbe
                            _pb_res = _pbe.PlaybookStore().retrieve_relevant_playbooks(
                                _pb_proj, prompt, archetype="", max_chars=1200
                            )
                            _pb_xml = str(getattr(_pb_res, "prompt_block", "") or "").strip() if not isinstance(_pb_res, str) else _pb_res.strip()
                            if _pb_xml:
                                _z4_parts.append(_pb_xml)
                        except Exception:
                            pass
                if _z4_parts:
                    prompt = f"{prompt}\n\n" + "\n\n".join(_z4_parts)
            except Exception:
                pass
        sess = await self.session()
        cprof = resolve_compute_profile(body, eco_mode=self.eco_mode)

        if decision.problem_kind == "image_gen":
            return await web_svg_pipeline.run_image_gen_pipeline(self, prompt, body, on_progress)

        if decision.problem_kind == "svg":
            return await web_svg_pipeline.run_svg_pipeline(self, prompt, contract, cprof, on_progress)

        explicit_active_code = str(body.get("active_artifact_code") or "").strip()
        prior_html_for_edit = explicit_active_code or web_svg_pipeline.extract_prior_html_artifact_for_edit(
            non_sys, current_request, decision.problem_kind
        )
        if prior_html_for_edit:
            from inkling_lab import studio_review_agent

            async def _on_rev_ev(ev: dict[str, Any]) -> None:
                lbl = str(ev.get("label") or "").strip()
                if lbl and on_progress is not None:
                    await on_progress(f"[ApexStudio Review] {lbl}\n")

            rev_res = await studio_review_agent.run_review_session(
                fixer_chat=lambda pl: self._backend_chat(pl, use_fast=False),
                fixer_model=self.backend_model,
                vision_chat=self.vision_backend_chat,
                code=prior_html_for_edit,
                prompt=str(body.get("active_artifact_prompt") or prompt or current_request),
                instruction=current_request,
                mode="user_edit",
                client_errors=list(body.get("client_errors") or []),
                profile="auto",
                on_event=_on_rev_ev,
            )
            final_code = str(rev_res.get("code") or prior_html_for_edit)
            fence_lang = "svg" if (final_code.lstrip().lower().startswith("<svg") and "<html" not in final_code.lower()) else "html"
            summary_txt = str(rev_res.get("summary") or "Edición quirúrgica aplicada y verificada.").strip()
            score_val = rev_res.get("score")
            score_badge = f" (score {score_val}/10)" if score_val is not None else ""
            reply_md = f"{summary_txt}{score_badge}\n\n```{fence_lang}\n{final_code}\n```"
            rev_usage = rev_res.get("usage") if isinstance(rev_res.get("usage"), dict) else {}
            return (
                {
                    "role": "assistant",
                    "content": reply_md,
                    "reasoning_content": f"[ApexStudio Review Agent · {rev_res.get('action', 'user_edit')}] {summary_txt}",
                },
                "stop",
                rev_usage,
            )

        if decision.problem_kind == "web_app":
            return await web_svg_pipeline.run_web_app_pipeline(
                self, body, messages, prompt, contract, cprof, on_progress
            )

        # Parallel Multi-File Code Scaffolding (strictly scoped to 3..6 named source files; never prose/reports)
        if decision.problem_kind not in ("patch", "json", "image_gen", "svg", "web_app"):
            try:
                from inkling_lab import parallel_scaffold as _pscaf
                if _pscaf.is_parallel_scaffold_enabled():
                    _scaf_spec = _pscaf.detect_multifile_scaffold_request(current_request)
                    if _scaf_spec is not None:
                        _use_fast_scaf = bool(
                            self.is_hybrid
                            and self.fast_backend_url
                            and self.fast_backend_model
                            and not jev_router.is_small_fast_model(self.fast_backend_model)
                        )
                        _scaf_model = self.fast_backend_model if _use_fast_scaf else self.backend_model
                        _scaf_res = await _pscaf.run_parallel_scaffold(
                            prompt,
                            _scaf_spec,
                            chat_fn=lambda pl: self._backend_chat(pl, use_fast=_use_fast_scaf),
                            model=_scaf_model,
                            on_progress=on_progress,
                            max_concurrency=4 if self.eco_mode else 8,
                        )
                        _audit_tag = (
                            f"AST/import audit clean ({len(_scaf_spec.files)} files, {_scaf_res.wall_sec:.1f}s)"
                            if not _scaf_res.audit_issues_final
                            else f"{len(_scaf_res.audit_issues_final)} audit warning(s), {_scaf_res.wall_sec:.1f}s"
                        )
                        return (
                            {
                                "role": "assistant",
                                "content": _scaf_res.markdown,
                                "reasoning_content": f"[ApexSwarm · Parallel Scaffold · {_audit_tag}]",
                            },
                            "stop",
                            _scaf_res.usage,
                        )
            except Exception:
                pass

        if decision.problem_kind == "research":
            return await research_pipeline.run_research_pipeline(
                self, body, messages, prompt, contract, cprof, on_progress
            )

        if decision.problem_kind == "general":
            if (
                apex_longctx_swarm is not None
                and apex_longctx_swarm.is_longctx_swarm_enabled()
                and not _messages_have_images(messages)
            ):
                _lc_gen_prof = apex_longctx_swarm.detect_long_context_audit(prompt, contract=contract)
                if _lc_gen_prof.is_structured_audit:
                    agg_usage_lc = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                    _p_ctx_lc = self.effective_context_length(use_fast=False) or 65536
                    _s_ctx_lc = int(os.environ.get("APEX_SPECIALIST_MAX_CONTEXT", os.environ.get("APEX_MAX_CONTEXT", "24576")) or 24576)

                    async def _gen_prim_fn(p_txt: str, lane_idx: int, angle: str, min_effort: str) -> str:
                        res_p = await self._backend_chat(
                            {
                                "model": self.backend_model,
                                "messages": [
                                    {"role": "system", "content": contract},
                                    {"role": "user", "content": f"{p_txt}\n\n[Internal analysis angle: {angle}]"},
                                ],
                                "max_tokens": min(max(int(body.get("max_tokens") or 0), 4096), 8192),
                                "temperature": 0.25 if lane_idx == 0 else 0.45,
                                "reasoning_effort": min_effort if min_effort in ("low", "medium", "high") else "medium",
                            },
                            use_fast=False,
                        )
                        _add_swarm_usage(agg_usage_lc, res_p.get("usage") or {})
                        ch0 = (res_p.get("choices") or [{}])[0]
                        return ((ch0.get("message") or {}).get("content") or "").strip()

                    async def _gen_spec_fn(sliced_p: str, angle: str) -> str:
                        res_s = await self._backend_specialist_chat(
                            {
                                "model": self.specialist_backend_model,
                                "messages": [
                                    {"role": "system", "content": contract},
                                    {"role": "user", "content": f"{sliced_p}\n\n[Independent cross-family audit angle: {angle}]"},
                                ],
                                "max_tokens": 4096,
                                "temperature": 0.2,
                                "reasoning_effort": "medium",
                                "thinking_token_budget": 1024,
                            }
                        )
                        _add_swarm_usage(agg_usage_lc, res_s.get("usage") or {})
                        ch0 = (res_s.get("choices") or [{}])[0]
                        return ((ch0.get("message") or {}).get("content") or "").strip()

                    async def _gen_synth_fn(sys_p: str, usr_p: str) -> str:
                        res_sy = await self._backend_chat(
                            {
                                "model": self.backend_model,
                                "messages": [
                                    {"role": "system", "content": sys_p},
                                    {"role": "user", "content": usr_p},
                                ],
                                "max_tokens": 4096,
                                "temperature": 0.2,
                                "reasoning_effort": "medium",
                            },
                            use_fast=False,
                        )
                        _add_swarm_usage(agg_usage_lc, res_sy.get("usage") or {})
                        ch0 = (res_sy.get("choices") or [{}])[0]
                        return ((ch0.get("message") or {}).get("content") or "").strip()

                    lc_res = await apex_longctx_swarm.run_long_context_audit_swarm(
                        prompt,
                        contract=contract,
                        primary_fn=_gen_prim_fn,
                        specialist_fn=_gen_spec_fn if (self.specialist_backend_url and self.specialist_backend_model) else None,
                        synth_fn=_gen_synth_fn,
                        primary_max_context=_p_ctx_lc,
                        specialist_max_context=_s_ctx_lc,
                        requested_lanes=min(int(cprof["general_lanes"]), 4),
                        sandbox_executor=apex_sandbox.execute,
                        on_progress=on_progress,
                    )
                    return {"role": "assistant", "content": lc_res.final_answer}, "stop", agg_usage_lc

            # Universal Native Auto Verified Compute Tables (Lab v6.4):
            # Materializes large deterministic CSV / Markdown tables / SQL INSERT seeds / JSONL at
            # 2,000-8,000+ useful tok/s via cross-family + distinct-AST Python verification!
            if (
                not _messages_have_images(messages)
                and not bool(body.get("tools"))
                and str(body.get("model") or "").strip().lower() != "apex-swarm-fast"
                and str(cprof.get("level") or "").strip().lower() != "fast"
            ):
                try:
                    from inkling_lab import compute_tables as _ct
                    if _ct.is_compute_tables_enabled():
                        _ct_spec = _ct.detect_computable_table_request(current_request)
                        if _ct_spec is not None:
                            _ct_use_fast = bool(
                                self.is_hybrid
                                and self.fast_backend_url
                                and self.fast_backend_model
                                and not jev_router.is_small_fast_model(self.fast_backend_model)
                            )
                            _ct_allow_spec = bool(
                                self.specialist_backend_url
                                and self.specialist_backend_model
                                and not (self.eco_mode and metal_swap.is_exclusive_swap_enabled())
                            )
                            _ct_res = await _ct.run_compute_table(
                                current_request,
                                _ct_spec,
                                fast_chat=lambda pl: self._backend_chat(pl, use_fast=_ct_use_fast),
                                fast_model=(self.fast_backend_model if _ct_use_fast else self.backend_model),
                                specialist_chat=(
                                    (lambda pl: self._backend_specialist_chat(pl))
                                    if _ct_allow_spec
                                    else None
                                ),
                                specialist_model=(self.specialist_backend_model if _ct_allow_spec else None),
                                table_check=body.get("table_check") if isinstance(body.get("table_check"), dict) else None,
                                on_progress=on_progress,
                            )
                            if _ct_res is not None and _ct_res.output.strip():
                                return (
                                    {
                                        "role": "assistant",
                                        "content": _ct_res.output,
                                        "reasoning_content": (
                                            f"[ApexSwarm · Compute Tables v6.4 · {_ct_res.fmt} · {_ct_res.row_count} rows · "
                                            f"families={list(_ct_res.families_agreed)} · asts={_ct_res.distinct_asts} · {_ct_res.wall_sec:.2f}s]"
                                        ),
                                    },
                                    "stop",
                                    _ct_res.usage,
                                )
                except Exception:
                    pass

                        # Contract-Grounded Parallel Section Synthesizer (Lab v6.0):
            # Accelerates multi-deliverable technical architecture & systems specs by 8-15x via
            # shared quantitative contract + 4-5 parallel lanes on the fast multi-lane MoE backend.
            _pw_use_fast = bool(
                self.is_hybrid
                and self.fast_backend_url
                and self.fast_backend_model
                and not jev_router.is_small_fast_model(self.fast_backend_model)
            )
            _pw_mono_fast = bool(
                (not _pw_use_fast)
                and (
                    self.eco_mode
                    or any(k in (self.backend_model or "").lower() for k in ("qwen4", "qwen3", "clover", "glm"))
                )
            )
            if (
                not _messages_have_images(messages)
                and not bool(body.get("tools"))
                and str(body.get("model") or "").strip().lower() != "apex-swarm-fast"
                and str(cprof.get("level") or "").strip().lower() != "fast"
                and int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096) >= 1536
                and (_pw_use_fast or _pw_mono_fast)
            ):
                try:
                    from dataclasses import replace as _dc_replace
                    from inkling_lab import parallel_writer as _pw
                    if _pw.is_parallel_writer_enabled():
                        _pw_spec = _pw.detect_parallel_document_request(current_request)
                        if _pw_spec is not None:
                            if self.eco_mode:
                                _pw_spec = _dc_replace(_pw_spec, target_sections=min(_pw_spec.target_sections, 4))
                            _pw_model = self.fast_backend_model if _pw_use_fast else self.backend_model
                            _pw_res = await _pw.run_parallel_writer(
                                prompt,
                                _pw_spec,
                                planner_chat=lambda pl: self._backend_chat(pl, use_fast=_pw_use_fast),
                                planner_model=_pw_model,
                                worker_chat=lambda pl: self._backend_chat(pl, use_fast=_pw_use_fast),
                                worker_model=_pw_model,
                                on_progress=on_progress,
                            )
                            if _pw_res is not None and _pw_res.markdown.strip():
                                return (
                                    {
                                        "role": "assistant",
                                        "content": _pw_res.markdown,
                                        "reasoning_content": (
                                            f"[ApexSwarm · Parallel Writer · {len(_pw_res.sections)} sections · "
                                            f"plan={_pw_res.plan_sec:.1f}s emit={_pw_res.emit_sec:.1f}s total={_pw_res.wall_sec:.1f}s]"
                                        ),
                                    },
                                    "stop",
                                    _pw_res.usage,
                                )
                except Exception:
                    pass

            # ApexForge (CreativeEvolutionEngine): strictly scoped to open-ended ARCHITECTURE_DESIGN
            # and STRATEGY_ECONOMIC creation (never tools, vision, fast alias, or executable code/apps).
            if (
                not _messages_have_images(messages)
                and not bool(body.get("tools"))
                and str(body.get("model") or "").strip().lower() != "apex-swarm-fast"
                and str(cprof.get("level") or "").strip().lower() != "fast"
            ):
                try:
                    from inkling_lab import creative_evolve as _ce
                    if _ce.is_creative_evolve_enabled():
                        _jev_ediff = self.jev_router.cached_e_diff(body) if (self.jev_router and hasattr(self.jev_router, "cached_e_diff")) else None
                        _ce_gate_url = self.fast_backend_url or self.backend_url
                        _ce_gate_model = self.fast_backend_model or self.backend_model
                        _ce_mode, _ce_gate_reason = await _ce.evaluate_creative_evolve_gate(
                            current_request,
                            jev_router=self.jev_router,
                            session=sess,
                            fast_url=_ce_gate_url,
                            fast_model=_ce_gate_model,
                            jev_e_diff=_jev_ediff,
                        )
                        if _ce_mode in (_ce.CreationMode.ARCHITECTURE_DESIGN, _ce.CreationMode.STRATEGY_ECONOMIC, _ce.CreationMode.PROSE_CREATIVE, _ce.CreationMode.VISUAL_DESIGN):
                            _ce_has_fast = bool(
                                self.is_hybrid
                                and self.fast_backend_url
                                and self.fast_backend_model
                                and not jev_router.is_small_fast_model(self.fast_backend_model)
                            )
                            _ce_has_spec = bool(self.specialist_backend_url and self.specialist_backend_model)
                            _ce_has_acc = bool(self.accent_backend_url and self.accent_backend_model)
                            _ce_spec_chat = (
                                self._backend_specialist_chat
                                if _ce_has_spec
                                else (self._backend_accent_chat if _ce_has_acc else None)
                            )
                            _ce_spec_model = (
                                self.specialist_backend_model
                                if _ce_has_spec
                                else (self.accent_backend_model if _ce_has_acc else None)
                            )
                            _ce_parallel = os.environ.get("APEX_PARALLEL_SPECIALIST", "").strip().lower() in ("1", "true", "yes")
                            _ce_res = await _ce.run_creative_evolution(
                                prompt,
                                primary_chat=lambda pl: self._backend_chat(pl, use_fast=False),
                                primary_model=self.backend_model,
                                fast_chat=(lambda pl: self._backend_chat(pl, use_fast=True)) if _ce_has_fast else None,
                                fast_model=self.fast_backend_model if _ce_has_fast else None,
                                specialist_chat=_ce_spec_chat,
                                specialist_model=_ce_spec_model,
                                mode=_ce_mode,
                                sandbox_exec=apex_sandbox.execute,
                                serialize_families=not _ce_parallel,
                                max_generations=(2 if _ce_parallel else 1),
                                on_progress=on_progress,
                            )
                            if _ce_res.final_content.strip():
                                return (
                                    {
                                        "role": "assistant",
                                        "content": _ce_res.final_content,
                                        "reasoning_content": (
                                            f"[ApexForge {_ce_res.forge_version} · {_ce_gate_reason} · {_ce_res.forge_route_reason or _ce_res.mode.value} · {_ce_res.ratchet_verdict} · {_ce_res.wall_sec:.1f}s]"
                                        ),
                                    },
                                    "stop",
                                    _ce_res.usage,
                                )
                except Exception:
                    pass

            # Generic Deep Reasoning / Math / Knowledge / Design:
            # 2-Stage Adaptive Cascade:
            #   Stage A (balanced/eco): 2 fast orthogonal lanes -> instant consensus Fast-Hit if both agree!
            #   Stage B (disagreement / open-ended / deep / ultra): PlanSearch + remaining lanes with quorum
            #           straggler cancellation -> verified Synthesis!
            agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            k_lanes = cprof["general_lanes"]
            gen_max_tok = max(int(body.get("max_tokens") or 0), int(cprof["max_tok_exec"]))
            fast_max_tok = int(cprof["general_fast_max_tok"])
            gen_efforts = cprof["general_efforts"]
            domain_angles = select_general_angles(
                prompt,
                has_images=_messages_have_images(messages),
                algo_angles=apex_swarm.ANGLES,
            )
            angles = domain_angles[: max(k_lanes, 2)]

            def _make_general_msgs(angle: str, bp_txt: str = "") -> list[dict[str, Any]]:
                bp_hint = f"\n\n[Execution Blueprint]\n{bp_txt}" if bp_txt else ""
                sub_msgs = list(messages)
                if sub_msgs and sub_msgs[-1].get("role") == "user":
                    last = dict(sub_msgs[-1])
                    last_txt = _text_of(last.get("content")) + bp_hint + f"\n\n[Internal analysis angle: {angle}]"
                    last["content"] = _replace_text_preserving_images(last.get("content"), last_txt)
                    sub_msgs[-1] = last
                return sub_msgs

            cands: list[tuple[str, str]] = []
            a_texts: list[str] = []
            a_finishes: list[str] = []
            fallback_stage_a_reasons: list[str] = []
            stage_a_all_truncated = False
            allow_fast_wave1a = bool(self.is_hybrid and (decision.use_fast_wave1a is not False))
            use_stage_a = (cprof["level"] == "balanced" or cprof.get("eco")) and k_lanes >= 2
            if use_stage_a:
                if allow_fast_wave1a:
                    # Zero-GPU-Contention Dual-Brain Stage A:
                    # Wave A1: 2 fast draft lanes at 100% GPU bandwidth -> Wave A2: 1 fast Inkling cross-verifier if drafts agree!
                    fast_lbl = self.fast_backend_model or "fast"
                    await on_progress(
                        f"[ApexSwarm · Dual-Brain Stage A1 · {cprof['level']}] Running 2 fast {fast_lbl} lanes at 100% GPU bandwidth...\n"
                    )
                    a_outs = await asyncio.gather(
                        *(
                            self._backend_chat(
                                {
                                    "model": self.backend_model,
                                    "messages": _make_general_msgs(angles[i]),
                                    "max_tokens": fast_max_tok,
                                    "temperature": 0.35 if i == 0 else 0.6,
                                    "reasoning_effort": "none",
                                },
                                use_fast=True,
                            )
                            for i in range(2)
                        )
                    )
                else:
                    await on_progress(
                        f"[ApexSwarm · Tier 2 Cascade Stage A · {cprof['level']}] Running 2 fast orthogonal lanes...\n"
                    )
                    a_outs = await asyncio.gather(
                        *(
                            self._backend_chat(
                                {
                                    "model": self.backend_model,
                                    "messages": _make_general_msgs(angles[i]),
                                    "max_tokens": fast_max_tok,
                                    "temperature": 0.25 if i == 0 else 0.55,
                                    "reasoning_effort": "medium",
                                }
                            )
                            for i in range(2)
                        )
                    )
                a_texts: list[str] = []
                a_finishes: list[str] = []
                for o in a_outs:
                    u = o.get("usage") or {}
                    _add_swarm_usage(agg_usage, u)
                    ch0 = (o.get("choices") or [{}])[0]
                    txt = ((ch0.get("message") or {}).get("content") or "").strip()
                    fin0 = str(ch0.get("finish_reason") or "stop")
                    a_finishes.append(fin0)
                    if txt:
                        a_texts.append(txt)
                        cands.append((txt, fin0))
                    else:
                        r_txt = _extract_reasoning_text(ch0)
                        if r_txt:
                            fallback_stage_a_reasons.append(r_txt)
                stage_a_all_truncated = (
                    len(a_finishes) >= 2 and all(f == "length" for f in a_finishes) and not a_texts
                )
                if not stage_a_all_truncated and fallback_stage_a_reasons:
                    await on_progress(
                        f"[ApexSwarm · Scratchpad Recovery] Committing {len(fallback_stage_a_reasons)} truncated Stage-A trace(s)...\n"
                    )
                    rec_outs = await asyncio.gather(
                        *(self._recover_truncated_scratchpad(prompt, rt, agg_usage) for rt in fallback_stage_a_reasons)
                    )
                    for rt in rec_outs:
                        if rt:
                            a_texts.append(rt)
                            cands.append((rt, "stop"))
                if len(a_texts) == 2 and all(f != "length" for f in a_finishes):
                    k0 = _extract_canonical_answer(a_texts[0])
                    k1 = _extract_canonical_answer(a_texts[1])
                    if k0 is not None and k0 == k1:
                        if allow_fast_wave1a:
                            # Wave A2: 1 fast Inkling cross-model verification at 100% GPU bandwidth (zero contention!)
                            await on_progress(
                                f"[ApexSwarm · Dual-Brain Stage A2] Clover 2/2 agreed ({k0}) -> verifying with 1 Inkling lane...\n"
                            )
                            v_out = await self._backend_chat(
                                {
                                    "model": self.backend_model,
                                    "messages": _make_general_msgs(angles[2 % len(angles)]),
                                    "max_tokens": fast_max_tok,
                                    "temperature": 0.25,
                                    "reasoning_effort": "medium",
                                },
                                use_fast=False,
                            )
                            vu = v_out.get("usage") or {}
                            _add_swarm_usage(agg_usage, vu)
                            v_ch0 = (v_out.get("choices") or [{}])[0]
                            v_finish = v_ch0.get("finish_reason") or "stop"
                            v_txt = ((v_ch0.get("message") or {}).get("content") or "").strip()
                            if v_txt:
                                cands.append((v_txt, v_finish))
                                kv = _extract_canonical_answer(v_txt)
                                if v_finish != "length" and kv == k0:
                                    await on_progress(
                                        f"[ApexSwarm · Cross-Model Fast-Hit] Clover + Inkling agreed ({k0}) -> instant close!\n"
                                    )
                                    return {"role": "assistant", "content": v_txt}, "stop", agg_usage
                        else:
                            await on_progress(
                                f"[ApexSwarm · Cascade Fast-Hit] 2/2 fast lanes agreed ({k0}) -> instant close!\n"
                            )
                            return {"role": "assistant", "content": a_texts[0]}, "stop", agg_usage

            # Stage B: Escalate on disagreement, truncation, quantitative/short-answer prompts, or deep/ultra!
            is_quant = _looks_quantitative_reasoning(prompt)
            py_evidence: list[tuple[str, str]] = []
            repl_answers: list[str] = []
            prose_fast_synth = _should_skip_prose_stage_b(
                is_quant=is_quant,
                stage_a_all_truncated=stage_a_all_truncated,
                has_images=_messages_have_images(messages),
                level=str(cprof["level"]),
                a_texts=a_texts,
                a_finishes=a_finishes,
                allow_fast_wave1a=allow_fast_wave1a,
            )

            if stage_a_all_truncated:
                # All-Truncated Headroom Escalation: instead of burning 2-4 more short 8K lanes that also cut off,
                # race 1 high-headroom 28K proof lane against 2 multi-turn `run_python` REPL lanes!
                deep_headroom = 20480 if cprof.get("eco") else 28672
                await on_progress(
                    f"[ApexSwarm · Headroom Escalation] Stage A hit token ceiling -> launching 1 deep {deep_headroom}-tok lane"
                    + (" + 2 `run_python` REPL lanes...\n" if is_quant else "...\n")
                )
                async with self._get_heavy_stage_b_sem():
                    t_stage_b0 = time.monotonic()
                    stage_a_canon = {
                        ck for ck in (_extract_canonical_answer(c[0]) for c in cands) if ck is not None
                    }
                    prose_task = asyncio.create_task(
                        self._backend_chat(
                            {
                                "model": self.backend_model,
                                "messages": _make_general_msgs(angles[0]),
                                "max_tokens": deep_headroom,
                                "temperature": 0.55,
                                "reasoning_effort": "high",
                            }
                        )
                    )
                    py_verifier_task = (
                        asyncio.create_task(self._run_python_verifier_lanes(prompt, on_progress, agg_usage, n_lanes=2, max_turns=3))
                        if is_quant
                        else None
                    )
                    if py_verifier_task is not None:
                        try:
                            py_evidence, repl_answers = await asyncio.wait_for(
                                py_verifier_task,
                                timeout=max(90.0, self.soft_deadline_s * 0.55),
                            )
                        except asyncio.TimeoutError:
                            py_verifier_task.cancel()
                            await asyncio.gather(py_verifier_task, return_exceptions=True)
                            await on_progress(
                                "[ApexSwarm · Anytime Deadline] Python REPL verifier hit soft budget -> continuing with prose/Stage-A synthesis...\n"
                            )
                            py_evidence, repl_answers = [], []
                        except Exception:
                            py_evidence, repl_answers = [], []
                        # Early-stop #1: 2 independent verified `run_python` REPL sessions agree -> cancel 28K prose lane!
                        if len(repl_answers) >= 2:
                            rk = [_extract_canonical_answer(a) for a in repl_answers]
                            if rk[0] is not None and rk[0] == rk[1]:
                                if not prose_task.done():
                                    prose_task.cancel()
                                    await asyncio.gather(prose_task, return_exceptions=True)
                                await on_progress(
                                    f"[ApexSwarm · Python REPL Consensus] 2/2 sandbox-verified sessions agreed ({rk[0]}) -> cancelled 28K lane & closing!\n"
                                )
                                return {"role": "assistant", "content": repl_answers[0]}, "stop", agg_usage
                        # Early-stop #2: 1+ verified `run_python` REPL session agrees with an analytical Stage-A candidate!
                        if repl_answers and stage_a_canon:
                            for ra in repl_answers:
                                rck = _extract_canonical_answer(ra)
                                if rck is not None and rck in stage_a_canon:
                                    if not prose_task.done():
                                        prose_task.cancel()
                                        await asyncio.gather(prose_task, return_exceptions=True)
                                    await on_progress(
                                        f"[ApexSwarm · REPL+StageA Consensus] Verified Python REPL matched Stage-A answer ({rck}) -> cancelled 28K lane & closing!\n"
                                    )
                                    return {"role": "assistant", "content": ra}, "stop", agg_usage
                        cands.extend((answer, "stop") for answer in repl_answers)
                    rem_prose_s = max(60.0, self.soft_deadline_s - (time.monotonic() - t_stage_b0))
                    try:
                        p_out = await asyncio.wait_for(prose_task, timeout=rem_prose_s)
                    except asyncio.TimeoutError:
                        prose_task.cancel()
                        await asyncio.gather(prose_task, return_exceptions=True)
                        await on_progress(
                            f"[ApexSwarm · Anytime Deadline] 28K lane reached soft deadline ({int(self.soft_deadline_s)}s) -> harvesting best available REPL/Stage-A answer!\n"
                        )
                        p_out = None
                    except asyncio.CancelledError:
                        p_out = None
                if isinstance(p_out, dict):
                    u = p_out.get("usage") or {}
                    _add_swarm_usage(agg_usage, u)
                    ch0 = (p_out.get("choices") or [{}])[0]
                    txt = ((ch0.get("message") or {}).get("content") or "").strip()
                    if txt:
                        cands.append((txt, ch0.get("finish_reason") or "stop"))
                    else:
                        r_txt = _extract_reasoning_text(ch0)
                        if r_txt:
                            await on_progress("[ApexSwarm · Scratchpad Recovery] Committing 28K trace...\n")
                            rec = await self._recover_truncated_scratchpad(prompt, r_txt, agg_usage)
                            if rec:
                                cands.append((rec, "stop"))
                if not cands and fallback_stage_a_reasons:
                    rec = await self._recover_truncated_scratchpad(prompt, fallback_stage_a_reasons[0], agg_usage)
                    if rec:
                        cands.append((rec, "stop"))
                stage_b_max = max(gen_max_tok, 12288)
            elif prose_fast_synth:
                stage_b_max = gen_max_tok
                await on_progress(
                    f"[ApexSwarm · Prose Fast-Synth] Stage A produced {len(a_texts)} complete orthogonal drafts "
                    "-> skipping Stage B & synthesizing directly!\n"
                )
            else:
                blueprint = ""
                if (len(prompt) >= 100 and not cands) or cprof["level"] != "balanced":
                    blueprint, bp_usage = await self._parallel_plan_search(
                        prompt,
                        contract,
                        "general",
                        on_progress,
                        plan_lanes=cprof["plan_lanes"],
                        plan_effort=cprof["plan_effort"],
                    )
                    _add_swarm_usage(agg_usage, bp_usage)

                start_idx = 2 if use_stage_a else 0
                rem_lanes = max(1, k_lanes - start_idx)
                await on_progress(
                    f"[ApexSwarm · Tier 2 Cascade Stage B · {cprof['level']}] Running {rem_lanes} deeper lanes with quorum cancellation...\n"
                )
                stage_b_max = max(gen_max_tok, 12288) if cprof["level"] != "balanced" else gen_max_tok

                _route_vis_fast = (
                    _messages_have_images(messages)
                    and self._primary_model_is_text_only()
                    and self._fast_model_supports_vision()
                )

                async def _run_lane(idx_lane: int) -> dict[str, Any]:
                    if (
                        self.accent_backend_url
                        and self.accent_backend_model
                        and rem_lanes >= 2
                        and idx_lane == start_idx + rem_lanes - 1
                        and not _messages_have_images(messages)
                    ):
                        return await self._backend_accent_chat(
                            {
                                "model": self.accent_backend_model,
                                "messages": _make_general_msgs(angles[idx_lane % len(angles)], blueprint),
                                "max_tokens": stage_b_max,
                                "temperature": 0.55,
                                "reasoning_effort": "medium",
                                "thinking_token_budget": 1536,
                            }
                        )
                    return await self._backend_chat(
                        {
                            "model": self.backend_model,
                            "messages": _make_general_msgs(angles[idx_lane % len(angles)], blueprint),
                            "max_tokens": stage_b_max,
                            "temperature": 0.35 if idx_lane == 0 else 0.65,
                            "reasoning_effort": gen_efforts[idx_lane % len(gen_efforts)],
                        },
                        use_fast=_route_vis_fast,
                    )

                b_coros = [_run_lane(start_idx + j) for j in range(rem_lanes)]
                min_b = max(1, rem_lanes - 1) if (rem_lanes >= 3 or len(cands) >= 1) else rem_lanes
                py_verifier_task = (
                    asyncio.create_task(self._run_python_verifier_lanes(prompt, on_progress, agg_usage, n_lanes=2, max_turns=3))
                    if is_quant
                    else None
                )
                b_grace = 90.0 if cprof["level"] == "ultra" else (45.0 if cprof["level"] == "deep" else 15.0)
                b_outs = await apex_swarm.gather_with_quorum(b_coros, min_done=min_b, grace_sec=b_grace)
                b_recover_jobs = []
                for o in b_outs:
                    if not isinstance(o, dict):
                        continue
                    u = o.get("usage") or {}
                    _add_swarm_usage(agg_usage, u)
                    ch0 = (o.get("choices") or [{}])[0]
                    txt = ((ch0.get("message") or {}).get("content") or "").strip()
                    if txt:
                        cands.append((txt, ch0.get("finish_reason") or "stop"))
                    else:
                        r_txt = _extract_reasoning_text(ch0)
                        if r_txt:
                            b_recover_jobs.append(self._recover_truncated_scratchpad(prompt, r_txt, agg_usage))

                if b_recover_jobs:
                    await on_progress(
                        f"[ApexSwarm · Scratchpad Recovery] Committing {len(b_recover_jobs)} truncated Stage-B trace(s)...\n"
                    )
                    for rt in await asyncio.gather(*b_recover_jobs):
                        if rt:
                            cands.append((rt, "stop"))

                if py_verifier_task is not None:
                    try:
                        py_evidence, repl_answers = await asyncio.wait_for(
                            py_verifier_task,
                            timeout=max(90.0, self.soft_deadline_s * 0.50),
                        )
                    except asyncio.TimeoutError:
                        py_verifier_task.cancel()
                        await asyncio.gather(py_verifier_task, return_exceptions=True)
                        py_evidence, repl_answers = [], []
                    except Exception:
                        py_evidence, repl_answers = [], []
                    cands.extend((answer, "stop") for answer in repl_answers)

            # Quick majority-vote shortcut if >= 3 candidates agree on the exact same canonical answer (and no contradicting sandbox evidence)
            if len(cands) >= 3 and not py_evidence:
                keys = [_extract_canonical_answer(c) if finish != "length" else None for c, finish in cands]
                valid_keys = [k for k in keys if k is not None]
                if valid_keys:
                    top_k, top_cnt = Counter(valid_keys).most_common(1)[0]
                    if top_cnt >= 3 and top_cnt > len(valid_keys) / 2:
                        winner_txt = next(c for (c, _), k in zip(cands, keys) if k == top_k)
                        await on_progress(
                            f"[ApexSwarm · Consensus Fast-Hit] {top_cnt}/{len(valid_keys)} lanes agreed ({top_k}) -> skipping synthesizer!\n"
                        )
                        return {"role": "assistant", "content": winner_txt}, "stop", agg_usage

            if not cands and not py_evidence:
                return {"role": "assistant", "content": ""}, "stop", agg_usage
            if len(cands) == 1 and not py_evidence:
                text, finish = cands[0]
                return {"role": "assistant", "content": text}, finish, agg_usage

            py_block = ""
            if py_evidence:
                py_block = "\n\n" + "\n\n".join(
                    f"--- Verified Python Sandbox Execution #{i+1} ---\n```python\n{code}\n```\nExact stdout:\n{out_s}"
                    for i, (code, out_s) in enumerate(py_evidence)
                )
                await on_progress(
                    f"[ApexSwarm · Tier 2] Synthesizing final answer from {len(cands)} candidates + {len(py_evidence)} sandbox execution(s)...\n"
                )
            else:
                await on_progress(
                    f"[ApexSwarm · Tier 2] Synthesizing best verified answer from {len(cands)} orthogonal candidates...\n"
                )
            synth_out = await self._backend_chat(
                {
                    "model": self.backend_model,
                    "messages": [
                        *(
                            [
                                {"role": "system", "content": _lc_sb_bundle.system},
                                {"role": "user", "content": _lc_sb_bundle.user + py_block},
                            ]
                            if (
                                (_lc_sb_bundle := (
                                    apex_longctx_swarm.build_evidence_grounded_synthesis_prompt(
                                        prompt,
                                        [c for c, _ in cands[: max(k_lanes, 4)]],
                                        max_chars=48000,
                                    )
                                    if (
                                        len(prompt) > 16000
                                        and apex_longctx_swarm is not None
                                        and apex_longctx_swarm.is_longctx_swarm_enabled()
                                    )
                                    else None
                                ))
                                is not None
                            )
                            else [
                                {
                                    "role": "system",
                                    "content": "Synthesize the single highest-quality, verified final answer from the candidate solutions "
                                    "and any verified Python sandbox executions. Complete every requested item, including exact "
                                    "counts, numbering, and any required final line. Check arithmetic, algebra, edge cases, "
                                    "and whether any Python script accurately models the problem statement; prefer verified exact computation "
                                    "over unverified hand arithmetic when the script faithfully encodes the problem. Strictly preserve any exact "
                                    "output format requested by the user (e.g., exact option letter, \\boxed{...}, JSON, or code).",
                                },
                                {
                                    "role": "user",
                                    "content": f"Original request:\n{prompt[:16000]}\n\n"
                                    + "\n\n".join(f"--- Candidate {i+1} ---\n{c[:20000]}" for i, (c, _) in enumerate(cands[: max(k_lanes, 4)]))
                                    + py_block,
                                },
                            ]
                        ),
                    ],
                    "max_tokens": stage_b_max,
                    "temperature": 0.25,
                    # Inkling on Splash opens its own reasoning, so its thinking budget may not take effect.
                    "reasoning_effort": cprof["synth_effort"] if (is_quant or cprof["level"] in ("deep", "ultra")) else "minimal",
                    "thinking_token_budget": min(cprof["synth_thinking_budget"], stage_b_max // 3),
                }
            )
            u = synth_out.get("usage") or {}
            _add_swarm_usage(agg_usage, u)
            s_ch0 = (synth_out.get("choices") or [{}])[0]
            finish = s_ch0.get("finish_reason") or "stop"
            final_txt = ((s_ch0.get("message") or {}).get("content") or "").strip()
            if not final_txt and finish == "length":
                completed_draft = next((c for c in cands if c[1] == "stop"), None)
                if completed_draft:
                    final_txt, finish = completed_draft
            if not final_txt:
                s_reason = _extract_reasoning_text(s_ch0)
                if s_reason:
                    final_txt = await self._recover_truncated_scratchpad(prompt, s_reason, agg_usage)
            if not final_txt:
                if cands:
                    final_txt, finish = next((c for c in cands if c[1] != "length"), cands[0])
                elif py_evidence:
                    final_txt = f"Final verified result from sandbox:\n{py_evidence[0][1]}"
            return {"role": "assistant", "content": final_txt}, finish, agg_usage

        # Executable / structured problem (python / js / json / patch) -> full ApexSwarm with sandbox!
        prob = apex_swarm.Problem(contract, prompt, kind_override=decision.problem_kind)
        _allow_fast_env = os.environ.get("APEX_FAST_SWARM_ALLOW", "").strip().lower()
        _force_fast_wave1a = _allow_fast_env in ("1", "true", "yes", "force")
        _tribrain_fast_ok = bool(
            os.environ.get("APEX_TRIBRAIN_CASCADE", "1").strip().lower() not in ("0", "false", "no", "off")
            and self.is_hybrid
            and self.fast_backend_url
            and self.fast_backend_model
            and not jev_router.is_small_fast_model(self.fast_backend_model)
            and bool(self.specialist_backend_url and self.specialist_backend_model)
        )
        allow_fast_swarm = bool(
            self.is_hybrid
            and _allow_fast_env not in ("0", "false", "no")
            and (_force_fast_wave1a or _tribrain_fast_ok or (decision.use_fast_wave1a is not False))
            and not jev_router.is_small_fast_model(self.fast_backend_model)
        )
        swarm_lanes = (
            min(int(cprof["swarm_lanes"]), int(decision.lanes))
            if decision.route_mode == "hybrid_cascade"
            else int(cprof["swarm_lanes"])
        )
        swarm = apex_swarm.Swarm(
            sess,
            self.backend_url,
            self.backend_model,
            prob,
            swarm_lanes,
            on_progress=on_progress,
            max_tokens_cap=(
                max(int(cprof["swarm_max_tok_cap"]), 24576)
                if decision.route_mode == "strong_direct"
                else int(cprof["swarm_max_tok_cap"])
            ),
            fast_endpoint=self.fast_backend_url if allow_fast_swarm else None,
            fast_model=self.fast_backend_model if allow_fast_swarm else None,
            strict_fast_hit=(
                decision.route_mode == "strong_direct"
                if os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
                else (decision.route_mode in ("strong_direct", "hybrid_cascade"))
            ),
            fast_cascade_exit=(
                decision.route_mode == "hybrid_cascade"
                and (decision.use_fast_wave1a is False or not allow_fast_swarm)
                and os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
            ),
            fast_transcribe_endpoint=self.fast_backend_url if self.is_hybrid else None,
            fast_transcribe_model=self.fast_backend_model if self.is_hybrid else None,
            skip_stage_a=(decision.route_mode == "strong_direct" and not (_force_fast_wave1a and allow_fast_swarm)),
            specialist_endpoint=self.specialist_backend_url,
            specialist_model=self.specialist_backend_model,
            accent_endpoint=self.accent_backend_url,
            accent_model=self.accent_backend_model,
        )
        with apex_sandbox.sandbox_scope():
            answer = await swarm.solve()
        agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for row in swarm.trace:
            u = row.get("usage")
            if isinstance(u, dict):
                _add_swarm_usage(agg_usage, u)
        if _mem_enabled and bool(body.get("apex_memory_record", True)):
            _oracle_ok = bool(getattr(swarm, "last_oracle_verified", False))
            self._record_deep_turn_memory(
                _mem_ns,
                _mem_repo,
                _mem_session_id,
                current_request,
                str(answer or ""),
                verified_by_oracle=_oracle_ok,
            )
            self._record_deep_oracle_lesson(
                _mem_ns,
                _mem_repo,
                _mem_session_id,
                swarm,
                problem_kind=str(decision.problem_kind or "general"),
                recalled_playbook_ids=_recalled_playbook_ids,
            )
        return {"role": "assistant", "content": answer}, "stop", agg_usage


def create_app(proxy: ApexSwarmProxy) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await proxy.close()

    app = FastAPI(title="ApexSwarm OpenAI Model Server", lifespan=_lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def web_control_ui():
        ui_path = Path(__file__).resolve().parent / "web_ui.html"
        if ui_path.is_file():
            return HTMLResponse(ui_path.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<html><body style='background:#0B0D11;color:#EFF5FC;font-family:sans-serif;padding:32px'>"
            "<h2>ApexSwarm Control</h2><p>API activa en <code>/v1</code> · Telemetría en <code>/v1/apex/telemetry</code></p>"
            "</body></html>"
        )

    @app.get("/v1/apex/system")
    async def apex_system_info():
        active_gb, _ = await proxy._get_backend_memory_gb()
        return {
            "platform": sys.platform,
            "os": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(),
            "gpu": proxy._gpu_name_cache or ("Apple Silicon Metal" if sys.platform == "darwin" else "CUDA / Vulkan GPU"),
            "vram_used_gb": active_gb,
            "vram_total_gb": proxy._total_vram_gb,
            "backend_engine": proxy.resolved_engine,
            "backend_url": proxy.backend_url,
            "backend_model": proxy.backend_model,
            "is_hybrid": proxy.is_hybrid,
            "fast_backend_url": proxy.fast_backend_url,
            "fast_backend_model": proxy.fast_backend_model,
            "specialist_backend_url": proxy.specialist_backend_url,
            "specialist_backend_model": proxy.specialist_backend_model,
            "eco_mode": proxy.eco_mode,
            "exclusive_swap": metal_swap.get_metal_swap_coordinator().stats(),
            "models": [MODEL_AUTO, MODEL_MAX, MODEL_FAST],
        }

    @app.get("/health")
    async def health():
        backend_ok = False
        backend_info: dict[str, Any] = {}
        if proxy._resolved_engine in ("splash", "clover", "hybrid", "strata", "llamacpp", "tensorfold"):
            backend_ok = await proxy._probe_splash_ready()
            fast_ok = (await proxy._probe_fast_ready()) if proxy.is_hybrid else False
            active_gb, rss_gb = (await proxy._get_backend_memory_gb()) if backend_ok else (0.0, 0.0)
            if proxy.is_hybrid and fast_ok and sys.platform == "darwin":
                fast_add_gb = 4.6 if jev_router.is_small_fast_model(proxy.fast_backend_model) else 21.0
                active_gb = round(active_gb + fast_add_gb, 2)
            backend_info = {
                "status": "ok" if backend_ok else "offline",
                "engine": proxy._resolved_engine,
                "model": f"{proxy.fast_backend_model} + {proxy.backend_model}" if proxy.is_hybrid else proxy.backend_model,
                "fast_backend_url": proxy.fast_backend_url if proxy.is_hybrid else None,
                "fast_backend_ok": fast_ok if proxy.is_hybrid else None,
                "active_lanes": len(proxy._inflight),
                "max_lanes": (8 if proxy.eco_mode else 16) if proxy.is_hybrid else (4 if proxy.eco_mode else 8),
                "eco_mode": proxy.eco_mode,
                "active_memory_gb": active_gb,
                "rss_gb": rss_gb,
            }
        else:
            try:
                sess = await proxy.session()
                async with sess.get(f"{proxy.backend_url}/health", timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status == 200:
                        backend_ok = True
                        backend_info = await r.json()
                        if proxy._resolved_engine == "auto":
                            proxy._resolved_engine = "mlx"
            except Exception as exc:
                backend_info = {"error": str(exc)}
            if not backend_ok and proxy._resolved_engine == "auto":
                if await proxy._probe_splash_ready():
                    backend_ok = True
                    backend_info = {"status": "ok", "engine": proxy._resolved_engine, "model": proxy.backend_model}
        return {
            "status": "ok" if backend_ok else "degraded",
            "service": "apex-swarm-proxy",
            "backend_url": proxy.backend_url,
            "backend_model": proxy.backend_model,
            "backend_engine": proxy.resolved_engine,
            "backend_ok": backend_ok,
            "backend": backend_info,
            "models": [MODEL_AUTO, MODEL_MAX, MODEL_FAST],
            "stats": {
                "total_requests": proxy.stats.total_requests,
                "tier0_fast": proxy.stats.tier0_fast,
                "tier1_tool_swarm": proxy.stats.tier1_tool_swarm,
                "tier2_apex_deep": proxy.stats.tier2_apex_deep,
                "invalid_tool_calls_rejected": proxy.stats.invalid_tool_calls_rejected,
                "jev_routed": proxy.stats.jev_routed,
                "jev_fast_direct": proxy.stats.jev_fast_direct,
                "jev_hybrid_cascade": proxy.stats.jev_hybrid_cascade,
                "jev_strong_direct": proxy.stats.jev_strong_direct,
                "jev_fallbacks": proxy.stats.jev_fallbacks,
            },
            "jev_router": {
                "enabled": bool(proxy.jev_router and proxy.jev_router.enabled),
                "url": proxy.jev_router_url,
                "mode": proxy.jev_router.mode if proxy.jev_router else None,
                "policy": proxy.jev_policy,
                "photon_dir": getattr(proxy.jev_router, "photon_dir", None) if proxy.jev_router else None,
            },
            "runtime_config": {
                "fast_backend_url": proxy.fast_backend_url,
                "fast_backend_model": proxy.fast_backend_model,
                "specialist_backend_url": proxy.specialist_backend_url,
                "specialist_backend_model": proxy.specialist_backend_model,
                "accent_backend_url": proxy.accent_backend_url,
                "accent_backend_model": proxy.accent_backend_model,
                "deep_lanes": proxy.default_deep_lanes,
                "v55_production_fronts": {
                    "foveated_qa": __import__("inkling_lab.foveated_qa", fromlist=["is_foveated_qa_enabled"]).is_foveated_qa_enabled(),
                    "sim_verify": __import__("inkling_lab.sim_verify", fromlist=["is_sim_verify_enabled"]).is_sim_verify_enabled(),
                    "formal_invariants": __import__("inkling_lab.sim_verify", fromlist=["is_formal_invariants_enabled"]).is_formal_invariants_enabled(),
                    "parallel_scaffold": __import__("inkling_lab.parallel_scaffold", fromlist=["is_parallel_scaffold_enabled"]).is_parallel_scaffold_enabled(),
                    "creative_evolve": __import__("inkling_lab.creative_evolve", fromlist=["is_creative_evolve_enabled"]).is_creative_evolve_enabled(),
                    "creative_evolve_jev_gate": True,
                    "moespec_budget": __import__("inkling_lab.moespec", fromlist=["get_default_moespec_budget"]).get_default_moespec_budget(),
                    "idea_seed": os.environ.get("APEX_IDEA_SEED", "1").strip().lower() not in ("0", "false", "no", "off"),
                    "sim_verify_multiround": True,
                    "playbook_evolution": os.environ.get("APEX_PLAYBOOKS", "1").strip().lower() not in ("0", "false", "no", "off"),
                    "web_runtime_heal": os.environ.get("APEX_WEB_RUNTIME_HEAL", "1").strip().lower() not in ("0", "false", "no", "off"),
                },
                "tool_lanes": proxy.default_tool_lanes,
                "eco_mode": proxy.eco_mode,
                "auto_visual_qa": proxy.auto_visual_qa,
                "qwen4_fast": os.environ.get("APEX_ACTIVE_QWEN4_FAST", os.environ.get("APEX_QWEN4_FAST", "auto")),
                "mode_128": os.environ.get("APEX_ACTIVE_128GB_MODE", os.environ.get("APEX_128GB_MODE", "")),
            },
        }

    def _apex_config_path() -> Path:
        env_p = os.environ.get("APEX_CONFIG_PATH", "").strip()
        if env_p:
            return Path(env_p).expanduser()
        if sys.platform == "win32":
            local_app = os.environ.get("LOCALAPPDATA", "").strip()
            base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
            return base / "ApexSwarm" / "config.json"
        return Path.home() / ".config" / "apexswarm" / "config.json"

    def _read_apex_config_disk() -> dict[str, Any]:
        cfg_path = _apex_config_path()
        if not cfg_path.is_file():
            return {}
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _write_apex_config_disk(cfg: dict[str, Any]) -> Path:
        cfg_path = _apex_config_path()
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cfg_path.with_name(f"{cfg_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, cfg_path)
        return cfg_path

    def _find_apex_log_files() -> list[Path]:
        dirs: list[Path] = []
        env_log_dir = os.environ.get("APEX_LOG_DIR", "").strip()
        if env_log_dir:
            dirs.append(Path(env_log_dir).expanduser())
        if sys.platform == "win32":
            local_app = os.environ.get("LOCALAPPDATA", "").strip()
            base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
            dirs.append(base / "ApexSwarm" / "logs")
        else:
            dirs.extend([
                Path.home() / "Library" / "Application Support" / "ApexSwarm" / "logs",
                Path.home() / ".local" / "state" / "apexswarm" / "logs",
            ])
        dirs.extend([
            _REPO_ROOT / "output" / "logs",
            _REPO_ROOT.parent / "output" / "logs",
        ])
        found: list[Path] = []
        seen: set[Path] = set()
        preferred_names = ("apex-proxy.log", "proxy.log", "launcher.log", "backend.log")
        for d in dirs:
            if not d.is_dir():
                continue
            for name in preferred_names:
                cand = d / name
                if cand.is_file() and cand not in seen:
                    seen.add(cand)
                    found.append(cand)
            try:
                others = sorted(
                    (p_f for p_f in d.glob("*.log") if p_f.is_file() and p_f not in seen),
                    key=lambda p_f: p_f.stat().st_mtime,
                    reverse=True,
                )
                for cand in others:
                    seen.add(cand)
                    found.append(cand)
            except Exception:
                pass
        return found

    @app.get("/v1/apex/logs")
    async def apex_logs(lines: int = 120, file: str = ""):
        n_lines = max(1, min(2000, int(lines or 120)))
        found = _find_apex_log_files()
        chosen: Path | None = None
        if file:
            want = Path(file).name
            chosen = next((p_f for p_f in found if p_f.name == want), None)
        if chosen is None and found:
            chosen = found[0]
        if chosen is None:
            return {"ok": True, "log_file": "", "lines": [], "available_logs": []}
        try:
            raw_text = chosen.read_text(encoding="utf-8", errors="replace")
            tail = raw_text.splitlines()[-n_lines:]
            return {
                "ok": True,
                "log_file": str(chosen),
                "lines": tail,
                "available_logs": [p_f.name for p_f in found[:12]],
            }
        except Exception as exc:
            return JSONResponse({"ok": False, "log_file": str(chosen), "lines": [], "error": str(exc)}, status_code=500)

    @app.get("/v1/apex/config")
    async def apex_get_config():
        disk = _read_apex_config_disk()
        cfg = {
            **disk,
            "eco_mode": bool(proxy.eco_mode),
            "auto_visual_qa": bool(proxy.auto_visual_qa),
            "deep_lanes": int(proxy.default_deep_lanes),
            "tool_lanes": int(proxy.default_tool_lanes),
            "engine": str(disk.get("engine") or proxy.resolved_engine),
        }
        return {
            "ok": True,
            "config": cfg,
            "config_path": str(_apex_config_path()),
            "active_engine": proxy.resolved_engine,
        }

    @app.post("/v1/apex/config")
    async def apex_update_config(request: Request):
        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse({"ok": False, "error": f"Invalid JSON body: {exc}"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "JSON object required"}, status_code=400)
        disk = _read_apex_config_disk()
        cfg: dict[str, Any] = {
            **disk,
            "eco_mode": bool(proxy.eco_mode),
            "auto_visual_qa": bool(proxy.auto_visual_qa),
            "deep_lanes": int(proxy.default_deep_lanes),
            "tool_lanes": int(proxy.default_tool_lanes),
            "engine": str(disk.get("engine") or proxy.resolved_engine),
        }
        restart_required = False
        if "eco_mode" in body:
            proxy.eco_mode = bool(body["eco_mode"])
            cfg["eco_mode"] = proxy.eco_mode
        if "auto_visual_qa" in body:
            proxy.auto_visual_qa = bool(body["auto_visual_qa"])
            os.environ["APEX_AUTO_VISUAL_QA"] = "1" if proxy.auto_visual_qa else "0"
            cfg["auto_visual_qa"] = proxy.auto_visual_qa
        if "deep_lanes" in body and body["deep_lanes"] is not None:
            try:
                dl = max(2, min(32, int(body["deep_lanes"])))
                proxy.default_deep_lanes = dl
                cfg["deep_lanes"] = dl
            except (TypeError, ValueError):
                return JSONResponse({"ok": False, "error": "deep_lanes must be an integer"}, status_code=400)
        if "tool_lanes" in body and body["tool_lanes"] is not None:
            try:
                tl = max(1, min(16, int(body["tool_lanes"])))
                proxy.default_tool_lanes = tl
                cfg["tool_lanes"] = tl
            except (TypeError, ValueError):
                return JSONResponse({"ok": False, "error": "tool_lanes must be an integer"}, status_code=400)
        if "engine" in body and body["engine"] is not None:
            new_eng = str(body["engine"]).strip().lower()
            if new_eng:
                if new_eng != str(proxy.resolved_engine).lower():
                    restart_required = True
                cfg["engine"] = new_eng
        for extra_k in ("max_context", "profile", "jev_mode"):
            if extra_k in body and body[extra_k] is not None:
                cfg[extra_k] = body[extra_k]
                if extra_k == "max_context":
                    os.environ["APEX_MAX_CONTEXT"] = str(body[extra_k])
        try:
            cfg_path = _write_apex_config_disk(cfg)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": f"Failed to persist config: {exc}"}, status_code=500)
        return {
            "ok": True,
            "config": cfg,
            "config_path": str(cfg_path),
            "restart_required": restart_required,
        }

    @app.post("/v1/apex/stack/action")
    async def apex_stack_action(request: Request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                body = {}
        except Exception:
            body = {}
        action = str(body.get("action") or request.query_params.get("action") or "").strip().lower()
        if action not in ("restart", "stop", "health", "start"):
            return JSONResponse(
                {"ok": False, "error": f"Unsupported action '{action}'; expected restart, stop, start, or health"},
                status_code=400,
            )
        if action == "health":
            ok_be = await proxy._probe_splash_ready()
            return {
                "ok": True,
                "action": "health",
                "status": "ok" if ok_be else "degraded",
                "backend_ok": ok_be,
                "backend_engine": proxy.resolved_engine,
                "backend_url": proxy.backend_url,
                "backend_model": proxy.backend_model,
            }
        # Locate platform start/stop script
        cmd: list[str] | None = None
        if sys.platform == "win32":
            local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "ApexSwarm"
            ps_name = "stop_apexswarm_windows.ps1" if action == "stop" else "start_apexswarm_windows.ps1"
            candidates = [
                _REPO_ROOT / "windows" / ps_name,
                _REPO_ROOT / ps_name,
                local_app / ps_name,
            ]
            script = next((c for c in candidates if c.is_file()), None)
            if script is not None:
                ps_exe = "powershell.exe"
                if action == "restart":
                    stop_s = next((c for c in (_REPO_ROOT / "windows" / "stop_apexswarm_windows.ps1", _REPO_ROOT / "stop_apexswarm_windows.ps1", local_app / "stop_apexswarm_windows.ps1") if c.is_file()), None)
                    stop_cmd = f"& '{stop_s}'; " if stop_s else ""
                    cmd = [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", f"Start-Sleep -Milliseconds 350; {stop_cmd}& '{script}'"]
                else:
                    cmd = [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", f"Start-Sleep -Milliseconds 350; & '{script}'"]
        else:
            candidates = [
                _REPO_ROOT / "scripts" / "start_apexswarm_stack.sh",
                _REPO_ROOT.parent / "ApexSwarm" / "scripts" / "start_apexswarm_stack.sh",
            ]
            script = next((c for c in candidates if c.is_file()), None)
            if script is not None:
                flag = "--stop" if action == "stop" else ("--restart" if action == "restart" else "")
                shell_cmd = f'sleep 0.35; exec /bin/zsh "{script}" {flag}'.strip()
                cmd = ["/bin/sh", "-c", shell_cmd]
        if cmd is None:
            return JSONResponse(
                {"ok": False, "action": action, "error": "Platform stack control script not found"},
                status_code=404,
            )
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return {"ok": True, "action": action, "scheduled": True, "dry_run": True, "command": cmd}
        try:
            popen_kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            else:
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(cmd, **popen_kwargs)
            return {"ok": True, "action": action, "scheduled": True, "pid": proc.pid}
        except Exception as exc:
            return JSONResponse({"ok": False, "action": action, "error": str(exc)}, status_code=500)

    @app.get("/v1/apex/stats")
    async def apex_stats():
        return await health()

    @app.get("/v1/apex/telemetry")
    async def apex_telemetry():
        """Unified-first ("como un todo") + expandable internal telemetry snapshot for ApexSwarm Control."""
        backend_ok = False
        metrics_data: dict[str, Any] = {}
        if proxy._resolved_engine == "auto":
            await proxy._probe_splash_ready()

        if proxy._resolved_engine in ("splash", "clover", "hybrid", "strata", "llamacpp", "tensorfold"):
            # Splash, Kapitsa Clover, Strata-Inkling, TensorFold & llama.cpp do not expose MLX /v1/metrics — use live tracker + VRAM!
            backend_ok = await proxy._probe_splash_ready()
            metrics_data = await proxy._splash_metrics_snapshot(backend_ok)
        else:
            try:
                sess = await proxy.session()
                async with sess.get(f"{proxy.backend_url}/v1/metrics", timeout=aiohttp.ClientTimeout(total=2)) as r:
                    if r.status == 200:
                        backend_ok = True
                        metrics_data = await r.json()
                        if proxy._resolved_engine == "auto":
                            proxy._resolved_engine = "mlx"
                if not backend_ok:
                    async with sess.get(f"{proxy.backend_url}/health", timeout=aiohttp.ClientTimeout(total=2)) as r:
                        if r.status == 200:
                            backend_ok = True
                            h = await r.json()
                            if proxy._resolved_engine == "auto":
                                proxy._resolved_engine = "mlx"
                            metrics_data = {
                                "engine": {
                                    "model": h.get("model", proxy.backend_model),
                                    "drafter": "dflash2-5L-top16",
                                    "active_lanes": h.get("active_lanes", 0),
                                    "max_lanes": h.get("max_lanes", 0),
                                    "aggregate_tps": 0.0,
                                    "last_aggregate_tps": 0.0,
                                    "dflash2_avg_tok_per_step": 0.0,
                                    "step_ms_ema": 0.0,
                                    "total_tokens_emitted": 0,
                                },
                                "memory": {
                                    "active_gb": h.get("active_memory_gb", 0.0),
                                    "peak_gb": h.get("active_memory_gb", 0.0),
                                    "weights_gb": 16.9,
                                    "pool_kv_gb": h.get("pool_kv_gb", 0.0),
                                    "prefix_cached_tokens": h.get("prefix_cached_tokens", 0),
                                    "prefix_hit_ratio": float(h.get("prefix_hit_ratio", 0.0) or 0.0),
                                    "idle_shrink_events": 0,
                                },
                                "lanes": [],
                            }
            except Exception:
                backend_ok = False

        eng = metrics_data.get("engine") or {}
        mem = metrics_data.get("memory") or {}
        tot_req = proxy.stats.total_requests
        avg_sec = round(proxy.stats.total_wall_sec / tot_req, 1) if tot_req > 0 else 0.0
        fast_pct = round(100.0 * proxy.stats.cascade_fast_hits / max(1, proxy.stats.tier2_apex_deep), 1)
        verified_pct = round(100.0 * proxy.stats.sandbox_verified_count / max(1, tot_req), 1) if tot_req > 0 else 100.0

        swap_stats = metrics_data.get("metal_swap") or metal_swap.get_metal_swap_coordinator().stats()
        ipc_tel = metrics_data.get("ipc_photon") or proxy.ipc_photon_telemetry()
        ttft_p50 = eng.get("ttft_p50_ms")
        ttft_p95 = eng.get("ttft_p95_ms")
        if ttft_p50 is None or ttft_p95 is None:
            ttft_p50, ttft_p95 = proxy._ttft_percentiles_ms()
        pref_ratio = mem.get("prefix_hit_ratio")
        if pref_ratio is None:
            pref_ratio = ipc_tel.get("audited_prefix_hit_ratio") or 0.0
        bust_cnt = int(mem.get("cache_bust_count") if mem.get("cache_bust_count") is not None else ipc_tel.get("cache_bust_count", 0))

        return {
            "ts": time.time(),
            "backend_ok": backend_ok,
            "backend_engine": proxy.resolved_engine,
            # Level 1 — Unified "as one whole model" hero metrics
            "unified": {
                "status": proxy.stats.active_status if backend_ok else "Motor desconectado",
                "stage": proxy.stats.active_stage if backend_ok else "offline",
                "aggregate_tps": eng.get("aggregate_tps", 0.0),
                "last_aggregate_tps": eng.get("last_aggregate_tps", 0.0),
                "dflash2_speedup_x": eng.get("dflash2_avg_tok_per_step", 0.0),
                "spec_accept_rate": eng.get("spec_accept_rate"),
                "active_memory_gb": mem.get("active_gb", 0.0),
                "primary_vram_gb": mem.get("primary_vram_gb", 0.0),
                "fast_vram_gb": mem.get("fast_vram_gb", 0.0),
                "specialist_vram_gb": mem.get("specialist_vram_gb", 0.0),
                "total_memory_gb": proxy._total_vram_gb,
                "active_lanes": eng.get("active_lanes", 0),
                "max_lanes": eng.get("max_lanes", 0),
                "prefix_hit_ratio": round(float(pref_ratio), 4),
                "cache_bust_count": bust_cnt,
                "ttft_p50_ms": round(float(ttft_p50 or 0.0), 2),
                "ttft_p95_ms": round(float(ttft_p95 or 0.0), 2),
                "metal_swap_count": int(swap_stats.get("swaps", 0)),
                "metal_swap_release_ms_total": float(swap_stats.get("release_ms_total", 0.0)),
                "last_wall_sec": round(proxy.stats.last_wall_sec, 1),
                "avg_wall_sec": avg_sec,
                "last_verified_badge": proxy.stats.last_verified_badge,
                "cascade_fast_hit_pct": fast_pct,
                "verified_pct": verified_pct,
                "total_requests": tot_req,
            },
            # Level 2 — Expandable internal swarm & GPU detail
            "detail": {
                "engine": eng,
                "memory": mem,
                "lanes": metrics_data.get("lanes") or [],
                "ipc_photon": ipc_tel,
                "metal_swap": swap_stats,
                "audio_stt": proxy.audio_transcriber.status(),
                "backends": metrics_data.get("backends"),
                "proxy": {
                    "tier0_fast": proxy.stats.tier0_fast,
                    "tier1_tool_swarm": proxy.stats.tier1_tool_swarm,
                    "tier2_apex_deep": proxy.stats.tier2_apex_deep,
                    "cascade_fast_hits": proxy.stats.cascade_fast_hits,
                    "invalid_tool_calls_rejected": proxy.stats.invalid_tool_calls_rejected,
                    "default_deep_lanes": proxy.default_deep_lanes,
                    "default_tool_lanes": proxy.default_tool_lanes,
                },
                "recent_runs": proxy.stats.recent_runs[-12:],
            },
        }

    @app.get("/v1/apex/telemetry/stream")
    async def apex_telemetry_stream(request: Request):
        """4 Hz Server-Sent Events stream feeding ApexSwarm Control's live UI."""
        async def _gen():
            while True:
                if await request.is_disconnected():
                    break
                snap = await apex_telemetry()
                yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.35)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.post("/v1/apex/sandbox/run")
    async def apex_sandbox_run(request: Request):
        """Execute a Python or JavaScript/Node snippet in the offline macOS sandbox-exec runner."""
        body = await request.json()
        code = str(body.get("code") or "")
        lang = str(body.get("language") or "python").strip().lower()
        timeout = min(15, max(1, int(body.get("timeout") or 6)))
        if not code.strip():
            return JSONResponse({"ok": False, "returncode": 1, "stdout": "", "stderr": "Empty code", "seconds": 0.0})
        node_bin = _NODE_BIN if lang in ("js", "javascript", "node") else None
        if lang in ("js", "javascript", "node") and not node_bin:
            return JSONResponse({"ok": False, "returncode": 1, "stdout": "", "stderr": "Node.js not available", "seconds": 0.0})
        t0 = time.perf_counter()
        proc = await asyncio.to_thread(apex_swarm.apex_sandbox.execute, code, node=node_bin, timeout=timeout)
        dt = time.perf_counter() - t0
        return JSONResponse(
            {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "seconds": round(dt, 3),
                "language": "js" if node_bin else "python",
            }
        )

    @app.post("/v1/apex/visual_audit")
    async def apex_visual_audit(request: Request):
        """Fast 1-lane Vision QA + deterministic HTML/JS gate + interactive start check (~1.6s on Splash 1.7.3)."""
        body = await request.json()
        return JSONResponse(await web_svg_pipeline.run_visual_audit(proxy, body))

    @app.post("/v1/apex/harness_step")
    async def apex_harness_step(request: Request):
        """Layer 4 Studio Harness step (legacy single-shot endpoint; new Review Agent SSE is on /v1/apex/review_session)."""
        body = await request.json()
        res = await web_playtester.run_harness_step(
            lambda pl: proxy._backend_chat(pl, use_fast=False),
            proxy.backend_model,
            code=str(body.get("code") or body.get("html") or ""),
            prompt=str(body.get("prompt") or body.get("instruction") or ""),
            client_errors=list(body.get("client_errors") or []),
            snapshot_b64=body.get("snapshot_b64"),
            reference_b64=body.get("reference_b64"),
            mode=str(body.get("mode") or "auto_fix"),
            fast_backend_chat=(lambda pl: proxy._backend_chat(pl, use_fast=True)) if proxy.is_hybrid else None,
            fast_backend_model=proxy.fast_backend_model if proxy.is_hybrid else "",
        )
        return JSONResponse(res)

    @app.post("/v1/apex/review_session")
    async def apex_review_session(request: Request):
        """Interactive agentic Review & Surgical Repair session (SSE streaming or JSON)."""
        body = await request.json()
        from inkling_lab import studio_review_agent

        stream = bool(body.get("stream", False))
        common_kwargs = dict(
            fixer_chat=lambda pl: proxy._backend_chat(pl, use_fast=False),
            fixer_model=proxy.backend_model,
            vision_chat=proxy.vision_backend_chat,
            code=str(body.get("code") or body.get("html") or ""),
            prompt=str(body.get("prompt") or ""),
            instruction=str(body.get("instruction") or ""),
            mode=str(body.get("mode") or "auto_verify"),
            client_errors=list(body.get("client_errors") or []),
            profile=str(body.get("profile") or "auto"),
            csp_mode=str(body.get("csp_mode") or "studio_strict"),
            max_turns=int(body["max_turns"]) if body.get("max_turns") else None,
        )
        if not stream:
            res = await studio_review_agent.run_review_session(**common_kwargs)
            return JSONResponse(res)

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _on_event(ev: dict[str, Any]) -> None:
            await queue.put({"event": "step", "step": ev})

        async def _runner() -> None:
            try:
                res = await studio_review_agent.run_review_session(**common_kwargs, on_event=_on_event)
                await queue.put({"event": "result", "result": res})
            except Exception as exc:
                await queue.put({
                    "event": "result",
                    "result": {
                        "ok": False,
                        "changed": False,
                        "action": "error",
                        "code": common_kwargs["code"],
                        "summary": f"Error en sesión de revisión: {type(exc).__name__}: {str(exc)[:180]}",
                        "score": None,
                        "defects": [],
                        "steps": [],
                        "usage": {},
                    },
                })
            finally:
                await queue.put(None)

        async def _sse_gen():
            task = asyncio.create_task(_runner())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(
            _sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # Multi-Agent Swarm Board & Coordination Hub (/v1/swarm/*)
    # ------------------------------------------------------------------
    from inkling_lab import swarm_board as _swarm_board

    @app.get("/v1/swarm")
    async def swarm_list():
        mgr = _swarm_board.get_swarm_manager()
        return JSONResponse({"ok": True, "swarms": mgr.list_swarms()})

    @app.post("/v1/swarm")
    async def swarm_create(request: Request):
        body = await request.json()
        goal = str(body.get("goal") or "").strip()
        if not goal:
            return JSONResponse({"ok": False, "error": "goal is required"}, status_code=400)
        mgr = _swarm_board.get_swarm_manager()
        try:
            swarm = await asyncio.to_thread(
                mgr.create_swarm,
                goal=goal,
                title=str(body.get("title") or ""),
                workspace_path=str(body.get("workspace_path") or ""),
                backend=str(body.get("backend") or "omp"),
                coordinator_model=str(body.get("coordinator_model") or "apex-swarm-max"),
                default_worker_model=str(body.get("default_worker_model") or "apex-swarm-auto"),
                max_workers=int(body.get("max_workers") or 6),
            )
            return JSONResponse({"ok": True, "swarm": swarm})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.get("/v1/swarm/{swarm_id}")
    async def swarm_get(swarm_id: str):
        mgr = _swarm_board.get_swarm_manager()
        s = mgr.get_swarm(swarm_id)
        if not s:
            return JSONResponse({"ok": False, "error": "swarm not found"}, status_code=404)
        return JSONResponse(s)

    @app.get("/v1/swarm/{swarm_id}/blackboard")
    async def swarm_get_blackboard(swarm_id: str, max_chars: int = 1200):
        mgr = _swarm_board.get_swarm_manager()
        try:
            bb = mgr.get_blackboard(swarm_id)
            return JSONResponse(
                {
                    "ok": True,
                    "swarm_id": swarm_id,
                    "blackboard": bb.snapshot(),
                    "compact": bb.render_compact(max_chars=max(128, min(8000, int(max_chars)))),
                    "stats": bb.stats(),
                }
            )
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.post("/v1/swarm/{swarm_id}/blackboard")
    async def swarm_add_blackboard_entry(swarm_id: str, request: Request):
        body = await request.json()
        slot = str(body.get("slot") or "").strip()
        key = str(body.get("key") or "").strip()
        if not slot or not key:
            return JSONResponse({"ok": False, "error": "slot and key are required"}, status_code=400)
        mgr = _swarm_board.get_swarm_manager()
        try:
            entry = mgr.add_blackboard_entry(
                swarm_id,
                slot,
                key,
                body.get("value"),
                source=str(body.get("source") or "deterministic"),
                verified=bool(body.get("verified", True)),
                confidence=float(body.get("confidence", 1.0)),
                file_anchors=body.get("file_anchors"),
                metadata=body.get("metadata"),
            )
            bb = mgr.get_blackboard(swarm_id)
            return JSONResponse(
                {
                    "ok": True,
                    "swarm_id": swarm_id,
                    "entry": entry,
                    "version": bb.version,
                    "stats": bb.stats(),
                }
            )
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.get("/v1/swarm/{swarm_id}/compacted-context")
    async def swarm_get_compacted_context(
        swarm_id: str,
        max_local_posts: int = 6,
        meta_chunk_size: int = 4,
        query: str | None = None,
        query_evidence_chars: int = 3600,
    ):
        mgr = _swarm_board.get_swarm_manager()
        try:
            ctx = mgr.get_compacted_board_context(
                swarm_id,
                max_local_posts=max_local_posts,
                meta_chunk_size=meta_chunk_size,
                query=query,
                query_evidence_chars=query_evidence_chars,
            )
            return JSONResponse(ctx)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.patch("/v1/swarm/{swarm_id}/overview")
    async def swarm_patch_overview(swarm_id: str, request: Request):
        body = await request.json()
        mgr = _swarm_board.get_swarm_manager()
        try:
            res = mgr.update_overview(swarm_id, title=body.get("title"), goal=body.get("goal"))
            return JSONResponse({"ok": True, **res})
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.post("/v1/swarm/{swarm_id}/groups")
    async def swarm_upsert_group(swarm_id: str, request: Request):
        body = await request.json()
        mgr = _swarm_board.get_swarm_manager()
        try:
            grp = mgr.upsert_group(
                swarm_id,
                group_id=str(body.get("group_id") or ""),
                title=str(body.get("title") or ""),
                status=str(body.get("status") or "in_progress"),
                owner=str(body.get("owner") or ""),
                progress=body.get("progress"),
                summary=str(body.get("summary") or ""),
            )
            cap = mgr.capacity_snapshot(swarm_id)
            hint = ""
            grp_owner = str(grp.get("owner") or "").strip().lower()
            grp_status = str(grp.get("status") or "").strip().lower()
            if grp_status not in ("done", "verified"):
                if any(u["owner"] == grp_owner and u["group_id"] == grp["id"] for u in cap["unspawned_group_owners"]):
                    hint = (
                        f"Owner '{grp_owner}' is NOT a live agent yet — swarm_update_group only updates the Overview card. "
                        f"Call swarm_add(name='{grp_owner}', ...) to spawn them in parallel ({cap['free_worker_slots']} slots free)."
                    )
                elif grp_owner == "coordinator" and cap["free_worker_slots"] > 0:
                    hint = (
                        f"Group '{grp['id']}' is assigned to coordinator while {cap['free_worker_slots']}/{cap['max_workers']} "
                        "parallel worker slots are free. Prefer delegating this group to a parallel worker via swarm_add."
                    )
            resp_obj: dict[str, Any] = {"ok": True, "group": grp, **cap}
            if hint:
                resp_obj["hint"] = hint
            return JSONResponse(resp_obj)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.post("/v1/swarm/{swarm_id}/members")
    async def swarm_add_members(swarm_id: str, request: Request):
        body = await request.json()
        mgr = _swarm_board.get_swarm_manager()
        try:
            created = await asyncio.to_thread(
                mgr.add_workers,
                swarm_id,
                name=str(body.get("name") or ""),
                role=str(body.get("role") or "Worker"),
                brief=str(body.get("brief") or ""),
                added_by=str(body.get("added_by") or "coordinator"),
                model=str(body.get("model") or ""),
                workspace_mode=str(body.get("workspace_mode") or "inherit"),
                n=int(body.get("n") or 1),
                tasks=body.get("tasks") if isinstance(body.get("tasks"), list) else None,
            )
            cap = mgr.capacity_snapshot(swarm_id)
            return JSONResponse({"ok": True, "members": created, **cap})
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.patch("/v1/swarm/{swarm_id}/members/{name}")
    async def swarm_patch_member(swarm_id: str, name: str, request: Request):
        body = await request.json()
        mgr = _swarm_board.get_swarm_manager()
        try:
            m = mgr.update_member_state(
                swarm_id,
                name,
                state=body.get("state"),
                active_tool=body.get("active_tool"),
                tokens=body.get("tokens"),
                wall_sec=body.get("wall_sec"),
            )
            return JSONResponse({"ok": True, "member": m})
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.post("/v1/swarm/{swarm_id}/members/{name}/merge")
    async def swarm_merge_member(swarm_id: str, name: str):
        mgr = _swarm_board.get_swarm_manager()
        try:
            res = await asyncio.to_thread(mgr.merge_worker_worktree, swarm_id, name)
            return JSONResponse(res, status_code=200 if res.get("ok") else 409)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.post("/v1/swarm/{swarm_id}/members/{name}/model")
    async def swarm_switch_model(swarm_id: str, name: str, request: Request):
        body = await request.json()
        mgr = _swarm_board.get_swarm_manager()
        try:
            m = mgr.switch_member_model(swarm_id, name, str(body.get("model") or ""), str(body.get("reason") or ""))
            return JSONResponse({"ok": True, "member": m})
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/v1/swarm/{swarm_id}/members/{name}/kill")
    async def swarm_kill_member(swarm_id: str, name: str, request: Request):
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        mgr = _swarm_board.get_swarm_manager()
        try:
            m = await asyncio.to_thread(mgr.kill_worker, swarm_id, name, caller=str(body.get("caller") or "coordinator"))
            return JSONResponse({"ok": True, "member": m})
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/v1/swarm/{swarm_id}/posts")
    async def swarm_create_post(swarm_id: str, request: Request):
        body = await request.json()
        mgr = _swarm_board.get_swarm_manager()
        try:
            post = mgr.add_post(
                swarm_id,
                author=str(body.get("author") or "user"),
                content=str(body.get("content") or ""),
                to=str(body.get("to") or ""),
                kind=str(body.get("kind") or "message"),
            )
            return JSONResponse({"ok": True, "post": post})
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.post("/v1/swarm/{swarm_id}/snapshots")
    async def swarm_create_snapshot(swarm_id: str, request: Request):
        body = await request.json()
        mgr = _swarm_board.get_swarm_manager()
        try:
            snap = await asyncio.to_thread(
                mgr.add_snapshot,
                swarm_id,
                caption=str(body.get("caption") or ""),
                author=str(body.get("author") or "system"),
                image_path=str(body.get("image_path") or ""),
            )
            return JSONResponse({"ok": True, "snapshot": snap})
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.post("/v1/swarm/{swarm_id}/stop")
    async def swarm_stop(swarm_id: str, request: Request):
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        mgr = _swarm_board.get_swarm_manager()
        try:
            s = mgr.stop_swarm(swarm_id, status=str(body.get("status") or "stopped"))
            return JSONResponse({"ok": True, "swarm": s})
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

    @app.get("/v1/swarm/{swarm_id}/events")
    async def swarm_events(swarm_id: str, request: Request):
        mgr = _swarm_board.get_swarm_manager()
        s = mgr.get_swarm(swarm_id)
        if not s:
            return JSONResponse({"ok": False, "error": "swarm not found"}, status_code=404)
        q = mgr.subscribe(swarm_id)

        async def _gen():
            try:
                yield f"data: {json.dumps({'type': 'snapshot', 'swarm_id': swarm_id, 'payload': s}, ensure_ascii=False)}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                mgr.unsubscribe(swarm_id, q)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.get("/v1/swarm/{swarm_id}/wait")
    async def swarm_wait(
        swarm_id: str,
        request: Request,
        since_seq: int = 0,
        member: str = "",
        mentions_only: bool = True,
        timeout: float = 60.0,
    ):
        """Reactive long-poll endpoint for MCP `swarm_wait` (zero busy-polling, event-driven wakeup)."""
        mgr = _swarm_board.get_swarm_manager()
        s0 = mgr.get_swarm(swarm_id)
        if not s0:
            return JSONResponse({"ok": False, "error": "swarm not found"}, status_code=404)

        caller = member.lstrip("@").strip().lower()
        since_n = max(0, int(since_seq))
        wait_budget = max(0.05, min(300.0, float(timeout)))

        def _post_matches(post: dict[str, Any]) -> bool:
            if not isinstance(post, dict):
                return False
            author = str(post.get("author") or "").lstrip("@").strip().lower()
            if caller and author == caller:
                return False
            if not mentions_only or not caller:
                return True
            mentions = [str(m).lstrip("@").strip().lower() for m in (post.get("mentions") or [])]
            if caller in mentions or "all" in mentions:
                return True
            txt_low = str(post.get("content") or "").lower()
            return (f"@{caller}" in txt_low) or ("@all" in txt_low)

        def _member_killed(sw: dict[str, Any]) -> bool:
            if not caller:
                return False
            for m in sw.get("members") or []:
                if str(m.get("name") or "").lower() == caller and m.get("state") == "killed":
                    return True
            return False

        def _check_snapshot(sw: dict[str, Any]) -> tuple[bool, str, list[dict[str, Any]], int]:
            posts = sw.get("posts") or []
            latest = len(posts)
            unseen = [
                {**p, "seq": since_n + idx + 1}
                for idx, p in enumerate(posts[since_n:])
                if isinstance(p, dict)
            ]
            if sw.get("status") not in ("running", "active", None) or _member_killed(sw):
                return True, "status", unseen, latest
            matched = [p for p in unseen if _post_matches(p)]
            if matched:
                return True, ("mention" if mentions_only else "post"), unseen, latest
            return False, "waiting", unseen, latest

        # Subscribe BEFORE checking current state so no event between check and await can be missed!
        q = mgr.subscribe(swarm_id)
        try:
            woken, reason, unseen, latest = _check_snapshot(s0)
            if woken:
                return JSONResponse({
                    "ok": True,
                    "woken": True,
                    "reason": reason,
                    "since_seq": since_n,
                    "latest_seq": latest,
                    "swarm_status": s0.get("status"),
                    "new_posts": unseen,
                })

            deadline = time.monotonic() + wait_budget
            while True:
                if await request.is_disconnected():
                    break
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                try:
                    _ev = await asyncio.wait_for(q.get(), timeout=min(rem, 5.0))
                except asyncio.TimeoutError:
                    continue
                sw_now = mgr.get_swarm(swarm_id)
                if not sw_now:
                    return JSONResponse({"ok": False, "error": "swarm not found"}, status_code=404)
                woken, reason, unseen, latest = _check_snapshot(sw_now)
                if woken:
                    return JSONResponse({
                        "ok": True,
                        "woken": True,
                        "reason": reason,
                        "since_seq": since_n,
                        "latest_seq": latest,
                        "swarm_status": sw_now.get("status"),
                        "new_posts": unseen,
                    })

            sw_end = mgr.get_swarm(swarm_id) or s0
            _, _, unseen, latest = _check_snapshot(sw_end)
            return JSONResponse({
                "ok": True,
                "woken": False,
                "reason": "timeout",
                "since_seq": since_n,
                "latest_seq": latest,
                "swarm_status": sw_end.get("status"),
                "new_posts": unseen,
            })
        finally:
            mgr.unsubscribe(swarm_id, q)

    # ------------------------------------------------------------------
    # Localhost-Authenticated Memory Engine API (/v1/memory/*)
    # ------------------------------------------------------------------
    def _require_memory_auth(request: Request) -> JSONResponse | None:
        auth = proxy.get_memory_auth()
        ok, status_code, detail = auth.validate_request(request.headers)
        if not ok:
            return JSONResponse({"ok": False, "error": detail}, status_code=status_code)
        return None

    def _validate_ui_session_request(request: Request) -> JSONResponse | None:
        """Strictly validate same-origin localhost access for the built-in Web UI token bootstrap."""
        lower_map = {str(k).lower(): str(v).strip() for k, v in request.headers.items()}
        host = lower_map.get("host", "")
        if not memory_store.LocalMemoryAuth.validate_host(host):
            return JSONResponse(
                {"ok": False, "error": "Forbidden: invalid Host header (localhost only)"},
                status_code=403,
            )
        origin = lower_map.get("origin", "")
        if origin:
            if not memory_store.LocalMemoryAuth.validate_origin(origin):
                return JSONResponse(
                    {"ok": False, "error": "Forbidden: untrusted Origin header"},
                    status_code=403,
                )
            parsed_origin = urlparse(origin)
            if parsed_origin.netloc.lower() != host.lower():
                return JSONResponse(
                    {"ok": False, "error": "Forbidden: cross-origin request rejected"},
                    status_code=403,
                )
        referer = lower_map.get("referer", "")
        if referer:
            parsed_ref = urlparse(referer)
            if (
                parsed_ref.scheme.lower() not in ("http", "https")
                or not memory_store.LocalMemoryAuth.validate_host(parsed_ref.netloc)
                or parsed_ref.netloc.lower() != host.lower()
            ):
                return JSONResponse(
                    {"ok": False, "error": "Forbidden: untrusted or mismatched Referer header"},
                    status_code=403,
                )
        sec_fetch_site = lower_map.get("sec-fetch-site", "").lower()
        if sec_fetch_site:
            if sec_fetch_site != "same-origin":
                return JSONResponse(
                    {"ok": False, "error": f"Forbidden: Sec-Fetch-Site={sec_fetch_site} is not same-origin"},
                    status_code=403,
                )
            return None
        if not origin and referer:
            return None
        return JSONResponse(
            {
                "ok": False,
                "error": "Forbidden: same-origin proof required (Sec-Fetch-Site: same-origin or matching localhost Referer)",
            },
            status_code=403,
        )

    @app.get("/v1/memory/ui_session")
    async def memory_ui_session_endpoint(request: Request):
        denied = _validate_ui_session_request(request)
        if denied is not None:
            return denied
        auth = proxy.get_memory_auth()
        token = auth.get_or_create_token()
        cached_ns = [
            proxy._memory_store_namespaces.get(_ck, _ck)
            for _ck in list(proxy._memory_stores.keys())
        ]
        return JSONResponse(
            {
                "ok": True,
                "mode": memory_store.get_memory_mode(),
                "token": token,
                "pool_stats": {
                    "pool_size": len(proxy._memory_stores),
                    "pool_max": proxy._memory_store_pool_max,
                    "cached_namespaces": cached_ns,
                },
            },
            headers={"Cache-Control": "no-store", "Vary": "Origin, Sec-Fetch-Site, Host"},
        )

    @app.get("/v1/memory/inspect")
    async def memory_inspect_endpoint(
        request: Request,
        namespace: str = "",
        limit: int = 100,
        include_inactive: bool = False,
    ):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        ns = namespace.strip()
        if not ns:
            return JSONResponse({"ok": False, "error": "namespace is required"}, status_code=400)
        db_path = memory_store.default_memory_db_path(ns)
        if str(db_path) not in proxy._memory_stores and not db_path.is_file():
            return JSONResponse(
                {
                    "ok": True,
                    "mode": memory_store.get_memory_mode(),
                    "namespace": ns,
                    "exists": False,
                    "stats": {
                        "namespace": ns,
                        "db_path": str(db_path),
                        "db_bytes": 0,
                        "episodes_total": 0,
                        "episodes_unconsolidated": 0,
                        "facts_total": 0,
                        "facts_active": 0,
                        "facts_stale": 0,
                        "playbooks_active": 0,
                        "playbooks_stale": 0,
                        "playbooks_quarantined": 0,
                        "edges_total": 0,
                    },
                    "facts": [],
                    "playbooks": [],
                    "episodes": [],
                }
            )
        lim = max(1, min(500, int(limit)))
        store = proxy.get_memory_store(ns)
        facts = store.list_facts(ns, active_only=not bool(include_inactive), include_stale=True, limit=lim)
        playbooks = store.list_playbooks(ns, status=None, limit=lim)
        episodes = store.list_episodes(ns, unconsolidated_only=False, limit=min(lim, 50))
        st = store.stats(namespace=ns)
        return JSONResponse(
            {
                "ok": True,
                "mode": memory_store.get_memory_mode(),
                "namespace": ns,
                "exists": True,
                "stats": st,
                "facts": facts,
                "playbooks": playbooks,
                "episodes": episodes,
            }
        )

    @app.post("/v1/memory/recall")
    async def memory_recall_endpoint(request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        body = await request.json()
        ns = str(body.get("namespace") or "").strip()
        query = str(body.get("query") or "").strip()
        if not ns:
            return JSONResponse({"ok": False, "error": "namespace is required"}, status_code=400)
        if not query:
            return JSONResponse({"ok": False, "error": "query is required"}, status_code=400)
        repo_root = str(body.get("repo_root") or "").strip() or None
        raw_turn = body.get("turn_index")
        turn_idx = int(raw_turn) if raw_turn is not None else None
        store = proxy.get_memory_store(ns)
        results = store.recall(
            query,
            ns,
            limit=max(1, min(50, int(body.get("limit") or 8))),
            min_score=float(body.get("min_score", 0.15)),
            repo_root=repo_root,
            include_episodes=bool(body.get("include_episodes", True)),
            include_facts=bool(body.get("include_facts", True)),
            include_playbooks=bool(body.get("include_playbooks", True)),
            include_stale=bool(body.get("include_stale", False)),
            auto_inject=bool(body.get("auto_inject", False)),
            update_hits=bool(body.get("update_hits", False)),
            min_trust_level=body.get("min_trust_level"),
            kinds=body.get("kinds"),
            session_id=str(body.get("session_id") or ""),
            turn_index=turn_idx,
            cooldown_turns=max(0, int(body.get("cooldown_turns", memory_store.DEFAULT_COOLDOWN_TURNS))),
            max_pairwise_jaccard=float(
                body.get("max_pairwise_jaccard", memory_store.DEFAULT_MAX_PAIRWISE_JACCARD)
            ),
            enable_bilingual=bool(body.get("enable_bilingual", True)),
        )
        formatted = memory_store.format_recalled_context(
            results,
            max_chars=max(200, min(16000, int(body.get("max_chars") or 2400))),
            constraints_only=bool(body.get("constraints_only", False)),
        )
        return JSONResponse(
            {
                "ok": True,
                "namespace": ns,
                "count": len(results),
                "results": results,
                "formatted": formatted,
            }
        )

    @app.post("/v1/memory/store")
    async def memory_store_endpoint(request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        body = await request.json()
        ns = str(body.get("namespace") or "").strip()
        if not ns:
            return JSONResponse({"ok": False, "error": "namespace is required"}, status_code=400)
        action = str(body.get("action") or "").strip().lower()
        item_type = str(body.get("item_type") or body.get("type") or "episode").strip().lower()
        repo_root = str(body.get("repo_root") or "").strip() or None
        store = proxy.get_memory_store(ns)
        try:
            if action == "supersede":
                old_fact_id = str(body.get("old_fact_id") or "").strip()
                new_claim = str(body.get("new_claim") or body.get("claim") or body.get("content") or "").strip()
                if not old_fact_id:
                    return JSONResponse({"ok": False, "error": "old_fact_id is required"}, status_code=400)
                if not new_claim:
                    return JSONResponse({"ok": False, "error": "new_claim is required"}, status_code=400)
                req_vb = str(body.get("verified_by") or "").strip()
                if req_vb not in memory_store.TRUSTED_VERIFIERS:
                    return JSONResponse(
                        {
                            "ok": False,
                            "error": (
                                f"Refusing unverified fact supersession (verified_by={req_vb!r}). "
                                f"Expected one of {sorted(memory_store.TRUSTED_VERIFIERS)}."
                            ),
                        },
                        status_code=403,
                    )
                item = store.supersede_fact(
                    old_fact_id,
                    new_claim,
                    category=body.get("category"),
                    file_anchors=body.get("file_anchors"),
                    git_anchor_sha=str(body.get("git_anchor_sha") or ""),
                    source_episode_ids=body.get("source_episode_ids"),
                    trust_level=body.get("trust_level", "verified_oracle"),
                    verified_by=req_vb,
                    confidence=float(body["confidence"]) if body.get("confidence") is not None else None,
                    repo_root=repo_root,
                    carry_unchanged=bool(body.get("carry_unchanged", True)),
                    unchanged_invariants=body.get("unchanged_invariants"),
                )
                return JSONResponse(
                    {"ok": True, "namespace": ns, "action": "supersede", "item_type": "fact", "item": item}
                )
            if item_type == "episode":
                content = str(body.get("content_verbatim") or body.get("content") or "")
                item = store.store_episode(
                    ns,
                    content,
                    kind=str(body.get("kind") or "observation"),
                    session_id=str(body.get("session_id") or ""),
                    swarm_id=str(body.get("swarm_id") or ""),
                    git_sha=str(body.get("git_sha") or ""),
                    file_anchors=body.get("file_anchors"),
                    trust_level=body.get("trust_level", "assistant_observed"),
                    verified_by=str(body.get("verified_by") or ""),
                    ttl_seconds=body.get("ttl_seconds"),
                    repo_root=repo_root,
                )
            elif item_type == "fact":
                claim = str(body.get("claim") or body.get("content") or "")
                item = store.store_fact(
                    ns,
                    claim,
                    category=str(body.get("category") or "general"),
                    file_anchors=body.get("file_anchors"),
                    git_anchor_sha=str(body.get("git_anchor_sha") or ""),
                    source_episode_ids=body.get("source_episode_ids"),
                    trust_level=body.get("trust_level", "assistant_observed"),
                    verified_by=str(body.get("verified_by") or ""),
                    confidence=float(body.get("confidence", 0.85)),
                    repo_root=repo_root,
                )
            elif item_type == "playbook":
                scope_pattern = str(body.get("scope_pattern") or "*").strip()
                rule_text = str(body.get("rule_text") or body.get("content") or "")
                item = store.store_playbook(
                    ns,
                    scope_pattern,
                    rule_text,
                    file_anchors=body.get("file_anchors"),
                    source_episode_ids=body.get("source_episode_ids"),
                    git_anchor_sha=str(body.get("git_anchor_sha") or ""),
                    verified_by=str(body.get("verified_by") or ""),
                    trust_level=body.get("trust_level", "assistant_observed"),
                    repo_root=repo_root,
                )
            elif item_type == "oracle_lesson":
                error_signature = str(body.get("error_signature") or "").strip()
                guardrail = str(body.get("guardrail") or body.get("content") or "").strip()
                item = store.record_oracle_lesson(
                    ns,
                    error_signature=error_signature,
                    guardrail=guardrail,
                    file_anchors=body.get("file_anchors"),
                    scope_pattern=str(body.get("scope_pattern") or ""),
                    session_id=str(body.get("session_id") or ""),
                    git_sha=str(body.get("git_sha") or ""),
                    verified_by=str(body.get("verified_by") or ""),
                    repo_root=repo_root,
                    max_per_scope=max(1, min(10, int(body.get("max_per_scope") or 2))),
                )
            else:
                return JSONResponse(
                    {"ok": False, "error": f"Unsupported item_type: {item_type}"}, status_code=400
                )
            return JSONResponse({"ok": True, "namespace": ns, "item_type": item_type, "item": item})
        except memory_store.UntrustedPromotionError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=403)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/v1/memory/verify")
    async def memory_verify_endpoint(request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        body = await request.json()
        ns = str(body.get("namespace") or "").strip()
        item_id = str(body.get("item_id") or "").strip()
        file_anchors = body.get("file_anchors")
        repo_root = str(body.get("repo_root") or "").strip() or None
        if item_id:
            if not ns:
                return JSONResponse({"ok": False, "error": "namespace is required with item_id"}, status_code=400)
            store = proxy.get_memory_store(ns)
            try:
                res = store.verify_item_anchors(item_id, repo_root=repo_root)
                return JSONResponse({"ok": True, **res})
            except KeyError as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
            except ValueError as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        if file_anchors is not None:
            try:
                res = memory_store.verify_anchors(
                    file_anchors,
                    repo_root=repo_root,
                    git_anchor_sha=str(body.get("git_anchor_sha") or ""),
                    check_git_dirty=bool(body.get("check_git_dirty", False)),
                )
                return JSONResponse({"ok": True, **res})
            except ValueError as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        return JSONResponse({"ok": False, "error": "item_id or file_anchors is required"}, status_code=400)

    @app.get("/v1/memory/playbooks")
    async def memory_playbooks_get(request: Request, namespace: str = "", status: str = "active", limit: int = 50):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        ns = namespace.strip()
        if not ns:
            return JSONResponse({"ok": False, "error": "namespace is required"}, status_code=400)
        store = proxy.get_memory_store(ns)
        items = store.list_playbooks(ns, status=status or None, limit=max(1, min(200, int(limit))))
        return JSONResponse({"ok": True, "namespace": ns, "count": len(items), "playbooks": items})

    @app.post("/v1/memory/playbooks")
    async def memory_playbooks_post(request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        body = await request.json()
        ns = str(body.get("namespace") or "").strip()
        if not ns:
            return JSONResponse({"ok": False, "error": "namespace is required"}, status_code=400)
        store = proxy.get_memory_store(ns)
        if body.get("action") == "record_outcome" or (body.get("playbook_id") and "success" in body):
            pb_id = str(body.get("playbook_id") or "").strip()
            if not pb_id:
                return JSONResponse({"ok": False, "error": "playbook_id is required"}, status_code=400)
            try:
                res = store.record_playbook_outcome(
                    pb_id,
                    bool(body.get("success")),
                    source=str(body.get("source") or ""),
                )
                return JSONResponse({"ok": True, "namespace": ns, "playbook": res})
            except memory_store.UntrustedGradingError as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=403)
            except KeyError as exc:
                return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        st_filter = body.get("status", "active")
        items = store.list_playbooks(
            ns,
            status=str(st_filter) if st_filter is not None else None,
            limit=max(1, min(200, int(body.get("limit") or 50))),
        )
        return JSONResponse({"ok": True, "namespace": ns, "count": len(items), "playbooks": items})

    @app.post("/v1/memory/forget")
    async def memory_forget_endpoint(request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        body = await request.json()
        ns = str(body.get("namespace") or "").strip()
        if not ns:
            return JSONResponse({"ok": False, "error": "namespace is required"}, status_code=400)
        store = proxy.get_memory_store(ns)
        res = store.forget(
            ns,
            item_id=body.get("item_id"),
            query=body.get("query"),
            item_type=body.get("item_type"),
            actor=str(body.get("actor") or "user_explicit"),
        )
        return JSONResponse({"ok": True, "namespace": ns, **res})

    @app.post("/v1/memory/hygiene")
    async def memory_hygiene_endpoint(request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        body = await request.json()
        ns = str(body.get("namespace") or "").strip()
        if not ns:
            return JSONResponse({"ok": False, "error": "namespace is required"}, status_code=400)
        repo_root = str(body.get("repo_root") or "").strip() or None
        store = proxy.get_memory_store(ns)
        res = store.run_deterministic_hygiene(ns, repo_root=repo_root)
        return JSONResponse({"ok": True, "namespace": ns, **res})

    @app.get("/v1/memory/stats")
    async def memory_stats_endpoint(request: Request, namespace: str = ""):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        ns = namespace.strip()
        if not ns:
            cached_ns: list[str] = []
            stores_tel: dict[str, Any] = {}
            for _ck, _st in list(proxy._memory_stores.items()):
                _st_ns = proxy._memory_store_namespaces.get(_ck, _ck)
                cached_ns.append(_st_ns)
                try:
                    stores_tel[_st_ns] = _st.stats(namespace=_st_ns if _st_ns != _ck else None)
                except Exception:
                    pass
            return JSONResponse(
                {
                    "ok": True,
                    "mode": memory_store.get_memory_mode(),
                    "pool_size": len(proxy._memory_stores),
                    "pool_max": proxy._memory_store_pool_max,
                    "cached_namespaces": cached_ns,
                    "stores": stores_tel,
                }
            )
        db_path = memory_store.default_memory_db_path(ns)
        if str(db_path) not in proxy._memory_stores and not db_path.is_file():
            return JSONResponse(
                {
                    "ok": True,
                    "mode": memory_store.get_memory_mode(),
                    "namespace": ns,
                    "exists": False,
                    "db_path": str(db_path),
                    "db_bytes": 0,
                    "episodes_total": 0,
                    "episodes_unconsolidated": 0,
                    "facts_total": 0,
                    "facts_active": 0,
                    "facts_stale": 0,
                    "playbooks_active": 0,
                    "playbooks_stale": 0,
                    "playbooks_quarantined": 0,
                    "edges_total": 0,
                }
            )
        store = proxy.get_memory_store(ns)
        res = store.stats(namespace=ns)
        return JSONResponse({"ok": True, "mode": memory_store.get_memory_mode(), "exists": True, **res})

    # ------------------------------------------------------------------
    # First-Class Projects API (/v1/projects/*) — Zero-Config Human UX
    # ------------------------------------------------------------------
    def _sync_project_instructions_fact(proj: dict[str, Any], instructions_text: str) -> dict[str, Any]:
        pstore = proxy.get_project_store()
        clean_instr, _ = memory_store.scrub_secrets(str(instructions_text or "").strip())
        clean_instr = re.sub(r"```[\s\S]*?```", " ", clean_instr).strip()[:1200].strip()
        old_fid = str(proj.get("instructions_fact_id") or "").strip()
        ns = str(proj.get("namespace") or "").strip()
        if not ns:
            return proj
        if clean_instr:
            store = proxy.get_memory_store(ns)
            if old_fid:
                try:
                    fact = store.supersede_fact(
                        old_fid,
                        clean_instr,
                        category="project_instructions",
                        trust_level="user_explicit",
                        verified_by="user_explicit",
                        carry_unchanged=False,
                    )
                except KeyError:
                    fact = store.store_fact(
                        ns,
                        clean_instr,
                        category="project_instructions",
                        trust_level="user_explicit",
                        verified_by="user_explicit",
                    )
            else:
                fact = store.store_fact(
                    ns,
                    clean_instr,
                    category="project_instructions",
                    trust_level="user_explicit",
                    verified_by="user_explicit",
                )
            return pstore.update_project(proj["id"], instructions=clean_instr, instructions_fact_id=fact["id"])
        if old_fid:
            db_path = memory_store.default_memory_db_path(ns)
            if str(db_path) in proxy._memory_stores or db_path.is_file():
                try:
                    proxy.get_memory_store(ns).forget(
                        ns, item_id=old_fid, item_type="fact", actor="user_explicit"
                    )
                except Exception:
                    pass
            return pstore.update_project(proj["id"], instructions="", instructions_fact_id="")
        return proj

    @app.get("/v1/projects")
    async def projects_list_endpoint(request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        pstore = proxy.get_project_store()
        enriched: list[dict[str, Any]] = []
        for proj in pstore.list_projects():
            row = dict(proj)
            ns = proj["namespace"]
            db_path = memory_store.default_memory_db_path(ns)
            has_mem = str(db_path) in proxy._memory_stores or db_path.is_file()
            mem_count = 0
            if has_mem:
                try:
                    st = proxy.get_memory_store(ns).stats(namespace=ns)
                    mem_count = int(st.get("facts_active") or 0) + int(st.get("playbooks_active") or 0)
                except Exception:
                    pass
            row["has_memory"] = has_mem
            row["memory_count"] = mem_count
            enriched.append(row)
        return JSONResponse({"ok": True, "count": len(enriched), "projects": enriched})

    @app.post("/v1/projects")
    async def projects_create_endpoint(request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        body = await request.json()
        name = str(body.get("name") or "").strip()
        if not name:
            return JSONResponse({"ok": False, "error": "Project name is required"}, status_code=400)
        try:
            pstore = proxy.get_project_store()
            proj = pstore.create_project(
                name,
                client_name=str(body.get("client_name") or ""),
                description=str(body.get("description") or ""),
                instructions=str(body.get("instructions") or ""),
                color=str(body.get("color") or "#6366f1"),
            )
            if str(proj.get("instructions") or "").strip():
                proj = _sync_project_instructions_fact(proj, str(proj["instructions"]))
            return JSONResponse({"ok": True, "project": proj})
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.patch("/v1/projects/{project_id}")
    async def projects_update_endpoint(project_id: str, request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        pstore = proxy.get_project_store()
        if pstore.get_project(project_id) is None:
            return JSONResponse({"ok": False, "error": f"Unknown project: {project_id}"}, status_code=404)
        body = await request.json()
        try:
            updated = pstore.update_project(
                project_id,
                name=body.get("name") if "name" in body else None,
                client_name=body.get("client_name") if "client_name" in body else None,
                description=body.get("description") if "description" in body else None,
                instructions=body.get("instructions") if "instructions" in body else None,
                color=body.get("color") if "color" in body else None,
            )
            if "instructions" in body:
                updated = _sync_project_instructions_fact(updated, str(body.get("instructions") or ""))
            return JSONResponse({"ok": True, "project": updated})
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.delete("/v1/projects/{project_id}")
    async def projects_delete_endpoint(project_id: str, request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        pstore = proxy.get_project_store()
        proj = pstore.get_project(project_id)
        if proj is None:
            return JSONResponse({"ok": False, "error": f"Unknown project: {project_id}"}, status_code=404)
        files_removed = proxy.delete_memory_namespace_db(proj["namespace"])
        pstore.delete_project(project_id)
        return JSONResponse(
            {
                "ok": True,
                "deleted": True,
                "project_id": project_id,
                "namespace": proj["namespace"],
                "files_removed": files_removed,
            }
        )

    @app.get("/v1/projects/{project_id}/memories")
    async def projects_memories_get_endpoint(project_id: str, request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        pstore = proxy.get_project_store()
        proj = pstore.get_project(project_id)
        if proj is None:
            return JSONResponse({"ok": False, "error": f"Unknown project: {project_id}"}, status_code=404)
        ns = proj["namespace"]
        db_path = memory_store.default_memory_db_path(ns)
        if str(db_path) not in proxy._memory_stores and not db_path.is_file():
            return JSONResponse({"ok": True, "project": proj, "count": 0, "memories": []})
        store = proxy.get_memory_store(ns)
        facts = store.list_facts(ns, active_only=True, include_stale=True, limit=100)
        playbooks = store.list_playbooks(ns, status="active", limit=50)
        cards = memory_autocapture.format_human_memories(facts, playbooks=playbooks)
        return JSONResponse({"ok": True, "project": proj, "count": len(cards), "memories": cards})

    @app.post("/v1/projects/{project_id}/memories")
    async def projects_memories_post_endpoint(project_id: str, request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        pstore = proxy.get_project_store()
        proj = pstore.get_project(project_id)
        if proj is None:
            return JSONResponse({"ok": False, "error": f"Unknown project: {project_id}"}, status_code=404)
        body = await request.json()
        raw_txt = str(body.get("text") or body.get("content") or "").strip()
        clean_txt = re.sub(r"```[\s\S]*?```", " ", raw_txt).strip()
        clean_txt, _ = memory_store.scrub_secrets(clean_txt)
        clean_txt = clean_txt[:300].strip()
        if len(clean_txt) < 2:
            return JSONResponse({"ok": False, "error": "Memory note text is required"}, status_code=400)
        ns = proj["namespace"]
        store = proxy.get_memory_store(ns)
        item = store.store_fact(
            ns,
            clean_txt,
            category="project_note",
            trust_level="user_explicit",
            verified_by="user_explicit",
        )
        card = memory_autocapture.format_human_memories([item])[0]
        return JSONResponse(
            {"ok": True, "project_id": project_id, "namespace": ns, "memory": card, "item": item}
        )

    @app.delete("/v1/projects/{project_id}/memories/{item_id}")
    async def projects_memories_delete_endpoint(project_id: str, item_id: str, request: Request):
        denied = _require_memory_auth(request)
        if denied is not None:
            return denied
        pstore = proxy.get_project_store()
        proj = pstore.get_project(project_id)
        if proj is None:
            return JSONResponse({"ok": False, "error": f"Unknown project: {project_id}"}, status_code=404)
        ns = proj["namespace"]
        db_path = memory_store.default_memory_db_path(ns)
        res: dict[str, Any] = {"deleted_count": 0}
        if str(db_path) in proxy._memory_stores or db_path.is_file():
            res = proxy.get_memory_store(ns).forget(ns, item_id=item_id, actor="user_explicit")
        if item_id == str(proj.get("instructions_fact_id") or ""):
            pstore.update_project(project_id, instructions="", instructions_fact_id="")
        return JSONResponse({"ok": True, "project_id": project_id, "item_id": item_id, **res})

    @app.get("/v1/models")
    async def list_models():
        # Exact IALocal metadata contract consumed by `ialocal_client_metadata.py`, OpenCode 2, Pi, and omp!
        if proxy._backend_context_length is None:
            await proxy._probe_splash_ready()
        if proxy.is_hybrid and proxy._fast_backend_context_length is None:
            await proxy._probe_fast_ready()
        ctx_len = proxy.effective_context_length(use_fast=False)
        fast_ctx_len = proxy.effective_context_length(use_fast=True) if proxy.is_hybrid else ctx_len
        max_out = proxy.effective_max_output_tokens()
        modalities = ["text"] if proxy.resolved_engine == "clover" else ["text", "image"]

        def _row(mid: str, desc: str, row_ctx: int | None = None) -> dict[str, Any]:
            c = row_ctx if row_ctx is not None else ctx_len
            return {
                "id": mid,
                "object": "model",
                "owned_by": "apex-swarm",
                "description": desc,
                "state": "ready",
                "loaded": True,
                "active": True,
                "context_length": c,
                "max_output_tokens": min(max_out, max(4096, c // 2)),
                "input_modalities": modalities,
                "reasoning_efforts": ["none", "low", "medium", "high", "xhigh"],
            }

        return {
            "object": "list",
            "data": [
                _row(MODEL_AUTO, "Adaptive Compute-Optimal ApexSwarm (Fast 1L / Tool-Swarm / Deep Sandbox Swarm)", ctx_len),
                _row(MODEL_MAX, "Full Multi-Lane ApexSwarm (20-lane PlanSearch + Sandbox CodeT + Spec Audit)", ctx_len),
                _row(MODEL_FAST, "Direct 1-Lane Speculative Fast Path (for titles, smol, routine reads)", fast_ctx_len),
            ],
        }

    @app.post("/v1/images/generations")
    async def images_generations(request: Request):
        body = await request.json()
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            return JSONResponse({"error": {"message": "prompt is required"}}, status_code=400)
        width = int(body.get("width") or 1024)
        height = int(body.get("height") or 1024)
        size_str = str(body.get("size") or "").strip().lower()
        if "x" in size_str:
            try:
                sw, sh = size_str.split("x", 1)
                width, height = int(sw), int(sh)
            except Exception:
                pass
        steps = int(body.get("steps") or 0)
        seed = body.get("seed")
        rg = web_svg_pipeline._get_shared_ref_gen()
        if rg is None or not getattr(rg, "is_available", lambda: False)():
            return JSONResponse(
                {"error": {"message": "Local image generation server (mflux_server.py) is unavailable"}},
                status_code=503,
            )
        asset = await rg.generate_image(
            prompt,
            width=width,
            height=height,
            steps=steps,
            seed=int(seed) if seed is not None else None,
            release_after=True,
        )
        if asset is None or not getattr(asset, "data_b64", ""):
            return JSONResponse(
                {"error": {"message": "Image generation failed"}},
                status_code=500,
            )
        resp_fmt = str(body.get("response_format") or "b64_json").strip().lower()
        item: dict[str, Any] = {
            "b64_json": asset.data_b64,
            "revised_prompt": asset.prompt,
        }
        if resp_fmt == "url":
            item["url"] = asset.data_url
        return JSONResponse(
            {
                "created": int(time.time()),
                "model": asset.provider,
                "data": [item],
            }
        )

    @app.post("/v1/documents/extract")
    async def extract_document_endpoint(request: Request):
        """Extract clean UTF-8 text from uploaded base64 documents (PDF, DOCX, XLSX, PPTX, ODF, RTF, code/text)."""
        from inkling_lab import document_parser

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "Invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "JSON object required"}, status_code=400)
        filename = str(body.get("filename") or body.get("name") or "documento.txt").strip()
        mime_type = str(body.get("mime_type") or body.get("content_type") or "").strip()
        data_b64 = str(body.get("data_base64") or body.get("content_base64") or body.get("data_url") or "").strip()
        try:
            max_chars = int(body.get("max_chars") or document_parser.DEFAULT_MAX_EXTRACTED_CHARS)
        except Exception:
            max_chars = document_parser.DEFAULT_MAX_EXTRACTED_CHARS
        max_chars = max(1000, min(max_chars, 240_000))
        if not data_b64:
            return JSONResponse({"ok": False, "filename": filename, "error": "Falta contenido del documento (data_base64)."}, status_code=400)
        res = await asyncio.to_thread(
            document_parser.extract_document_base64,
            data_b64,
            filename,
            mime_type=mime_type,
            max_chars=max_chars,
        )
        return JSONResponse(res, status_code=200 if res.get("ok") else 422)

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(request: Request):
        """OpenAI-compatible local STT endpoint backed by lazy-loaded Cohere Transcribe 2 Nano (mlx-audio)."""
        if not proxy.audio_transcriber.status()["available"]:
            return JSONResponse(
                {"error": {"message": "Local STT runtime (.venv-audio / mlx-audio) is not installed on this host.", "type": "service_unavailable"}},
                status_code=503,
            )
        try:
            form = await request.form()
        except Exception as exc:
            return JSONResponse({"error": {"message": f"Invalid multipart form: {exc}", "type": "invalid_request_error"}}, status_code=400)
        up_file = form.get("file")
        if up_file is None or not hasattr(up_file, "read"):
            return JSONResponse({"error": {"message": "Missing multipart 'file' audio upload.", "type": "invalid_request_error"}}, status_code=400)
        audio_bytes = await up_file.read()
        if not audio_bytes:
            return JSONResponse({"error": {"message": "Uploaded audio file is empty.", "type": "invalid_request_error"}}, status_code=400)
        filename = str(getattr(up_file, "filename", None) or "recording.wav")
        req_model = str(form.get("model") or "").strip() or None
        req_lang = str(form.get("language") or "").strip() or None
        resp_fmt = str(form.get("response_format") or "json").strip().lower()
        try:
            res = await proxy.audio_transcriber.transcribe_bytes(
                audio_bytes,
                filename=filename,
                model=req_model,
                language=req_lang,
            )
        except Exception as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "transcription_error"}}, status_code=500)
        if resp_fmt == "text":
            return HTMLResponse(content=str(res.get("text") or ""), media_type="text/plain; charset=utf-8")
        if resp_fmt == "verbose_json":
            return JSONResponse({
                "task": "transcribe",
                "language": res.get("language") or "auto",
                "text": res.get("text") or "",
                "model": res.get("model") or proxy.audio_transcriber.default_model,
                "latency_ms": res.get("latency_ms") or 0.0,
            })
        return JSONResponse({"text": res.get("text") or "", "language": res.get("language") or "auto", "latency_ms": res.get("latency_ms") or 0.0})

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        _hdr_mem_ns = (request.headers.get("X-Apex-Memory-Namespace") or "").strip()
        _hdr_mem_ws = (request.headers.get("X-Apex-Memory-Workspace") or "").strip()
        _hdr_proj_id = (request.headers.get("X-Apex-Project-Id") or str(body.get("apex_project_id") or "")).strip()
        _hdr_sess_id = (request.headers.get("X-Apex-Session-Id") or str(body.get("apex_session_id") or body.get("session_id") or "")).strip()
        _bound_project: dict[str, Any] | None = None
        if _hdr_proj_id:
            try:
                _bound_project = proxy.get_project_store().get_project(_hdr_proj_id)
            except Exception:
                _bound_project = None
            if _bound_project is not None:
                body = {
                    **body,
                    "apex_project_id": _bound_project["id"],
                    "apex_memory_namespace": _bound_project["namespace"],
                }
        elif _hdr_mem_ns and not body.get("apex_memory_namespace"):
            body = {**body, "apex_memory_namespace": _hdr_mem_ns}
        if _bound_project is None and body.get("apex_memory_namespace"):
            try:
                _bound_project = proxy.get_project_store().get_by_namespace(
                    str(body.get("apex_memory_namespace") or "").strip()
                )
            except Exception:
                _bound_project = None
        if _hdr_mem_ws and not body.get("apex_memory_repo_root"):
            body = {**body, "apex_memory_repo_root": _hdr_mem_ws}
        if _hdr_sess_id and not body.get("apex_session_id"):
            body = {**body, "apex_session_id": _hdr_sess_id}

        _mem_resp_headers: dict[str, str] = {}
        _resolved_mem_ns = str(body.get("apex_memory_namespace") or "").strip()
        if _resolved_mem_ns and memory_store.get_memory_mode() == "deterministic":
            try:
                _raw_msgs = body.get("messages") or []
                if _raw_msgs and _raw_msgs[-1].get("role") == "user":
                    _u_cap_txt = _text_of(_raw_msgs[-1].get("content")).strip()
                    if _u_cap_txt:
                        _captured_items = memory_autocapture.apply_autocapture(
                            proxy.get_memory_store(_resolved_mem_ns),
                            _resolved_mem_ns,
                            _u_cap_txt,
                            session_id=_hdr_sess_id,
                        )
                        if _captured_items:
                            _bpid = str((_bound_project or {}).get("id") or "")
                            for _ci in _captured_items:
                                _ci["namespace"] = _resolved_mem_ns
                                _ci["project_id"] = _bpid
                            _cap_hdr = proxy._encode_captured_header(_captured_items)
                            if _cap_hdr:
                                _mem_resp_headers["X-Apex-Memory-Captured"] = _cap_hdr
            except Exception:
                pass
        proxy.stats.total_requests += 1
        stream = bool(body.get("stream", False))
        req_model = str(body.get("model") or MODEL_AUTO)
        req_id = f"chatcmpl-apex-{uuid.uuid4().hex[:14]}"
        created = int(time.time())

        body = _maybe_inject_antiloop_nudge(body)
        _has_active_artifact_code = bool(str(body.get("active_artifact_code") or "").strip())
        if _has_active_artifact_code:
            pre_decision = RouteDecision("apex_deep", 1, "active_artifact_review_edit", "web_app")
        else:
            pre_decision = classify_turn(
                body,
                default_deep_lanes=proxy.default_deep_lanes,
                default_tool_lanes=proxy.default_tool_lanes,
            )
        # Run System-1 Jev router BEFORE English pivot so trivial non-English FAST_DIRECT turns
        # never pay a 5-6s Inkling translation round-trip!
        jev_res = None
        _last_raw_u = _text_of((body.get("messages") or [{}])[-1].get("content")).strip()
        _has_explicit_slash = bool(re.match(r"^/(?:image|imagen|img|svg|web|research)\b", _last_raw_u, re.I))
        if (
            proxy.jev_router
            and proxy.jev_router.enabled
            and not _has_active_artifact_code
            and not _has_explicit_slash
            and not (body.get("tools") or [])
            and req_model != MODEL_FAST
            and pre_decision.reason != "low_effort_passthrough"
            and not web_svg_pipeline.extract_prior_html_artifact_for_edit(
                [m for m in (body.get("messages") or []) if m.get("role") != "system"],
                _last_raw_u,
                pre_decision.problem_kind,
            )
        ):
            jev_intent = await proxy.jev_router.classify_intent(body, await proxy.session())
            if jev_intent in ("image_gen", "web_app", "svg", "research"):
                lanes_i = 1 if jev_intent == "image_gen" else min(proxy.default_deep_lanes, 6 if jev_intent == "svg" else 8)
                pre_decision = RouteDecision("apex_deep", lanes_i, f"jev_intent:{jev_intent}", jev_intent)
            elif jev_intent == "general" and proxy.jev_router.mode != "photon" and pre_decision.problem_kind in ("image_gen", "web_app", "svg", "research"):
                pre_decision = RouteDecision(pre_decision.tier, pre_decision.lanes, "jev_intent:general", "general")

        if (
            not _has_active_artifact_code
            and proxy.jev_router
            and proxy.jev_router.enabled
            and not jev_router.should_skip_jev(body, pre_decision)
        ):
            jev_res = await proxy.jev_router.classify(body, await proxy.session())
            if jev_res is not None:
                proxy.stats.jev_routed += 1
                if jev_res.route == "fast_direct":
                    proxy.stats.jev_fast_direct += 1
                elif jev_res.route == "hybrid_cascade":
                    proxy.stats.jev_hybrid_cascade += 1
                else:
                    proxy.stats.jev_strong_direct += 1
            else:
                proxy.stats.jev_fallbacks += 1

        if jev_res is not None and jev_res.route == "fast_direct":
            pivot_meta = None
            decision = jev_router.apply_jev_override(
                pre_decision,
                jev_res,
                body,
                is_hybrid=proxy.is_hybrid,
                fast_backend_model=proxy.fast_backend_model,
                default_deep_lanes=proxy.default_deep_lanes,
                default_tool_lanes=proxy.default_tool_lanes,
                route_decision_cls=RouteDecision,
            )
        elif pre_decision.problem_kind == "json" or (
            compute_tables.is_compute_tables_enabled()
            and compute_tables.detect_computable_table_request(
                "\n".join(str(m.get("content") or "") for m in (body.get("messages") or []) if m.get("role") == "user")
            ) is not None
        ):
            pivot_meta = None
            decision = pre_decision
            if jev_res is not None:
                decision = jev_router.apply_jev_override(
                    pre_decision,
                    jev_res,
                    body,
                    is_hybrid=proxy.is_hybrid,
                    fast_backend_model=proxy.fast_backend_model,
                    default_deep_lanes=proxy.default_deep_lanes,
                    default_tool_lanes=proxy.default_tool_lanes,
                    route_decision_cls=RouteDecision,
                )
        else:
            body, pivot_meta = await proxy.maybe_pivot_to_english(body)
            decision = classify_turn(
                body,
                default_deep_lanes=proxy.default_deep_lanes,
                default_tool_lanes=proxy.default_tool_lanes,
            )
            if (
                not (body.get("tools") or [])
                and (
                    (
                        pre_decision.reason.startswith("jev_intent:")
                        and pre_decision.problem_kind in ("image_gen", "web_app", "svg", "research")
                    )
                    or (
                        pre_decision.problem_kind in ("image_gen", "research")
                        and decision.problem_kind != pre_decision.problem_kind
                    )
                    or (
                        pre_decision.problem_kind in ("web_app", "svg")
                        and decision.problem_kind == "general"
                    )
                )
            ):
                decision = RouteDecision(
                    "apex_deep",
                    1 if pre_decision.problem_kind == "image_gen" else pre_decision.lanes,
                    f"{pre_decision.reason}_pivoted",
                    pre_decision.problem_kind,
                )
            if (
                pivot_meta
                and pivot_meta.get("kind") in ("web_app", "svg", "python", "js", "json", "patch", "research")
                and not (body.get("tools") or [])
                and decision.tier == "fast"
                and req_model != MODEL_FAST
            ):
                pk = pivot_meta["kind"]
                lanes_pick = min(proxy.default_deep_lanes, 6 if pk == "svg" else 8) if pk in ("web_app", "svg", "research") else proxy.default_deep_lanes
                decision = RouteDecision("apex_deep", lanes_pick, f"pivoted:{pk}", pk)
            if jev_res is not None:
                decision = jev_router.apply_jev_override(
                    decision,
                    jev_res,
                    body,
                    is_hybrid=proxy.is_hybrid,
                    fast_backend_model=proxy.fast_backend_model,
                    default_deep_lanes=proxy.default_deep_lanes,
                    default_tool_lanes=proxy.default_tool_lanes,
                    route_decision_cls=RouteDecision,
                )

        # ---- TIER 0: DIRECT 1-LANE PASSTHROUGH (ZERO LATENCY OVERHEAD!) ----
        if decision.tier == "fast":
            proxy.stats.tier0_fast += 1
            _last_u_txt = _text_of((body.get("messages") or [{}])[-1].get("content")) if body.get("messages") else ""
            _has_tools = bool(body.get("tools") or [])
            _small_fast_blocked = jev_router.is_small_fast_model(proxy.fast_backend_model) and (
                _has_tools
                or (
                    decision.reason == "low_effort_passthrough"
                    and decision.route_mode != "fast_direct"
                    and (decision.problem_kind != "general" or len(_last_u_txt) > 260)
                )
            )
            # Keep Tier-0 tool continuations on the primary Inkling-2-Mini reasoner (~1-3s/turn, 100% Pass@1 IQ)
            # rather than non-thinking fast MoE, with strict schema+edit auto-rescue to tool_swarm below.
            _has_imgs_t0 = _messages_have_images(body.get("messages") or [])
            _vis_fast_t0 = _has_imgs_t0 and proxy._primary_model_is_text_only() and proxy._fast_model_supports_vision()
            use_fast_t0 = bool(
                proxy.is_hybrid
                and not _has_tools
                and (_vis_fast_t0 or (not _has_imgs_t0 and not _small_fast_blocked))
            )
            t0_url = proxy.fast_backend_url if use_fast_t0 else proxy.backend_url
            t0_body = dict(body)
            _tools_list = body.get("tools") or []
            _has_write_t = any(
                any(w in str(((t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t) or {}).get("name", "")).lower() for w in ("write", "edit", "patch", "create", "save"))
                for t in _tools_list if isinstance(t, dict)
            )
            _concise_ov = tool_opt.concise_continuation_overrides(
                decision.reason,
                str(body.get("reasoning_effort") or ""),
                has_write_tools=_has_write_t,
            )
            if _concise_ov:
                t0_body.update(_concise_ov)
            if proxy._backend_context_length is None:
                await proxy._probe_splash_ready()
            if use_fast_t0 and proxy._fast_backend_context_length is None:
                await proxy._probe_fast_ready()
            _t0_z4_block, _ = proxy._build_zone4_memory_block(t0_body, _bound_project)
            if _t0_z4_block:
                t0_body["messages"] = proxy._append_zone4_user_tail(
                    list(t0_body.get("messages") or []), _t0_z4_block
                )
            fwd = proxy._prepare_backend_payload(t0_body, use_fast=use_fast_t0)
            sess = await proxy.session()
            if stream:
                async def _passthrough_sse():
                    rid, conc = proxy._register_inflight(int(fwd.get("thinking_token_budget") or 0))
                    proxy.stats.active_stage = "fast"
                    proxy.stats.active_status = "Respuesta rápida"
                    t_s0 = time.perf_counter()
                    try:
                        async with sess.post(f"{t0_url}/v1/chat/completions", json=fwd) as resp:
                            if resp.status != 200:
                                err = await resp.text()
                                raise RuntimeError(f"Backend HTTP {resp.status}: {err[:300]}")
                            async for raw in resp.content:
                                if b'"timings"' in raw:
                                    for ln in raw.decode("utf-8", errors="ignore").splitlines():
                                        if ln.startswith("data: ") and ln[6:].strip().startswith("{"):
                                            try:
                                                proxy._record_splash_timings(json.loads(ln[6:]), conc_at_start=conc)
                                            except Exception:
                                                pass
                                yield raw
                    except (asyncio.CancelledError, ConnectionResetError, aiohttp.ClientConnectionResetError):
                        return
                    except Exception as exc:
                        err_chunk = {
                            "id": f"chatcmpl-err-{int(time.time()*1000)}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": proxy.backend_model,
                            "choices": [{"index": 0, "delta": {"content": f"\n[Error de conexión con el backend: {exc}]"}, "finish_reason": "stop"}],
                        }
                        yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode("utf-8")
                    finally:
                        proxy._inflight.pop(rid, None)
                        dt_fast = time.perf_counter() - t_s0
                        proxy.stats.total_wall_sec += dt_fast
                        proxy.stats.last_wall_sec = dt_fast
                        if not proxy._inflight:
                            proxy.stats.active_stage = "idle"
                            proxy.stats.active_status = "Listo"

                return StreamingResponse(_passthrough_sse(), media_type="text/event-stream", headers=_mem_resp_headers)

            _t0_timeout = float(os.environ.get("APEX_TIER0_TIMEOUT_SEC", "240") or 240.0)
            try:
                out = await asyncio.wait_for(
                    proxy._backend_chat(fwd, use_fast=use_fast_t0),
                    timeout=_t0_timeout,
                )
            except Exception:
                # Bounded Anti-Stall Orthogonal Sibling Failover (Lab v6.6):
                # If primary Tier-0 stalls or errors, fail over once to the orthogonal local sibling
                # using critic-compacted messages (preserving prefix KV on healthy primary turns).
                from inkling_lab.blackboard import compact_messages_for_critic as _cmc
                fb_body = dict(t0_body)
                if isinstance(fb_body.get("messages"), list):
                    fb_body["messages"] = _cmc(fb_body["messages"], keep_last_reasoning=0)
                if (not use_fast_t0) and proxy.specialist_backend_url and proxy.specialist_backend_model:
                    fb_body["model"] = proxy.specialist_backend_model
                    fb_body["reasoning_effort"] = "none"
                    out = await asyncio.wait_for(proxy._backend_specialist_chat(fb_body), timeout=min(120.0, _t0_timeout))
                elif (not use_fast_t0) and proxy.is_hybrid and proxy.fast_backend_url and proxy.fast_backend_model:
                    fb_fwd = proxy._prepare_backend_payload(fb_body, use_fast=True)
                    out = await asyncio.wait_for(proxy._backend_chat(fb_fwd, use_fast=True), timeout=min(120.0, _t0_timeout))
                else:
                    raise
            if _has_tools:
                _ch0 = (out.get("choices") or [{}])[0]
                _msg0 = _ch0.get("message") or {}
                _fin0 = str(_ch0.get("finish_reason") or "stop")
                _tcs0 = _msg0.get("tool_calls") or []
                _ok0, _errs0, _ = validate_tool_calls(_tcs0, _tools_list, messages=body.get("messages"))
                if _ok0 and _fin0 == "length":
                    _ok0 = False
                if _ok0 and (not _tcs0) and not str(_msg0.get("content") or "").strip():
                    _ok0 = False
                if _ok0 and _tcs0 and use_fast_t0:
                    _eok0, _, _, _, _ired0 = tool_opt.verify_edit_tool_against_messages(
                        _tcs0, body.get("messages") or [], tools_spec=_tools_list, allow_fuzzy_salvage=False
                    )
                    if (not _eok0) or _ired0:
                        _ok0 = False
                if not _ok0:
                    proxy.stats.invalid_tool_calls_rejected += 1
                    _retry_lanes = max(2, min(4, proxy.default_tool_lanes))
                    async def _noop_prog(_m: str) -> None:
                        return None
                    _w_msg, _w_fin, _w_usage = await proxy.run_tool_swarm(
                        body, _retry_lanes, _noop_prog, route_reason="tier0_schema_rescue"
                    )
                    out = {
                        "id": f"chatcmpl-apex-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": req_model,
                        "choices": [{"index": 0, "message": _w_msg, "finish_reason": _w_fin}],
                        "usage": _w_usage,
                        "x_apex": {
                            "tier": "tool_swarm",
                            "lanes": _retry_lanes,
                            "reason": f"tier0_schema_rescue:{decision.reason}",
                        },
                    }
                    return JSONResponse(out, headers=_mem_resp_headers)
            # Reversibility-Aware Pre-Mutation Compliance Audit (Lab v6.5):
            # Fires 1-shot orthogonal critic strictly BEFORE the 1st mutating call on irreversible API/MCP toolsets
            # (never touches reversible code/shell sandboxes, read-only calls, or post-mutation turns).
            _pma_meta: dict[str, Any] | None = None
            if (
                _has_tools
                and api_mutation_audit.is_pre_mutation_audit_enabled()
                and _tcs0
                and api_mutation_audit.is_mutating_api_tool_call(_tcs0, _tools_list)
                and not api_mutation_audit.has_prior_mutating_api_call(body.get("messages") or [], _tools_list)
            ):
                _crit_chat = None
                _crit_model = ""
                if (
                    not use_fast_t0
                    and proxy.is_hybrid
                    and proxy.fast_backend_url
                    and proxy.fast_backend_model
                    and not jev_router.is_small_fast_model(proxy.fast_backend_model)
                ):
                    _crit_chat = lambda pl: proxy._backend_chat(pl, use_fast=True)
                    _crit_model = proxy.fast_backend_model
                elif (
                    proxy.specialist_backend_url
                    and proxy.specialist_backend_model
                    and not (proxy.eco_mode and metal_swap.is_exclusive_swap_enabled())
                ):
                    _crit_chat = lambda pl: proxy._backend_specialist_chat(pl)
                    _crit_model = proxy.specialist_backend_model
                if _crit_chat is not None and _crit_model:
                    async def _regen_t0_with_audit(feedback_block: str) -> dict[str, Any]:
                        rev_body = dict(t0_body)
                        rev_body["messages"] = proxy._append_zone4_user_tail(
                            list(t0_body.get("messages") or []), feedback_block
                        )
                        rev_fwd = proxy._prepare_backend_payload(rev_body, use_fast=use_fast_t0)
                        rev_out = await proxy._backend_chat(rev_fwd, use_fast=use_fast_t0)
                        return ((rev_out.get("choices") or [{}])[0].get("message") or {})

                    _final_msg0, _pma_meta = await api_mutation_audit.run_pre_mutation_audit(
                        messages=body.get("messages") or [],
                        tools_spec=_tools_list,
                        proposed_message=_msg0,
                        critic_chat=_crit_chat,
                        critic_model=_crit_model,
                        regenerate_fn=_regen_t0_with_audit,
                    )
                    if _pma_meta.get("revised"):
                        out["choices"][0]["message"] = _final_msg0
            out["model"] = req_model
            x_meta = {"tier": decision.tier, "lanes": decision.lanes, "reason": decision.reason}
            if decision.route_mode:
                x_meta["route_mode"] = decision.route_mode
            # Reversible Code/Terminal Pre-Submit Verification Gate (Lab v6.6):
            # Fires strictly when a code/shell session tries to close with final prose after mutating work.
            _cpg_meta: dict[str, Any] | None = None
            if (
                _has_tools
                and (not _tcs0)
                and code_presubmit_gate.should_run_code_presubmit_gate(
                    messages=body.get("messages") or [],
                    tools_spec=_tools_list,
                    proposed_message=_msg0,
                )
            ):
                _c1_chat = (
                    (lambda pl: proxy._backend_chat(pl, use_fast=True))
                    if (proxy.is_hybrid and proxy.fast_backend_url and proxy.fast_backend_model and not jev_router.is_small_fast_model(proxy.fast_backend_model))
                    else None
                )
                _c1_model = proxy.fast_backend_model if _c1_chat is not None else ""
                _c2_chat = (
                    (lambda pl: proxy._backend_specialist_chat(pl))
                    if (
                        proxy.specialist_backend_url
                        and proxy.specialist_backend_model
                        and not (proxy.eco_mode and metal_swap.is_exclusive_swap_enabled())
                    )
                    else None
                )
                _c2_model = proxy.specialist_backend_model if _c2_chat is not None else ""

                async def _regen_t0_presubmit(feedback_block: str) -> dict[str, Any]:
                    rev_body = dict(t0_body)
                    rev_body["messages"] = proxy._append_zone4_user_tail(
                        list(t0_body.get("messages") or []), feedback_block
                    )
                    rev_fwd = proxy._prepare_backend_payload(rev_body, use_fast=use_fast_t0)
                    rev_out = await proxy._backend_chat(rev_fwd, use_fast=use_fast_t0)
                    return ((rev_out.get("choices") or [{}])[0].get("message") or {})

                _final_code_msg, _cpg_meta = await code_presubmit_gate.run_code_presubmit_gate(
                    messages=body.get("messages") or [],
                    tools_spec=_tools_list,
                    proposed_message=_msg0,
                    critic1_chat=_c1_chat,
                    critic1_model=_c1_model,
                    critic2_chat=_c2_chat,
                    critic2_model=_c2_model,
                    regenerate_fn=_regen_t0_presubmit,
                )
                if _cpg_meta.get("revised"):
                    out["choices"][0]["message"] = _final_code_msg

            if _pma_meta and _pma_meta.get("ran"):
                x_meta["pre_mutation_audit"] = _pma_meta
            if _cpg_meta and _cpg_meta.get("ran"):
                x_meta["code_presubmit_gate"] = _cpg_meta
            out["x_apex"] = x_meta
            return JSONResponse(out, headers=_mem_resp_headers)

        # ---- TIER 1 (TOOL-SWARM) & TIER 2 (APEX-DEEP) ----
        if decision.tier == "tool_swarm":
            proxy.stats.tier1_tool_swarm += 1
        else:
            proxy.stats.tier2_apex_deep += 1

        async def _exec_tier12(prog_cb):
                raw_wb = body.get("wall_budget_sec")
                if raw_wb is None:
                    raw_wb = os.environ.get("APEX_WALL_BUDGET_SEC", "0")
                try:
                    wb_sec = float(raw_wb or 0)
                except (TypeError, ValueError):
                    wb_sec = 0.0
                coro = (
                    proxy.run_tool_swarm(body, decision.lanes, prog_cb, route_reason=decision.reason)
                    if decision.tier == "tool_swarm"
                    else proxy.run_apex_deep(body, decision, prog_cb)
                )
                if wb_sec <= 0:
                    return await coro
                try:
                    return await asyncio.wait_for(coro, timeout=wb_sec)
                except asyncio.TimeoutError:
                    await prog_cb(f"[ApexSwarm · Wall-Budget Guard] Reached {wb_sec:.0f}s budget -> fast 1-lane fallback!\n")
                    fb_body = dict(body)
                    fb_body["reasoning_effort"] = "low"
                    fb_body["thinking_token_budget"] = 256
                    fb_body["max_tokens"] = min(int(body.get("max_tokens") or 8192), 8192)
                    fb_out = await proxy._backend_chat(fb_body, use_fast=False)
                    fb_ch = (fb_out.get("choices") or [{}])[0]
                    return fb_ch.get("message") or {"role": "assistant", "content": ""}, fb_ch.get("finish_reason") or "stop", fb_out.get("usage") or {}

        if not stream:
            reasoning_log: list[str] = []

            async def _collect_prog(msg: str):
                reasoning_log.append(msg)

            t0 = time.perf_counter()
            msg_out, fin, usage = await _exec_tier12(_collect_prog)
            msg_copy = dict(msg_out)
            ref_assets = msg_copy.pop("x_reference_assets", None)
            playtest_verified = bool(msg_copy.pop("x_playtest_verified", False))
            existing_r = msg_copy.get("reasoning_content") or ""
            msg_copy["reasoning_content"] = "".join(reasoning_log) + ("\n" + existing_r if existing_r else "")
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "message": msg_copy, "finish_reason": fin}],
                    "usage": usage,
                    "x_apex": {
                        "tier": decision.tier,
                        "lanes": decision.lanes,
                        "reason": decision.reason,
                        "problem_kind": decision.problem_kind,
                        **({"route_mode": decision.route_mode} if decision.route_mode else {}),
                        **({"reference_assets": ref_assets} if ref_assets else {}),
                        **({"playtest_verified": True} if playtest_verified else {}),
                        "seconds": round(time.perf_counter() - t0, 2),
                    },
                },
                headers=_mem_resp_headers,
            )

        # Streaming SSE with LIVE wave progress in `delta.reasoning_content` + heartbeat (ZERO timeouts!)
        async def _swarm_sse():
            q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

            async def _emit_prog(msg: str):
                if isinstance(msg, str) and msg.startswith("@@CHAT@@"):
                    await q.put(("chat_chunk", msg[8:]))
                    return
                await q.put(("reasoning", msg))

            async def _runner():
                t0 = time.perf_counter()
                proxy.stats.active_stage = decision.tier
                proxy.stats.active_status = (
                    "Razonando en paralelo" if decision.tier == "tool_swarm" else f"Enjambre activo ({decision.problem_kind})"
                )
                try:
                    await q.put(
                        (
                            "event",
                            {
                                "type": "route",
                                "tier": decision.tier,
                                "lanes": decision.lanes,
                                "kind": decision.problem_kind,
                                "reason": decision.reason,
                                "pivoted": bool(pivot_meta),
                                "lang": (pivot_meta or {}).get("lang"),
                            },
                        )
                    )
                    msg_out, fin, usage = await _exec_tier12(_emit_prog)
                    elapsed = time.perf_counter() - t0
                    proxy.stats.total_wall_sec += elapsed
                    proxy.stats.last_wall_sec = elapsed
                    proxy.stats.last_tier = decision.tier
                    proxy.stats.last_kind = decision.problem_kind
                    proxy.stats.sandbox_verified_count += 1
                    proxy.stats.last_verified_badge = f"✓ Verificado ({decision.problem_kind})"
                    proxy.stats.recent_runs.append(
                        {
                            "id": req_id,
                            "ts": time.time(),
                            "tier": decision.tier,
                            "kind": decision.problem_kind,
                            "lanes": decision.lanes,
                            "seconds": round(elapsed, 2),
                            "tokens": int((usage or {}).get("completion_tokens") or 0),
                            "status": "ok",
                        }
                    )
                    if len(proxy.stats.recent_runs) > 25:
                        del proxy.stats.recent_runs[:-25]
                    _msg_sse = dict(msg_out)
                    _ref_sse = _msg_sse.pop("x_reference_assets", None)
                    _playtest_sse = bool(_msg_sse.pop("x_playtest_verified", False))
                    if _ref_sse:
                        await q.put(("event", {"type": "reference_assets", "reference_assets": _ref_sse}))
                    await q.put(("done", (_msg_sse, fin, usage, elapsed, _playtest_sse)))
                except Exception as exc:
                    await q.put(("err", f"{type(exc).__name__}: {exc}"))
                finally:
                    proxy.stats.active_status = "Listo"
                    proxy.stats.active_stage = "idle"

            task = asyncio.create_task(_runner())
            try:
                # Initial routing banner immediately (<5ms TTFT!)
                init_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "reasoning_content": (
                                    f"[ApexSwarm · {decision.tier} · {decision.lanes} lanes · {decision.reason}]\n"
                                ),
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(init_chunk, ensure_ascii=False)}\n\n"

                t_start = time.perf_counter()
                while True:
                    try:
                        kind, payload = await asyncio.wait_for(q.get(), timeout=8.0)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            break
                        # Keepalive heartbeat inside reasoning_content so OpenCode/Pi never drops the stream
                        hb = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "reasoning_content": f"[ApexSwarm · deliberating... {time.perf_counter()-t_start:.0f}s]\n"
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(hb, ensure_ascii=False)}\n\n"
                        continue

                    if kind == "event":
                        ev_ch = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                            "x_apex_event": payload,
                        }
                        yield f"data: {json.dumps(ev_ch, ensure_ascii=False)}\n\n"
                    elif kind == "reasoning":
                        if "Fast-Hit" in str(payload):
                            proxy.stats.cascade_fast_hits += 1
                            proxy.stats.active_status = "⚡ Cierre rápido (Fast-Hit)"
                        elif "Stage B" in str(payload):
                            proxy.stats.active_status = "🔬 Profundizando (Stage B)"
                        elif "syntax gate" in str(payload) or "rubric judge" in str(payload):
                            proxy.stats.active_status = "✓ Validando y eligiendo ganador"
                        ch = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": payload}, "finish_reason": None}],
                            "x_apex_event": {"type": "progress", "message": str(payload).strip()},
                        }
                        yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"
                    elif kind == "chat_chunk":
                        ch = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"
                    elif kind == "err":
                        err_ch = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": f"[ApexSwarm error: {payload}]"}, "finish_reason": "stop"}],
                        }
                        yield f"data: {json.dumps(err_ch, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
                    elif kind == "done":
                        msg_out, fin, usage, elapsed, playtest_verified = payload
                        content = msg_out.get("content") or ""
                        if content:
                            step = 256
                            for i0 in range(0, len(content), step):
                                ch = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req_model,
                                    "choices": [
                                        {"index": 0, "delta": {"content": content[i0 : i0 + step]}, "finish_reason": None}
                                    ],
                                }
                                yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"

                        tcs = msg_out.get("tool_calls") or []
                        if tcs:
                            indexed = [
                                {
                                    "index": idx,
                                    "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                                    "type": tc.get("type") or "function",
                                    "function": tc.get("function") or {},
                                }
                                for idx, tc in enumerate(tcs)
                            ]
                            tc_ch = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req_model,
                                "choices": [{"index": 0, "delta": {"tool_calls": indexed}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(tc_ch, ensure_ascii=False)}\n\n"

                        final_ch = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
                            "usage": usage,
                            "x_apex": {
                                "tier": decision.tier,
                                "lanes": decision.lanes,
                                "reason": decision.reason,
                                "problem_kind": decision.problem_kind,
                                **({"route_mode": decision.route_mode} if decision.route_mode else {}),
                                **({"playtest_verified": True} if playtest_verified else {}),
                                "seconds": round(elapsed, 2),
                            },
                        }
                        yield f"data: {json.dumps(final_ch, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(_swarm_sse(), media_type="text/event-stream", headers=_mem_resp_headers)

    return app


def main():
    p = argparse.ArgumentParser(description="ApexSwarm OpenAI-Compatible Proxy Server for OpenCode / Pi / omp")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18940)
    p.add_argument("--backend-url", default="http://127.0.0.1:18888", help="Upstream inference backend URL")
    p.add_argument("--backend-model", default="thinkingmachines/Inkling-2-Mini", help="Upstream model ID")
    p.add_argument(
        "--backend-engine",
        choices=["auto", "splash", "mlx", "clover", "hybrid", "strata", "llamacpp", "tensorfold"],
        default="auto",
        help="Backend engine telemetry driver (auto, splash, tensorfold, clover, hybrid, strata, llamacpp, or mlx)",
    )
    p.add_argument("--fast-backend-url", default="", help="Optional fast draft backend URL for hybrid Dual-Brain mode (e.g. Clover on :18938)")
    p.add_argument("--fast-backend-model", default="", help="Optional fast draft model ID for hybrid Dual-Brain mode (e.g. clover-35b-a3b, qwen35-4b, qwen3.6-35b-a3b)")
    p.add_argument("--specialist-backend-url", default="", help="Optional cross-family specialist backend URL (e.g. Qwen3.8-27B Q4/G64 on :18962)")
    p.add_argument("--accent-backend-url", default="", help="Optional 3rd accent/architect backend URL")
    p.add_argument("--accent-backend-model", default="", help="Optional 3rd accent/architect model ID")
    p.add_argument("--specialist-backend-model", default="", help="Optional cross-family specialist model ID (e.g. qwen38-27b-q4g64-dflash2)")
    p.add_argument("--jev-router-url", default="", help="Optional System-1 Jev router URL (SemIf /score_shared, e.g. http://127.0.0.1:8099)")
    p.add_argument("--jev-policy", choices=list(jev_router.VALID_POLICIES), default="", help="Jev router confidence policy (conservative, balanced, aggressive)")
    p.add_argument("--jev-mode", choices=list(jev_router.VALID_MODES), default="", help="Jev router protocol mode (auto, openai_1tok, semif, decisions)")
    p.add_argument("--jev-model", default="", help="Optional Jev router model ID override")
    p.add_argument("--deep-lanes", type=int, default=12, help="Parallel lanes for Tier 2 Apex-Deep")
    p.add_argument("--tool-lanes", type=int, default=6, help="Parallel lanes for Tier 1 Tool-Swarm")
    p.add_argument("--eco-mode", action="store_true", help="Enable thermal-friendly Eco mode (4L cap + aggressive cascade)")
    args = p.parse_args()

    eco_flag = bool(args.eco_mode or os.environ.get("APEX_ECO_MODE", "").strip().lower() in ("1", "true", "yes"))
    spec_url = args.specialist_backend_url or os.environ.get("APEX_SPECIALIST_BACKEND_URL", "").strip() or None
    spec_model = args.specialist_backend_model or os.environ.get("APEX_SPECIALIST_BACKEND_MODEL", "").strip() or None
    acc_url = args.accent_backend_url or os.environ.get("APEX_ACCENT_BACKEND_URL", "").strip() or None
    acc_model = args.accent_backend_model or os.environ.get("APEX_ACCENT_BACKEND_MODEL", "").strip() or None
    proxy = ApexSwarmProxy(
        args.backend_url,
        args.backend_model,
        default_deep_lanes=args.deep_lanes,
        default_tool_lanes=args.tool_lanes,
        backend_engine=args.backend_engine,
        eco_mode=eco_flag,
        fast_backend_url=args.fast_backend_url or None,
        fast_backend_model=args.fast_backend_model or None,
        specialist_backend_url=spec_url,
        specialist_backend_model=spec_model,
        accent_backend_url=acc_url,
        accent_backend_model=acc_model,
        jev_router_url=(args.jev_router_url or os.environ.get("APEX_JEV_ROUTER_URL", "").strip() or None),
        jev_policy=(args.jev_policy or os.environ.get("APEX_JEV_POLICY", "").strip() or "balanced"),
        jev_mode=(args.jev_mode or os.environ.get("APEX_JEV_MODE", "").strip() or "auto"),
    )
    fast_tag = f" + fast={args.fast_backend_url} ({args.fast_backend_model})" if (args.fast_backend_url and args.fast_backend_model) else ""
    spec_tag = f" + specialist={spec_url} ({spec_model})" if (spec_url and spec_model) else ""
    jev_tag = f" + jev={proxy.jev_router_url} ({proxy.jev_router.mode}/{proxy.jev_policy})" if (proxy.jev_router and proxy.jev_router.enabled) else ""
    print(
        f"[apex_server] Listening on http://{args.host}:{args.port}/v1 | engine={args.backend_engine} | backend={args.backend_url} "
        f"({args.backend_model}){fast_tag}{spec_tag}{jev_tag} | models=[{MODEL_AUTO}, {MODEL_MAX}, {MODEL_FAST}] "
        f"| deep_lanes={args.deep_lanes} tool_lanes={args.tool_lanes}",
        flush=True,
    )
    uvicorn.run(create_app(proxy), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
