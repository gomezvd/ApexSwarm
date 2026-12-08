#!/usr/bin/env python3
"""Real-World Daily Engineering & Product Suite for ApexSwarm (100.0 pts deterministic).

Measures actual day-to-day harness & studio work alongside v3.1-extreme:
  R1_webapp_orbital_sim (30 pts) : Interactive HTML5/CSS/Canvas 2D physics simulator (AST + 35-frame runtime smoke + UI controls)
  R2_tool_bugfix        (30 pts) : Multi-turn OpenCode/Pi tool_calls session fixing an async TTL-LRU bug (schema + AST + 3 unit checks)
  R3_arch_synthesis_es  (25 pts) : Spanish systems architecture + quantitative trade-offs (completeness + table + lexical richness)
  R4_fast_dev_turn      (15 pts) : Instant System-1 developer CLI query (accuracy + sub-second/fast wall latency)
"""
from __future__ import annotations

import os

import argparse
import ast
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from inkling_lab.routing import validate_web_artifact  # noqa: E402


BUGGY_TTL_CACHE = """\
import time

class TTLCache:
    def __init__(self, maxsize: int = 128, ttl: float = 10.0, clock=time.monotonic):
        self.maxsize = maxsize
        self.ttl = ttl
        self.clock = clock
        self._store: dict[object, tuple[object, float]] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: object, default=None):
        item = self._store.get(key)
        if item is None:
            self.misses += 1
            return default
        val, exp = item
        if self.clock() > exp:
            self.misses += 1
            return default
        self.hits += 1
        return val

    def set(self, key: object, value: object, ttl: float | None = None) -> None:
        now = self.clock()
        eff_ttl = ttl or self.ttl
        if key not in self._store and len(self._store) >= self.maxsize:
            oldest_k = next(iter(self._store))
            del self._store[oldest_k]
        self._store[key] = (value, now + eff_ttl)
"""


def call_chat(endpoint: str, payload: dict[str, Any], timeout: int = 420) -> tuple[dict[str, Any], float]:
    timeout = max(timeout, int(os.environ.get("APEX_RW_MIN_TIMEOUT") or 0))
    url = endpoint.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.perf_counter() - t0


def eval_r1_webapp(endpoint: str, model: str) -> dict[str, Any]:
    prompt = (
        "Construye en un único archivo HTML5 autocontenido un simulador interactivo 2D de Gravedad Orbital "
        "con <canvas>, botón Play/Pausa, selector de presets (Sistema Solar Interior, Binaria Caótica, Anillo), "
        "slider de velocidad temporal, toggle de estelas orbitales, clic en el canvas para añadir planetas y "
        "HUD en tiempo real con número de cuerpos, FPS y energía total."
    )
    data, dt = call_chat(
        endpoint,
        {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16384},
        timeout=480,
    )
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    txt = str(msg.get("content") or "")
    m = re.search(r"```(?:html)?\s*\n([\s\S]*?)```", txt, re.I)
    html = (m.group(1) if m else txt).strip()
    pts = 0.0
    notes: list[str] = []
    if "<!doctype html" in html.lower() and "</html>" in html.lower():
        pts += 5.0
        notes.append("complete_html")
    ok_web, errs, bonus = validate_web_artifact(html, "orbital.html")
    if ok_web:
        pts += 18.0
        notes.append(f"smoke_ok(bonus={bonus:.1f})")
    else:
        notes.append(f"web_errs={errs[:2]}")
        if "<canvas" in html.lower() and "<script" in html.lower():
            pts += 6.0
    n_ctrl = len(re.findall(r"<(?:button|input|select)\b", html, re.I))
    has_canvas = "<canvas" in html.lower()
    if has_canvas and n_ctrl >= 4:
        pts += 7.0
        notes.append(f"controls={n_ctrl}")
    elif has_canvas and n_ctrl >= 2:
        pts += 4.0
        notes.append(f"controls={n_ctrl}")
    toks = int((data.get("usage") or {}).get("completion_tokens") or max(1, len(txt) // 4))
    return {
        "id": "R1_webapp_orbital_sim",
        "pts": round(pts, 2),
        "max": 30.0,
        "sec": round(dt, 2),
        "toks": toks,
        "notes": ", ".join(notes),
    }


def eval_r2_tool_bugfix(endpoint: str, model: str) -> dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Replace exact text in a source file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
    ]
    messages = [
        {"role": "system", "content": "You are an autonomous software engineering agent. Fix all bugs in ttl_cache.py via edit_file."},
        {
            "role": "user",
            "content": (
                "pytest failed on ttl_cache.py:\n"
                "1) ttl=0.0 should expire immediately at clock() >= exp instead of treating ttl=0.0 as falsy default self.ttl!\n"
                "2) expired entries stay in self._store during get() and cause false evictions of live keys when maxsize is reached!\n"
                "3) updating an existing key in set() should refresh its insertion/LRU order so it is not evicted next!\n"
                "Please apply the exact fix to ttl_cache.py now."
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "ttl_cache.py"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": BUGGY_TTL_CACHE},
    ]
    data, dt = call_chat(endpoint, {"model": model, "messages": messages, "tools": tools, "max_tokens": 4096}, timeout=240)
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    tcalls = msg.get("tool_calls") or []
    pts = 0.0
    notes: list[str] = []
    if tcalls and isinstance(tcalls, list):
        pts += 8.0
        tc0 = tcalls[0].get("function") or {}
        fn_name = tc0.get("name")
        try:
            args = json.loads(tc0.get("arguments") or "{}")
        except Exception:
            args = {}
        old_t = str(args.get("old_text") or "")
        new_t = str(args.get("new_text") or "")
        if fn_name == "edit_file" and args.get("path") == "ttl_cache.py" and old_t and new_t and old_t in BUGGY_TTL_CACHE:
            pts += 7.0
            notes.append("schema+match_ok")
            patched = BUGGY_TTL_CACHE.replace(old_t, new_t, 1)
            try:
                ast.parse(patched)
                _harness = (
                    "import json, sys\n"
                    "code = sys.stdin.read()\n"
                    "ns = {}\n"
                    "exec(compile(code, '<ttl_cache>', 'exec'), ns)\n"
                    "cls = ns['TTLCache']\n"
                    "now = [100.0]\n"
                    "c = cls(maxsize=2, ttl=10.0, clock=lambda: now[0])\n"
                    "c.set('a', 1, ttl=0.0)\n"
                    "ok1 = c.get('a') is None\n"
                    "c2 = cls(maxsize=2, ttl=5.0, clock=lambda: now[0])\n"
                    "c2.set('x', 10)\n"
                    "c2.set('y', 20, ttl=1.0)\n"
                    "now[0] = 102.0\n"
                    "_ = c2.get('y')\n"
                    "c2.set('z', 30)\n"
                    "ok2 = (c2.get('x') == 10 and c2.get('z') == 30)\n"
                    "c3 = cls(maxsize=2, ttl=50.0, clock=lambda: now[0])\n"
                    "c3.set('k1', 1)\n"
                    "c3.set('k2', 2)\n"
                    "c3.set('k1', 11)\n"
                    "c3.set('k3', 3)\n"
                    "ok3 = (c3.get('k1') == 11 and c3.get('k2') is None and c3.get('k3') == 3)\n"
                    "print(json.dumps({'passed': int(ok1) + int(ok2) + int(ok3)}))\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", _harness],
                    input=patched,
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                )
                if proc.returncode != 0:
                    notes.append(f"exec_err=Exit({proc.returncode})")
                else:
                    res_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                    passed_n = int(json.loads(res_lines[-1])["passed"]) if res_lines else 0
                    pts += 5.0 * passed_n
                    notes.append(f"unit={passed_n}/3")
            except subprocess.TimeoutExpired:
                notes.append("exec_err=TimeoutExpired")
            except Exception as exc:
                notes.append(f"exec_err={type(exc).__name__}")
        else:
            notes.append(f"fn={fn_name},in_src={old_t in BUGGY_TTL_CACHE if old_t else False}")
    else:
        notes.append("no_tool_calls")
    toks = int((data.get("usage") or {}).get("completion_tokens") or 120)
    return {"id": "R2_tool_bugfix", "pts": round(pts, 2), "max": 30.0, "sec": round(dt, 2), "toks": toks, "notes": ", ".join(notes)}


def eval_r3_arch_es(endpoint: str, model: str) -> dict[str, Any]:
    prompt = (
        "Diseña la arquitectura técnica de un motor local de indexación híbrida (BM25 léxico + vectores cuantizados) "
        "para un IDE sobre Apple Silicon con 200.000 archivos de código sin bloquear la UI. Incluye: "
        "1) presupuesto numérico exacto de RAM y disco en MB/GB, 2) invalidación incremental mediante árbol de Merkle/watcher, "
        "3) pipeline de consulta híbrida con latencias objetivo en ms por etapa, y 4) tabla Markdown comparativa de trade-offs."
    )
    data, dt = call_chat(endpoint, {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 6144}, timeout=300)
    txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    low = txt.lower()
    pts = 0.0
    checks = [
        bool(re.search(r"\b\d+(?:[.,]\d+)?\s*(?:mb|gb|mib|gib)\b", low)),
        "merkle" in low,
        "bm25" in low,
        bool(re.search(r"\b\d+(?:[.,]\d+)?\s*ms\b", low)),
        ("|" in txt and "---" in txt),
    ]
    pts += 3.0 * sum(checks)
    words = re.findall(r"[a-záéíóúüñ]{4,}", low)
    ttr = len(set(words)) / max(1, len(words[:400]))
    es_markers = sum(w in low for w in ("arquitectura", "latencia", "memoria", "índice", "consulta", "archivos"))
    if len(txt) >= 1200 and es_markers >= 4:
        pts += 6.0
    if ttr >= 0.42:
        pts += 4.0
    elif ttr >= 0.34:
        pts += 2.5
    toks = int((data.get("usage") or {}).get("completion_tokens") or max(1, len(txt) // 4))
    return {
        "id": "R3_arch_synthesis_es",
        "pts": round(pts, 2),
        "max": 25.0,
        "sec": round(dt, 2),
        "toks": toks,
        "notes": f"checks={sum(checks)}/5, ttr={ttr:.2f}, chars={len(txt)}",
    }


def eval_r4_fast_turn(endpoint: str, model: str) -> dict[str, Any]:
    prompt = "¿Con qué comando exacto de git deshago el último commit local conservando los cambios en staging?"
    data, dt = call_chat(endpoint, {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 512}, timeout=60)
    txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    pts = 0.0
    if re.search(r"git\s+reset\s+--soft\s+HEAD(?:~1|\^)", txt):
        pts += 10.0
    if dt <= 2.5:
        pts += 5.0
    elif dt <= 6.0:
        pts += 3.5
    elif dt <= 12.0:
        pts += 2.0
    toks = int((data.get("usage") or {}).get("completion_tokens") or max(1, len(txt) // 4))
    return {"id": "R4_fast_dev_turn", "pts": round(pts, 2), "max": 15.0, "sec": round(dt, 2), "toks": toks, "notes": f"dt={dt:.2f}s"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:18940/v1")
    ap.add_argument("--model", default="apex-swarm-auto")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "output" / "real_work_128gb_eval"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== [REAL-WORK SUITE] {args.label} ({args.endpoint}) ===", flush=True)
    t_all = time.perf_counter()
    results = []
    for fn in (eval_r4_fast_turn, eval_r2_tool_bugfix, eval_r3_arch_es, eval_r1_webapp):
        r = fn(args.endpoint, args.model)
        results.append(r)
        print(f"  {r['id']:<24} -> {r['pts']:5.1f}/{r['max']:4.1f} pts | {r['sec']:6.2f}s | {r['notes']}", flush=True)
    tot_pts = round(sum(r["pts"] for r in results), 2)
    tot_sec = round(time.perf_counter() - t_all, 2)
    print(f"==> TOTAL REAL-WORK SCORE: {tot_pts:.1f} / 100.0 in {tot_sec:.1f}s\n", flush=True)

    cat_file = out_dir / "real_work_catalog.json"
    entries = json.loads(cat_file.read_text(encoding="utf-8")) if cat_file.is_file() else []
    entries = [e for e in entries if e.get("label") != args.label]
    entries.append(
        {
            "label": args.label,
            "score": tot_pts,
            "total_sec": tot_sec,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tasks": results,
        }
    )
    entries.sort(key=lambda x: (-x["score"], x["total_sec"]))
    cat_file.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Ranking de Trabajo Real — ApexSwarm 128 GB (`Real-Work v1`)\n",
        "| # | Configuración | Score Real (0-100) | R1 WebApp (30) | R2 Tool-Fix (30) | R3 Arq-ES (25) | R4 Fast-Git (15) | Tiempo Total |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, e in enumerate(entries, 1):
        tm = {t["id"]: t for t in e["tasks"]}
        md.append(
            f"| {i} | **{e['label']}** | **{e['score']:.1f}** | "
            f"{tm['R1_webapp_orbital_sim']['pts']:.1f} ({tm['R1_webapp_orbital_sim']['sec']:.0f}s) | "
            f"{tm['R2_tool_bugfix']['pts']:.1f} ({tm['R2_tool_bugfix']['sec']:.1f}s) | "
            f"{tm['R3_arch_synthesis_es']['pts']:.1f} ({tm['R3_arch_synthesis_es']['sec']:.0f}s) | "
            f"{tm['R4_fast_dev_turn']['pts']:.1f} ({tm['R4_fast_dev_turn']['sec']:.2f}s) | "
            f"{e['total_sec']:.1f}s |"
        )
    (out_dir / "leaderboard_real_work.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
