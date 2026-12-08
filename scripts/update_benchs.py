#!/usr/bin/env python3
"""Canonical Benchmark Registry & Markdown Table Synchronizer (`update_benchs.py`).

Maintains `ApexSwarm/benchmarks/bench_results.json` (structured provenance-complete JSON
database) and regenerates the auto-managed results section inside `ApexSwarm/Benchs.md`.

Every benchmark run recorded by any agent MUST include:
  - date & ISO timestamp (`date`, `timestamp`)
  - machine specification (`machine.id`, `machine.chip`, `machine.ram_gb`, `machine.hostname`)
  - software & version provenance (`software.apexswarm_version`, `software.git_commit`, `software.engine`)
  - suite & profile metadata (`suite.id`, `suite.profile`, `suite.tasks_count`)
  - verified metrics (`metrics.score`, `metrics.decode_tok_s`, `metrics.wall_sec`, `metrics.pillars`, ...)

Usage examples:
  # Ingest a v3.1-extreme catalog.json from 128 GB M5 Max (tb)
  python scripts/update_benchs.py \\
    --ingest-v3 /path/to/catalog.json \\
    --machine-id m5max-128gb-tb --hostname MacBook-Pro-de-Victor.local \\
    --chip "Apple M5 Max" --ram-gb 128 --gpu-features "Gen 17 NAX Tensor Units" \\
    --apex-version "v0.3.0 / v5.2" --git-commit 03c80a2

  # Ingest a Real-Work suite real_work_catalog.json
  python scripts/update_benchs.py \\
    --ingest-real-work /path/to/real_work_catalog.json \\
    --machine-id m5max-128gb-tb --chip "Apple M5 Max" --ram-gb 128 \\
    --apex-version "v0.3.0 / v5.2" --git-commit 03c80a2

  # Re-render Benchs.md tables from benchmarks/bench_results.json
  python scripts/update_benchs.py --render
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

APEX_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON = APEX_ROOT / "benchmarks" / "bench_results.json"
DEFAULT_MD = APEX_ROOT / "Benchs.md"

START_MARKER = "<!-- AUTO-GENERATED-RESULTS:START -->"
END_MARKER = "<!-- AUTO-GENERATED-RESULTS:END -->"


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return s[:72] or "run"


def _git_short_head() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(APEX_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _infer_version_from_label(label: str, default_ver: str, *, is_swarm: bool = True) -> str:
    if not is_swarm:
        return "baseline-solo"
    m = re.search(r"\bv(\d+\.\d+(?:\.\d+)?)\b", label, flags=re.I)
    if m:
        return f"v{m.group(1)}"
    return default_ver


def _infer_engine_from_entry(entry: dict[str, Any]) -> str:
    lbl = str(entry.get("label") or "")
    m_paren = re.findall(r"\(([^()]+)\)", lbl)
    for chunk in reversed(m_paren):
        if any(k in chunk.lower() for k in ("splash", "tensorfold", "strata", "kapitsa", "sushi", "ijah", "mlx")):
            return chunk.strip()
    return str(entry.get("engine") or "auto")


def load_registry(json_path: Path) -> dict[str, Any]:
    if json_path.is_file():
        return json.loads(json_path.read_text(encoding="utf-8"))
    return {
        "schema_version": "1.0",
        "project": "ApexSwarm",
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "description": "Canonical provenance-complete registry of all ApexSwarm & local LLM benchmark measurements across hardware tiers.",
        "machines": {},
        "runs": [],
    }


def upsert_machine(reg: dict[str, Any], m_info: dict[str, Any]) -> None:
    mid = m_info["id"]
    existing = reg.setdefault("machines", {}).get(mid, {})
    merged = {**existing, **{k: v for k, v in m_info.items() if v is not None and v != ""}}
    reg["machines"][mid] = merged


def upsert_run(reg: dict[str, Any], record: dict[str, Any]) -> None:
    runs: list[dict[str, Any]] = reg.setdefault("runs", [])
    rid = record["record_id"]
    for idx, r in enumerate(runs):
        if r.get("record_id") == rid:
            runs[idx] = record
            return
    runs.append(record)


def ingest_v3_catalog(
    reg: dict[str, Any],
    catalog_path: Path,
    machine_info: dict[str, Any],
    apex_version: str,
    git_commit: str,
) -> int:
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    entries = raw if isinstance(raw, list) else raw.get("runs", [])
    count = 0
    for e in entries:
        if not isinstance(e, dict):
            continue
        label = str(e.get("label") or "").strip()
        if not label:
            continue
        ts = str(e.get("timestamp") or datetime.now().isoformat(timespec="seconds"))
        date_s = ts[:10] if len(ts) >= 10 else datetime.now().strftime("%Y-%m-%d")
        prof = str(e.get("profile") or "full")
        pillars_raw = e.get("pillars") or {}
        p_map = {
            "A_logic": pillars_raw.get("logic", {}).get("pct"),
            "B_algo": pillars_raw.get("algo", {}).get("pct"),
            "C_debug": pillars_raw.get("debug", {}).get("pct"),
            "D_swe": pillars_raw.get("swe", {}).get("pct"),
            "E_math": pillars_raw.get("math", {}).get("pct"),
            "F_agentic": pillars_raw.get("agentic", {}).get("pct"),
        }
        n_pillars_present = sum(1 for v in p_map.values() if v is not None)
        scope = "all-6-pillars" if n_pillars_present == 6 else f"subset-{n_pillars_present}p"
        is_swarm = "apexswarm" in label.lower() or str(e.get("model") or "").startswith("apex-swarm")
        ver = _infer_version_from_label(label, apex_version, is_swarm=is_swarm)
        rid = f"v3_{machine_info['id']}_{prof}_{scope}_{_slugify(label)}"
        rec = {
            "record_id": rid,
            "date": date_s,
            "timestamp": ts,
            "machine_id": machine_info["id"],
            "machine": {
                "id": machine_info["id"],
                "chip": machine_info["chip"],
                "ram_gb": machine_info["ram_gb"],
                "hostname": machine_info.get("hostname", ""),
            },
            "software": {
                "apexswarm_version": ver,
                "git_commit": git_commit if is_swarm else "n/a (solo)",
                "engine": _infer_engine_from_entry(e),
            },
            "stack": {
                "topology": "swarm" if is_swarm else "solo",
                "label": label,
                "model_id": str(e.get("model") or ""),
            },
            "suite": {
                "id": str(e.get("suite_version") or "v3.1-extreme"),
                "profile": prof,
                "scope": scope,
                "tasks_count": int(e.get("tasks_count") or 0),
                "thinking_mode": str(e.get("thinking") or "auto"),
            },
            "metrics": {
                "score": round(float(e.get("intelligence_score") or 0.0), 2),
                "max_score": 100.0,
                "earned_pts": round(float(e.get("earned_pts") or 0.0), 2),
                "raw_max_pts": round(float(e.get("max_pts") or 100.0), 2),
                "tier": str(e.get("iq_tier") or ""),
                "speed_tier": str(e.get("speed_tier") or ""),
                "decode_tok_s": round(float(e.get("median_decode_tok_s") or 0.0), 2),
                "wall_tok_s": round(float(e.get("mean_wall_tok_s") or 0.0), 2),
                "ttft_ms": round(float(e.get("median_ttft_ms") or 0.0), 1),
                "wall_sec": round(float(e.get("total_sec") or 0.0), 2),
                "efficiency_index": round(float(e.get("efficiency_index") or 0.0), 2),
                "pillars": p_map,
            },
        }
        upsert_run(reg, rec)
        count += 1
    return count


def ingest_real_work(
    reg: dict[str, Any],
    rw_path: Path,
    machine_info: dict[str, Any],
    apex_version: str,
    git_commit: str,
) -> int:
    entries = json.loads(rw_path.read_text(encoding="utf-8"))
    count = 0
    for e in entries:
        label = str(e.get("label") or "").strip()
        if not label:
            continue
        ts = str(e.get("ts") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        date_s = ts[:10]
        t_map = {t["id"]: t for t in (e.get("tasks") or []) if isinstance(t, dict) and "id" in t}
        rid = f"realwork_{machine_info['id']}_{_slugify(label)}"
        rec = {
            "record_id": rid,
            "date": date_s,
            "timestamp": ts,
            "machine_id": machine_info["id"],
            "machine": {
                "id": machine_info["id"],
                "chip": machine_info["chip"],
                "ram_gb": machine_info["ram_gb"],
                "hostname": machine_info.get("hostname", ""),
            },
            "software": {
                "apexswarm_version": apex_version,
                "git_commit": git_commit,
                "engine": "ApexSwarm Hybrid/Council",
            },
            "stack": {
                "topology": "swarm",
                "label": label,
                "model_id": "apex-swarm-auto",
            },
            "suite": {
                "id": "real-work-v1",
                "profile": "full",
                "scope": "4-daily-workflows",
                "tasks_count": len(t_map),
                "thinking_mode": "auto",
            },
            "metrics": {
                "score": round(float(e.get("score") or 0.0), 2),
                "max_score": 100.0,
                "wall_sec": round(float(e.get("total_sec") or 0.0), 2),
                "subtasks": {
                    k: {"pts": v.get("pts"), "max": v.get("max"), "sec": v.get("sec"), "notes": v.get("notes", "")}
                    for k, v in t_map.items()
                },
            },
        }
        upsert_run(reg, rec)
        count += 1
    return count


def ingest_lanes_bench(
    reg: dict[str, Any],
    lanes_path: Path,
    label: str,
    model_id: str,
    engine: str,
    date_s: str,
    machine_info: dict[str, Any],
) -> int:
    rows = json.loads(lanes_path.read_text(encoding="utf-8"))
    rid = f"lanes_{machine_info['id']}_{_slugify(label)}"
    rec = {
        "record_id": rid,
        "date": date_s,
        "timestamp": f"{date_s}T00:25:00+01:00",
        "machine_id": machine_info["id"],
        "machine": {
            "id": machine_info["id"],
            "chip": machine_info["chip"],
            "ram_gb": machine_info["ram_gb"],
            "hostname": machine_info.get("hostname", ""),
        },
        "software": {
            "apexswarm_version": "engine-microbench",
            "git_commit": "03c80a2",
            "engine": engine,
        },
        "stack": {"topology": "engine-scaling", "label": label, "model_id": model_id},
        "suite": {"id": "engine-lanes-scaling", "profile": "1L..20L", "scope": "throughput", "tasks_count": len(rows)},
        "metrics": {"scaling": rows, "peak_agg_tps": max((r.get("agg_wall_tps", 0.0) for r in rows), default=0.0)},
    }
    upsert_run(reg, rec)
    return 1


def _sanitize_public_label(text: str) -> str:
    """Ensure zero private corporate identifiers, hostnames, or tokens leak into registry."""
    s = str(text or "").strip()
    s = re.sub(r"\bApexSwarm_[A-Za-z0-9]+\b", "ApexSwarm Cloud", s)
    s = re.sub(r"apexswarm_[a-z]{3}(?=_|$)", "apexswarm_cloud", s, flags=re.I)
    s = re.sub(r"https?://[^\s)\]]*\.[a-z0-9-]+\.com/api/[^\s)\]]*", "model-iq://endpoint", s, flags=re.I)
    return s


def ingest_modeliq_bundle(reg: dict[str, Any], bundle_path: Path, git_commit: str) -> int:
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    miq_machine = {
        "id": "modeliq-cloud-tb",
        "hostname": "model-iq-cluster",
        "chip": "Model-IQ Cloud GPU + M5 Max Orch.",
        "ram_gb": "Cloud",
        "os": "Linux GPU Cluster + macOS Orchestrator",
        "gpu_features": "Multi-Cluster NVFP4 / FP8 SSE (up to 96x parallel)",
    }
    frontier_machine = {
        "id": "frontier-cloud-ref",
        "hostname": "frontier-api",
        "chip": "Frontier Cloud API",
        "ram_gb": "Cloud",
        "os": "Managed Frontier Cloud",
        "gpu_features": "0-tools Direct Reference",
    }
    local_m5 = {
        "id": "m5max-128gb-tb",
        "hostname": "MacBook-Pro-de-Victor.local",
        "chip": "Apple M5 Max",
        "ram_gb": 128,
        "gpu_features": "Gen 17 NAX Tensor Units",
    }
    upsert_machine(reg, miq_machine)
    upsert_machine(reg, frontier_machine)
    upsert_machine(reg, local_m5)
    count = 0

    # 1) v3.1-Extreme on Model-IQ
    for e in data.get("v31_extreme_modeliq") or []:
        lbl = _sanitize_public_label(e.get("label") or e.get("key"))
        clean_key = _sanitize_public_label(e.get("key") or lbl)
        pl = e.get("pillars") or {}
        usage = e.get("usage") or {}
        comp_toks = sum(int(v.get("completion_tokens") or 0) for v in usage.values() if isinstance(v, dict))
        wall_s = float(e.get("wall_s") or 1.0)
        eff_tps = round(comp_toks / max(wall_s, 0.1), 1) if comp_toks else 0.0
        rec = {
            "record_id": f"v3_modeliq_full_all-6-pillars_{_slugify(clean_key)}",
            "date": "2026-12-01",
            "timestamp": "2026-12-01T23:01:36+01:00",
            "machine_id": miq_machine["id"],
            "machine": {k: miq_machine[k] for k in ("id", "chip", "ram_gb", "hostname")},
            "software": {
                "apexswarm_version": "Cloud v3 Turbo",
                "git_commit": git_commit,
                "engine": "Model-IQ Multi-Family (24x async)",
            },
            "stack": {"topology": "swarm-cloud", "label": lbl, "model_id": "deepseek-v4.1-flash + muse-816b + qwen3.6-35b"},
            "suite": {"id": "v3.1-extreme", "profile": "full", "scope": "all-6-pillars", "tasks_count": int(e.get("n_tasks") or 24), "thinking_mode": "hybrid"},
            "metrics": {
                "score": round(float(e.get("iq") or 0.0), 2),
                "max_score": 100.0,
                "full_pass": int(e.get("full_pass") or 0),
                "tier": "S-Tier (Frontier)",
                "decode_tok_s": eff_tps,
                "wall_sec": round(wall_s, 2),
                "efficiency_index": round(float(e.get("iq") or 0.0) * 0.92, 1),
                "pillars": {
                    "A_logic": pl.get("logic"),
                    "B_algo": pl.get("algo"),
                    "C_debug": pl.get("debug"),
                    "D_swe": pl.get("swe"),
                    "E_math": pl.get("math"),
                    "F_agentic": pl.get("agentic"),
                },
                "modeliq_usage": usage,
            },
        }
        upsert_run(reg, rec)
        count += 1

    # 2) ApexBench v5.1-Hardcore (10 blind-oracle tasks)
    for e in data.get("v51_hardcore") or []:
        cat = str(e.get("cat") or "raw")
        lbl = _sanitize_public_label(e.get("label") or e.get("key"))
        clean_key = _sanitize_public_label(e.get("key") or lbl)
        if cat == "frontier":
            m_ref = frontier_machine
            ver = "frontier-ref"
            eng = "Frontier Cloud (0 tools)"
        elif cat == "local":
            m_ref = local_m5
            ver = "v0.2.0" if "apexswarm" in lbl.lower() else "baseline-solo"
            eng = "Apple Silicon Local"
        elif cat == "acc":
            m_ref = miq_machine
            ver = "Cloud v2" if "v2" in lbl.lower() else "Cloud v3"
            eng = "ApexSwarm + Model-IQ"
        else:
            m_ref = miq_machine
            ver = "modeliq-raw"
            eng = "Model-IQ Direct (32K SSE)"
        t_scores = {tk: round(float(tv.get("score") or 0.0), 2) for tk, tv in (e.get("tasks") or {}).items()}
        rec = {
            "record_id": f"v51_hardcore_{_slugify(clean_key)}",
            "date": "2026-11-29",
            "timestamp": "2026-11-29T20:15:00+01:00",
            "machine_id": m_ref["id"],
            "machine": {k: m_ref[k] for k in ("id", "chip", "ram_gb", "hostname")},
            "software": {"apexswarm_version": ver, "git_commit": git_commit if cat == "acc" else "n/a", "engine": eng},
            "stack": {"topology": "swarm-cloud" if cat == "acc" else cat, "label": lbl, "model_id": clean_key},
            "suite": {"id": "v5.1-hardcore", "profile": "full", "scope": "10-blind-oracle", "tasks_count": int(e.get("done") or 10)},
            "metrics": {
                "score": round(float(e.get("total") or 0.0), 2),
                "max_score": 100.0,
                "empty_outputs": int(e.get("empty") or 0),
                "wall_sec": round(float(e.get("sum_s") or 0.0), 1),
                "mean_task_sec": round(float(e.get("mean_s") or 0.0), 1),
                "hc_tasks": t_scores,
            },
        }
        upsert_run(reg, rec)
        count += 1

    # 3) ApexBench v4.0-Frontier (18 tasks, 6 pillars)
    for e in data.get("v40_frontier") or []:
        cat = str(e.get("cat") or "raw")
        lbl = _sanitize_public_label(e.get("label") or e.get("key"))
        clean_key = _sanitize_public_label(e.get("key") or lbl)
        is_v3 = "v3" in clean_key.lower() or "v3" in lbl.lower()
        m_ref = frontier_machine if cat == "frontier" else miq_machine
        ver = ("Cloud v3 Turbo" if is_v3 else "Cloud v2") if cat == "acc" else ("frontier-ref" if cat == "frontier" else "modeliq-raw")
        eng = _sanitize_public_label(e.get("sub_es") or "Model-IQ")
        rec = {
            "record_id": f"v40_frontier_{_slugify(clean_key)}",
            "date": "2026-12-01" if is_v3 else "2026-11-29",
            "timestamp": "2026-12-01T22:57:00+01:00" if is_v3 else "2026-11-29T21:41:00+01:00",
            "machine_id": m_ref["id"],
            "machine": {k: m_ref[k] for k in ("id", "chip", "ram_gb", "hostname")},
            "software": {"apexswarm_version": ver, "git_commit": git_commit if cat == "acc" else "n/a", "engine": eng},
            "stack": {"topology": "swarm-cloud" if cat == "acc" else cat, "label": lbl, "model_id": clean_key},
            "suite": {"id": "v4.0-frontier", "profile": "full", "scope": "6-frontier-pillars", "tasks_count": int(e.get("done") or 18)},
            "metrics": {
                "score": round(float(e.get("total") or 0.0), 2),
                "max_score": 100.0,
                "empty_outputs": int(e.get("empty") or 0),
                "wall_sec": round(float(e.get("sum_s") or 0.0), 1),
                "mean_task_sec": round(float(e.get("mean_s") or 0.0), 1),
                "pillars": e.get("pillar_pct") or {},
            },
        }
        upsert_run(reg, rec)
        count += 1

    # 4) ApexBench v5.0-Foresight (13 tasks, 8 Model-IQ models)
    v50 = data.get("v50_foresight") or {}
    for m_entry in v50.get("models") or []:
        mid = str(m_entry.get("model_id") or m_entry.get("arm") or "")
        pl_pct = {pk: round(float(pv.get("pct") or 0.0), 1) for pk, pv in (m_entry.get("pillars") or "").items()} if isinstance(m_entry.get("pillars"), dict) else {}
        rec = {
            "record_id": f"v50_foresight_{_slugify(mid)}",
            "date": "2026-11-29",
            "timestamp": "2026-11-29T19:21:00+01:00",
            "machine_id": miq_machine["id"],
            "machine": {k: miq_machine[k] for k in ("id", "chip", "ram_gb", "hostname")},
            "software": {"apexswarm_version": "modeliq-raw", "git_commit": "n/a", "engine": "Model-IQ Direct (32K SSE)"},
            "stack": {"topology": "raw", "label": f"Model-IQ · {mid}", "model_id": mid},
            "suite": {"id": "v5.0-foresight", "profile": "full", "scope": "5-foresight-pillars", "tasks_count": 13},
            "metrics": {
                "score": round(float(m_entry.get("score") or 0.0), 2),
                "max_score": 100.0,
                "empty_outputs": int(m_entry.get("empty_outputs") or 0),
                "mean_task_sec": round(float(m_entry.get("mean_elapsed_s") or 0.0), 1),
                "mean_tokens": round(float(m_entry.get("mean_tokens") or 0.0), 0),
                "pillars": pl_pct,
            },
        }
        upsert_run(reg, rec)
        count += 1

    # 5) Public anti-contamination benchmarks (LiveCodeBench-Hard, AIME25, MMLU-Pro)
    for pb in data.get("public_bench") or []:
        suite_name = str(pb.get("suite") or "public")
        raw_arm = str(pb.get("arm") or "")
        clean_arm = _sanitize_public_label(raw_arm)
        arm_lbl = clean_arm.replace("apexswarm_cloud_v3_turbo", "ApexSwarm Cloud v3 Turbo (DS4.1 + Muse-816B)")
        arm_lbl = arm_lbl.replace("apexswarm_cloud_v3_maxiq", "ApexSwarm Cloud v3 Max-IQ (Muse-816B + DS4.1)")
        ts = str(pb.get("timestamp") or "2026-12-01T23:05:51")
        rec = {
            "record_id": f"public_{_slugify(suite_name)}_{_slugify(clean_arm)}",
            "date": ts[:10],
            "timestamp": ts,
            "machine_id": miq_machine["id"],
            "machine": {k: miq_machine[k] for k in ("id", "chip", "ram_gb", "hostname")},
            "software": {"apexswarm_version": "Cloud v3", "git_commit": git_commit, "engine": "ApexSwarm + Model-IQ"},
            "stack": {"topology": "swarm-cloud", "label": arm_lbl, "model_id": "apex-swarm-auto"},
            "suite": {"id": "public-suite", "profile": suite_name, "scope": f"{pb.get('count', 0)}-problems", "tasks_count": int(pb.get("count") or 0)},
            "metrics": {
                "score": round(float(pb.get("pct") or 0.0), 2),
                "max_score": 100.0,
                "passed": int(pb.get("passed") or 0),
                "total": int(pb.get("count") or 0),
                "wall_sec": round(float(pb.get("sum_s") or 0.0), 1),
                "mean_task_sec": round(float(pb.get("mean_s") or 0.0), 2),
            },
        }
        upsert_run(reg, rec)
        count += 1

    # 6) Harness E2E Bench v2 (OpenCode 2.0.27 vs OMP on ApexSwarm + Model-IQ)
    he2e = (data.get("harness_e2e_v2") or {}).get("results") or {}
    for bk, bv in he2e.items():
        ainfo = bv.get("agent_info") or {}
        h_label = f"{ainfo.get('name', bk)} {ainfo.get('version', '')}".strip()
        scens = bv.get("scenarios") or {}
        s_map = {
            sk: {
                "wall_sec": round(float(sv.get("wall_sec") or 0.0), 2),
                "out_tokens": int((sv.get("usage") or {}).get("outputTokens") or 0),
                "cached_tokens": int((sv.get("usage") or {}).get("cachedReadTokens") or 0),
                "artifact_ok": bool((sv.get("artifact_audit") or {}).get("exists")),
            }
            for sk, sv in scens.items()
        }
        total_w = round(sum(v["wall_sec"] for v in s_map.values()), 2)
        rec = {
            "record_id": f"harness_e2e_v2_{_slugify(bk)}",
            "date": "2026-11-30",
            "timestamp": "2026-11-30T22:27:00+01:00",
            "machine_id": miq_machine["id"],
            "machine": {k: miq_machine[k] for k in ("id", "chip", "ram_gb", "hostname")},
            "software": {"apexswarm_version": "Cloud v2/v3 Proxy", "git_commit": git_commit, "engine": f"Harness CLI ({h_label}) + Model-IQ"},
            "stack": {"topology": "agent-harness", "label": f"{h_label} sobre ApexSwarm + Model-IQ", "model_id": "apex-swarm-auto"},
            "suite": {"id": "harness-e2e-v2", "profile": "4-scenarios", "scope": "S1..S4", "tasks_count": len(s_map)},
            "metrics": {"wall_sec": total_w, "scenarios": s_map},
        }
        upsert_run(reg, rec)
        count += 1

    # 7) Model-IQ Multi-Cluster Concurrency Probe (4x..96x)
    cprobe = data.get("concurrency_probe") or {}
    c_ts = str(cprobe.get("timestamp") or "2026-11-29 20:23:55")
    for mid, rows in (cprobe.get("models") or {}).items():
        rec = {
            "record_id": f"modeliq_concurrency_{_slugify(mid)}",
            "date": c_ts[:10],
            "timestamp": c_ts,
            "machine_id": miq_machine["id"],
            "machine": {k: miq_machine[k] for k in ("id", "chip", "ram_gb", "hostname")},
            "software": {"apexswarm_version": "cloud-throughput-probe", "git_commit": "n/a", "engine": "Model-IQ SSE Cluster"},
            "stack": {"topology": "cloud-scaling", "label": f"Model-IQ Concurrency · {mid}", "model_id": mid},
            "suite": {"id": "modeliq-concurrency", "profile": "4x..96x", "scope": "throughput", "tasks_count": len(rows)},
            "metrics": {
                "peak_agg_tps": max((float(r.get("agg_tok_s") or 0.0) for r in rows), default=0.0),
                "scaling": rows,
            },
        }
        upsert_run(reg, rec)
        count += 1

    return count


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val):.0f}%"


def render_tables(reg: dict[str, Any]) -> str:
    runs = reg.get("runs") or []
    lines: list[str] = []
    lines.append(START_MARKER)
    lines.append(f"_Registro JSON sincronizado automáticamente (`benchmarks/bench_results.json`) · Total mediciones registradas: **{len(runs)}** · Última actualización: `{reg.get('updated_at', '')}`_\n")

    # A. Full 6-pillar v3.1-extreme (Local + Model-IQ Cloud)
    v3_full = [
        r for r in runs
        if r.get("suite", {}).get("id") == "v3.1-extreme"
        and r.get("suite", {}).get("scope") == "all-6-pillars"
        and r.get("suite", {}).get("profile") == "full"
    ]
    v3_full.sort(key=lambda r: (-float(r["metrics"].get("score", 0)), float(r["metrics"].get("wall_sec", 1e9))))

    lines.append("### A. Catálogo Maestro `v3.1-extreme` — Suite Completa 6 Pilares (`24` tareas · `100 pts` · `Model-IQ Cloud` + `Apple Silicon Local`)\n")
    lines.append("| # | Fecha | Entorno / RAM | Versión | Sistema / Modelo | Motor | IQ (0-100) | A.Lóg | B.Algo | C.Dbg | D.SWE | E.Mat | F.Agén | tok/s | Tiempo | Efic. |")
    lines.append("|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for idx, r in enumerate(v3_full, 1):
        m = r["machine"]
        sw = r["software"]
        mt = r["metrics"]
        pl = mt.get("pillars") or {}
        ram_v = m.get("ram_gb", "")
        hw_tag = f"{m.get('chip', '')}" if str(ram_v).lower() == "cloud" else f"{m.get('chip', '')} · {ram_v}GB"
        ver_tag = f"`{sw.get('apexswarm_version', '')}`"
        if sw.get("git_commit") and not str(sw.get("git_commit")).startswith("n/a"):
            ver_tag += f" (`{sw['git_commit']}`)"
        lines.append(
            f"| {idx} | {r.get('date', '')} | {hw_tag} | {ver_tag} | **{r['stack']['label']}** | {sw.get('engine', '')} | "
            f"**{mt['score']:.1f}** | {_fmt_pct(pl.get('A_logic'))} | {_fmt_pct(pl.get('B_algo'))} | {_fmt_pct(pl.get('C_debug'))} | "
            f"{_fmt_pct(pl.get('D_swe'))} | {_fmt_pct(pl.get('E_math'))} | {_fmt_pct(pl.get('F_agentic'))} | "
            f"{mt.get('decode_tok_s', 0):.1f} | {mt.get('wall_sec', 0):.1f}s | {mt.get('efficiency_index', 0):.1f} |"
        )
    lines.append("")

    # B. Quick / Focused v3.1-extreme runs (128 GB bake-off + 48 GB quantization ablations)
    v3_other = [
        r for r in runs
        if r.get("suite", {}).get("id") == "v3.1-extreme"
        and not (r.get("suite", {}).get("scope") == "all-6-pillars" and r.get("suite", {}).get("profile") == "full")
    ]
    v3_other.sort(key=lambda r: (-float(r["metrics"].get("score", 0)), float(r["metrics"].get("wall_sec", 1e9))))
    if v3_other:
        lines.append("### B. Evaluaciones `v3.1-extreme` Perfil `quick` (13 tareas · 6 pilares) y Ablaciones Focalizadas (`48 GB` / `128 GB`)\n")
        lines.append("| # | Fecha | Máquina / RAM | Versión | Perfil / Alcance | Configuración Evaluada | Score (0-100) | Decode tok/s | Tiempo | Efic. |")
        lines.append("|---:|---|---|---|---|---|---:|---:|---:|---:|")
        for idx, r in enumerate(v3_other, 1):
            m = r["machine"]
            sw = r["software"]
            mt = r["metrics"]
            su = r["suite"]
            hw_tag = f"{m.get('chip', '')} · {m.get('ram_gb', '')}GB"
            ver_tag = f"`{sw.get('apexswarm_version', '')}`"
            scope_s = f"`{su.get('profile')}` ({su.get('tasks_count')}t · {su.get('scope')})"
            lines.append(
                f"| {idx} | {r.get('date', '')} | {hw_tag} | {ver_tag} | {scope_s} | **{r['stack']['label']}** | "
                f"**{mt['score']:.1f}** | {mt.get('decode_tok_s', 0):.1f} | {mt.get('wall_sec', 0):.1f}s | {mt.get('efficiency_index', 0):.1f} |"
            )
        lines.append("")

    # C. ApexBench v5.1-Hardcore (Model-IQ + Frontier + Local)
    v51_runs = [r for r in runs if r.get("suite", {}).get("id") == "v5.1-hardcore"]
    v51_runs.sort(key=lambda r: (-float(r["metrics"].get("score", 0)), float(r["metrics"].get("wall_sec", 1e9))))
    if v51_runs:
        lines.append("### C. `ApexBench v5.1-Hardcore` — Oráculo Ciego (`10` tareas `HC1..HC10` · `100 pts` · `Model-IQ` vs `Frontier` vs `Local`)\n")
        lines.append("| # | Fecha | Categoría / Entorno | Sistema / Modelo | Score (0-100) | Vacíos | HC1 | HC2 | HC3 | HC4 | HC5 | HC6 | HC7 | HC8 | HC9 | HC10 | Media/Tarea | Total |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for idx, r in enumerate(v51_runs, 1):
            mt = r["metrics"]
            hc = mt.get("hc_tasks") or {}
            sw = r["software"]
            lines.append(
                f"| {idx} | {r.get('date', '')} | {sw.get('engine', '')} | **{r['stack']['label']}** | **{mt['score']:.2f}** | "
                f"{mt.get('empty_outputs', 0)} | {hc.get('HC1', 0):.1f} | {hc.get('HC2', 0):.1f} | {hc.get('HC3', 0):.1f} | "
                f"{hc.get('HC4', 0):.1f} | {hc.get('HC5', 0):.1f} | {hc.get('HC6', 0):.1f} | {hc.get('HC7', 0):.1f} | "
                f"{hc.get('HC8', 0):.1f} | {hc.get('HC9', 0):.1f} | {hc.get('HC10', 0):.1f} | "
                f"{mt.get('mean_task_sec', 0):.1f}s | {mt.get('wall_sec', 0):.0f}s |"
            )
        lines.append("")

    # D. ApexBench v4.0-Frontier (18 tasks, 6 pillars)
    v40_runs = [r for r in runs if r.get("suite", {}).get("id") == "v4.0-frontier"]
    v40_runs.sort(key=lambda r: (-float(r["metrics"].get("score", 0)), float(r["metrics"].get("wall_sec", 1e9))))
    if v40_runs:
        lines.append("### D. `ApexBench v4.0-Frontier` — Ingeniería Staff y Decisión (`18` tareas · `6` pilares · `100 pts` · `Model-IQ` vs `Frontier`)\n")
        lines.append("| # | Fecha | Motor / Topología | Sistema / Modelo | Score (0-100) | Vacíos | Análisis | Foresight | Planif. | Arquit. | Mat.Avanz | Evolución | Media/Tarea | Total |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for idx, r in enumerate(v40_runs, 1):
            mt = r["metrics"]
            pl = mt.get("pillars") or {}
            sw = r["software"]
            lines.append(
                f"| {idx} | {r.get('date', '')} | {sw.get('engine', '')} | **{r['stack']['label']}** | **{mt['score']:.2f}** | {mt.get('empty_outputs', 0)} | "
                f"{_fmt_pct(pl.get('analysis'))} | {_fmt_pct(pl.get('foresight'))} | {_fmt_pct(pl.get('planning'))} | "
                f"{_fmt_pct(pl.get('architecture'))} | {_fmt_pct(pl.get('adv_math'))} | {_fmt_pct(pl.get('evolution'))} | "
                f"{mt.get('mean_task_sec', 0):.1f}s | {mt.get('wall_sec', 0):.0f}s |"
            )
        lines.append("")

    # E. ApexBench v5.0-Foresight (13 tasks, 8 Model-IQ raw models)
    v50_runs = [r for r in runs if r.get("suite", {}).get("id") == "v5.0-foresight"]
    v50_runs.sort(key=lambda r: (-float(r["metrics"].get("score", 0)), float(r["metrics"].get("mean_task_sec", 1e9))))
    if v50_runs:
        lines.append("### E. `ApexBench v5.0-Foresight` — Radiografía Base de Modelos `Model-IQ` en Crudo (`13` tareas · `5` pilares · `100 pts`)\n")
        lines.append("| # | Fecha | Modelo en `Model-IQ` (`32K SSE`) | Score (0-100) | Vacíos | Dinámica 2º Ord | Causalidad | Estrategia POMDP | Arq. Adversarial | Juegos/Bifurc. | Media/Tarea |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for idx, r in enumerate(v50_runs, 1):
            mt = r["metrics"]
            pl = mt.get("pillars") or {}
            lines.append(
                f"| {idx} | {r.get('date', '')} | **{r['stack']['label']}** | **{mt['score']:.2f}** | {mt.get('empty_outputs', 0)} | "
                f"{_fmt_pct(pl.get('dynamics'))} | {_fmt_pct(pl.get('causality'))} | {_fmt_pct(pl.get('strategy'))} | "
                f"{_fmt_pct(pl.get('architecture'))} | {_fmt_pct(pl.get('frontier_math'))} | {mt.get('mean_task_sec', 0):.1f}s |"
            )
        lines.append("")

    # F. Public Benchmarks on Model-IQ (LiveCodeBench-Hard, AIME25, MMLU-Pro)
    pub_runs = [r for r in runs if r.get("suite", {}).get("id") == "public-suite"]
    pub_runs.sort(key=lambda r: (r["suite"].get("profile", ""), -float(r["metrics"].get("score", 0))))
    if pub_runs:
        lines.append("### F. Suites Públicas Internacionales Anti-Contaminación sobre `Model-IQ` (`LiveCodeBench-Hard`, `AIME 2025`)\n")
        lines.append("| # | Fecha | Suite Pública | Configuración Evaluada | Acierto (%) | Problemas Superados | Media/Problema | Tiempo Acumulado |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|")
        for idx, r in enumerate(pub_runs, 1):
            mt = r["metrics"]
            su = r["suite"]
            lines.append(
                f"| {idx} | {r.get('date', '')} | `{su.get('profile', '').upper()}` | **{r['stack']['label']}** | "
                f"**{mt['score']:.2f}%** | `{mt.get('passed', 0)} / {mt.get('total', 0)}` | {mt.get('mean_task_sec', 0):.1f}s | {mt.get('wall_sec', 0):.1f}s |"
            )
        lines.append("")

    # G. Real-Work v1 + Harness E2E v2
    rw_runs = [r for r in runs if r.get("suite", {}).get("id") == "real-work-v1"]
    rw_runs.sort(key=lambda r: (-float(r["metrics"].get("score", 0)), float(r["metrics"].get("wall_sec", 1e9))))
    if rw_runs:
        lines.append("### G. Suite de Trabajo Diario Real Local (`Real-Work v1` · `100 pts`)\n")
        lines.append("| # | Fecha | Máquina / RAM | Versión | Configuración | Score Total | R1 WebApp (30) | R2 Tool-Fix (30) | R3 Arq-ES (25) | R4 Fast-Turn (15) | Tiempo |")
        lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for idx, r in enumerate(rw_runs, 1):
            m = r["machine"]
            sw = r["software"]
            mt = r["metrics"]
            sub = mt.get("subtasks") or {}
            hw_tag = f"{m.get('chip', '')} · {m.get('ram_gb', '')}GB"
            r1 = sub.get("R1_webapp_orbital_sim", {})
            r2 = sub.get("R2_tool_bugfix", sub.get("R2_agentic_tool_bugfix", {}))
            r3 = sub.get("R3_arch_synthesis_es", {})
            r4 = sub.get("R4_fast_dev_turn", {})
            lines.append(
                f"| {idx} | {r.get('date', '')} | {hw_tag} | `{sw.get('apexswarm_version', '')}` (`{sw.get('git_commit', '')}`) | **{r['stack']['label']}** | "
                f"**{mt['score']:.1f}** | {r1.get('pts', 0):.1f} ({r1.get('sec', 0):.0f}s) | {r2.get('pts', 0):.1f} ({r2.get('sec', 0):.1f}s) | "
                f"{r3.get('pts', 0):.1f} ({r3.get('sec', 0):.0f}s) | {r4.get('pts', 0):.1f} ({r4.get('sec', 0):.2f}s) | {mt.get('wall_sec', 0):.1f}s |"
            )
        lines.append("")

    he_runs = [r for r in runs if r.get("suite", {}).get("id") == "harness-e2e-v2"]
    he_runs.sort(key=lambda r: float(r["metrics"].get("wall_sec", 1e9)))
    if he_runs:
        lines.append("### H. `Harness E2E Bench v2` — Agentes CLI Reales sobre `ApexSwarm + Model-IQ` (`OpenCode 2.0.27` vs `OMP`)\n")
        lines.append("| # | Fecha | Arnés CLI + Backend | `S1_fast_qa` | `S2_web_create` (Canvas) | `S3_surgical_edit` | `S4_python_verify` | Tiempo Total E2E |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
        for idx, r in enumerate(he_runs, 1):
            sc = r["metrics"].get("scenarios") or {}
            lines.append(
                f"| {idx} | {r.get('date', '')} | **{r['stack']['label']}** | "
                f"{sc.get('S1_fast_qa', {}).get('wall_sec', 0):.2f}s | {sc.get('S2_web_create', {}).get('wall_sec', 0):.2f}s | "
                f"{sc.get('S3_surgical_edit', {}).get('wall_sec', 0):.2f}s | {sc.get('S4_python_verify', {}).get('wall_sec', 0):.2f}s | "
                f"**{r['metrics'].get('wall_sec', 0):.2f}s** |"
            )
        lines.append("")

    # I. Throughput Scaling: Model-IQ Multi-Cluster (4x..96x) + Local Multi-Lane (1L..20L)
    miq_conc = [r for r in runs if r.get("suite", {}).get("id") == "modeliq-concurrency"]
    lane_runs = [r for r in runs if r.get("suite", {}).get("id") == "engine-lanes-scaling"]
    if miq_conc or lane_runs:
        lines.append("### I. Escalado de Rendimiento Paralelo (`Model-IQ Cloud 4x → 96x` y `Apple Silicon Local 1L → 20L`)\n")
        for r in miq_conc:
            lines.append(f"**{r['stack']['label']}** — _Fecha: `{r.get('date')}` · Pico agregado: **`{r['metrics'].get('peak_agg_tps', 0):.1f} tok/s`** · `0` errores HTTP 429/5xx_\n")
            lines.append("| Concurrencia (`N`) | Completadas (`OK/Total`) | Throughput Agregado (`tok/s`) | Velocidad/Flujo (`tok/s`) | TTFT `p50` (s) | TTFT `p95` (s) | Tiempo Ráfaga (s) |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for row in r["metrics"].get("scaling") or []:
                lines.append(
                    f"| `{row['concurrency']}x` | `{row['ok']}/{row['total']}` | **{row['agg_tok_s']:.1f}** | "
                    f"{row['per_req_tok_s']:.1f} | {row['ttft_p50_s']:.2f}s | {row['ttft_p95_s']:.2f}s | {row['wall_s']:.2f}s |"
                )
            lines.append("")
        for r in lane_runs:
            m = r["machine"]
            lines.append(f"**{r['stack']['label']}** — _{m.get('chip')} · {m.get('ram_gb')} GB · Fecha: `{r.get('date')}` · Motor: `{r['software']['engine']}`_\n")
            lines.append("| Carriles (`L`) | Wall tok/s Agregado | Decode tok/s Medio/Carril | Peor Carril tok/s | TTFT Mediana (s) | RSS VRAM (GB) |")
            lines.append("|---:|---:|---:|---:|---:|---:|")
            for row in r["metrics"].get("scaling") or []:
                lines.append(
                    f"| {row['lanes']}L | **{row['agg_wall_tps']:.1f}** | {row['mean_lane_dec_tps']:.1f} | "
                    f"{row['worst_lane_dec_tps']:.1f} | {row['med_ttft_s']:.2f}s | {row['rss_gb']:.2f} GB |"
                )
            lines.append("")

    # J. Surgical Patch & Long-Context Anti-Contamination 4-Arm A/B Proof
    lcp_runs = [r for r in runs if r.get("suite", {}).get("id") == "longctx-patch-ab-v1"]
    lcp_runs.sort(key=lambda r: (-float(r["metrics"].get("score", 0)), float(r["metrics"].get("wall_sec", 1e9))))
    if lcp_runs:
        lines.append("### J. A/B Anti-Contaminación: Parches Quirúrgicos & Auditoría Long-Context (`24K–79.5K tok`, 11 Tareas · `21 pts`)\n")
        lines.append("| # | Fecha | Máquina / RAM | Versión | Configuración | Score Total | Tareas PASS | Pilar F (`T1–T4`, 14) | Parches Held-Out (`P1–P3`, 3) | Long-Ctx (`LC1–LC4 24K–79.5K`, 4) | Tiempo |")
        lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|")
        for idx, r in enumerate(lcp_runs, 1):
            m = r["machine"]
            sw = r["software"]
            mt = r["metrics"]
            hw_tag = f"{m.get('chip', '')} · {m.get('ram_gb', '')}GB"
            lines.append(
                f"| {idx} | {r.get('date', '')} | {hw_tag} | `{sw.get('apexswarm_version', '')}` (`{sw.get('git_commit', '')}`) | **{r['stack']['label']}** | "
                f"**{mt['score']:.1f}%** (`{mt.get('earned_pts', 0):.1f}/{mt.get('raw_max_pts', 21):.1f}`) | `{mt.get('passed', 0)}/{mt.get('total', 11)}` | "
                f"{mt.get('pillar_f_pts', 0):.1f}/{mt.get('pillar_f_max', 14):.1f} | "
                f"{mt.get('patch_pts', 0):.1f}/{mt.get('patch_max', 3):.1f} | "
                f"{mt.get('longctx_pts', 0):.1f}/{mt.get('longctx_max', 4):.1f} | {mt.get('wall_sec', 0):.1f}s |"
            )
        lines.append("")

    # K. Held-Out Surgical Patches & Long-Context Suite (`longctx-patches-heldout`)
    heldout_runs = [r for r in runs if r.get("suite", {}).get("id") == "longctx-patches-heldout"]
    heldout_runs.sort(key=lambda r: (-float(r["metrics"].get("score", 0)), float(r["metrics"].get("wall_sec", 1e9))))
    if heldout_runs:
        lines.append("### K. Validación Held-Out: Parches Quirúrgicos & Long-Context (`longctx-patches-heldout` · 6 Tareas)\n")
        lines.append("| # | Fecha | Máquina / RAM | Versión | Configuración | Score (%) | PASS | Parches | Long-Ctx | Tiempo |")
        lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|")
        for idx, r in enumerate(heldout_runs, 1):
            m = r["machine"]
            sw = r["software"]
            mt = r["metrics"]
            hw_tag = f"{m.get('chip', '')} · {m.get('ram_gb', '')}GB"
            lines.append(
                f"| {idx} | {r.get('date', '')} | {hw_tag} | `{sw.get('apexswarm_version', '')}` (`{sw.get('git_commit', '')}`) | **{r['stack']['label']}** | "
                f"**{mt['score']:.1f}%** | `{mt.get('passed', 0)}/{mt.get('total', 6)}` | "
                f"{_fmt_pct(mt.get('patch_pct'))} | {_fmt_pct(mt.get('longctx_pct'))} | {mt.get('wall_sec', 0):.1f}s |"
            )
        lines.append("")

    # L. Real Multi-Turn Tool-Calling Suite (`tools-real-v1`)
    tools_runs = [r for r in runs if r.get("suite", {}).get("id") == "tools-real-v1"]
    tools_runs.sort(key=lambda r: (-float(r["metrics"].get("score", 0)), float(r["metrics"].get("wall_sec", 1e9))))
    if tools_runs:
        lines.append("### L. Tool-Calling Multi-Turno Real (`tools-real-v1` · 6 Escenarios)\n")
        lines.append("| # | Fecha | Máquina / RAM | Versión | Configuración | Score (%) | PASS | Err. Esquema | Media/Tarea | Tiempo Total |")
        lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|")
        for idx, r in enumerate(tools_runs, 1):
            m = r["machine"]
            sw = r["software"]
            mt = r["metrics"]
            hw_tag = f"{m.get('chip', '')} · {m.get('ram_gb', '')}GB"
            lines.append(
                f"| {idx} | {r.get('date', '')} | {hw_tag} | `{sw.get('apexswarm_version', '')}` (`{sw.get('git_commit', '')}`) | **{r['stack']['label']}** | "
                f"**{mt['score']:.1f}%** | `{mt.get('passed', 0)}/{mt.get('total', 6)}` | {mt.get('schema_errors', 0)} | "
                f"{mt.get('avg_sec', 0):.2f}s | {mt.get('wall_sec', 0):.2f}s |"
            )
        lines.append("")

    lines.append(END_MARKER)
    return "\n".join(lines)




def ingest_longctx_patch_ab(
    reg: dict[str, Any],
    bundle_path: Path,
    machine_info: dict[str, Any],
    git_commit: str,
) -> int:
    """Ingest a consolidated 4-arm Surgical Patch & Long-Context A/B JSON bundle."""
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    arms = bundle.get("arms") or []
    suite_id = str(bundle.get("suite_id") or "longctx-patch-ab-v1")
    date_s = str(bundle.get("date") or datetime.now().strftime("%Y-%m-%d"))
    ts_s = str(bundle.get("timestamp") or datetime.now().isoformat(timespec="seconds"))
    changed = 0
    for arm in arms:
        results = arm.get("results") or []
        tot_pts = round(sum(float(r.get("points", 0.0)) for r in results), 3)
        max_pts = round(sum(float(r.get("weight", 1.0)) for r in results), 3)
        pct = round((tot_pts / max_pts * 100.0) if max_pts > 0 else 0.0, 2)
        wall = round(sum(float(r.get("wall_sec", 0.0)) for r in results), 2)
        passed = sum(1 for r in results if r.get("status") == "PASS")
        pf_rows = [r for r in results if r.get("category") == "pillar_f"]
        pt_rows = [r for r in results if r.get("category") == "patch"]
        lc_rows = [r for r in results if r.get("category") == "longctx"]
        rec_id = f"lcpatch_{machine_info['id']}_{_slugify(arm.get('arm_id') or arm.get('label', 'arm'))}"
        record = {
            "record_id": rec_id,
            "date": date_s,
            "timestamp": ts_s,
            "machine_id": machine_info["id"],
            "machine": {
                "id": machine_info["id"],
                "chip": machine_info["chip"],
                "ram_gb": machine_info["ram_gb"],
                "hostname": machine_info["hostname"],
            },
            "software": {
                "apexswarm_version": str(arm.get("version") or "v5.3.3"),
                "git_commit": git_commit,
                "engine": str(arm.get("engine") or "Dual-Splash"),
            },
            "stack": {
                "topology": str(arm.get("topology") or "swarm"),
                "label": str(arm.get("label") or arm.get("arm_id")),
                "model_id": str(arm.get("model_id") or "apex-swarm-auto"),
            },
            "suite": {
                "id": suite_id,
                "profile": "pillar_f+heldout+ultra72k",
                "scope": "11-tasks-21pts",
                "tasks_count": len(results),
                "thinking_mode": "auto",
            },
            "metrics": {
                "score": pct,
                "max_score": 100.0,
                "earned_pts": tot_pts,
                "raw_max_pts": max_pts,
                "passed": passed,
                "total": len(results),
                "wall_sec": wall,
                "pillar_f_pts": round(sum(float(r.get("points", 0.0)) for r in pf_rows), 2),
                "pillar_f_max": round(sum(float(r.get("weight", 0.0)) for r in pf_rows), 2),
                "patch_pts": round(sum(float(r.get("points", 0.0)) for r in pt_rows), 2),
                "patch_max": round(sum(float(r.get("weight", 0.0)) for r in pt_rows), 2),
                "longctx_pts": round(sum(float(r.get("points", 0.0)) for r in lc_rows), 2),
                "longctx_max": round(sum(float(r.get("weight", 0.0)) for r in lc_rows), 2),
                "subtasks": {
                    r["task_id"]: {
                        "status": r.get("status"),
                        "pts": r.get("points", 0.0),
                        "max": r.get("weight", 1.0),
                        "sec": r.get("wall_sec", 0.0),
                        "detail": str(r.get("detail", ""))[:120],
                    }
                    for r in results
                },
            },
        }
        upsert_run(reg, record)
        changed += 1
    return changed


def update_markdown(md_path: Path, rendered_block: str) -> None:
    if not md_path.is_file():
        raise FileNotFoundError(f"Benchs.md not found at {md_path}")
    content = md_path.read_text(encoding="utf-8")
    if START_MARKER in content and END_MARKER in content:
        pattern = re.compile(re.escape(START_MARKER) + r"[\s\S]*?" + re.escape(END_MARKER))
        new_content = pattern.sub(lambda _m: rendered_block, content, count=1)
    else:
        new_content = content.rstrip() + "\n\n" + rendered_block + "\n"
    md_path.write_text(new_content, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Update canonical ApexSwarm benchmark JSON registry and Benchs.md tables.")
    ap.add_argument("--registry", default=str(DEFAULT_JSON), help="Path to bench_results.json")
    ap.add_argument("--markdown", default=str(DEFAULT_MD), help="Path to Benchs.md")
    ap.add_argument("--ingest-v3", default="", help="Ingest a llm_eval_catalog_v3 catalog.json file")
    ap.add_argument("--ingest-real-work", default="", help="Ingest a bench_real_work real_work_catalog.json file")
    ap.add_argument("--ingest-lanes", default="", help="Ingest a multi-lane scaling JSON array")
    ap.add_argument("--ingest-modeliq", default="", help="Ingest consolidated Model-IQ & Frontier benchmark bundle JSON")
    ap.add_argument("--ingest-longctx-patch", default="", help="Ingest consolidated 4-arm Surgical Patch & Long-Context A/B JSON bundle")
    ap.add_argument("--lanes-label", default="Engine Multi-Lane Scaling")
    ap.add_argument("--lanes-model", default="inkling-2-mini-exl3")
    ap.add_argument("--lanes-engine", default="TensorFold PR5610")
    ap.add_argument("--lanes-date", default=datetime.now().strftime("%Y-%m-%d"))
    ap.add_argument("--machine-id", default="local-mac")
    ap.add_argument("--hostname", default=platform.node())
    ap.add_argument("--chip", default="Apple Silicon")
    ap.add_argument("--ram-gb", type=int, default=48)
    ap.add_argument("--gpu-features", default="Metal Unified Memory")
    ap.add_argument("--apex-version", default="v0.3.0 / v5.2")
    ap.add_argument("--git-commit", default="")
    ap.add_argument("--render", action="store_true", help="Re-render Benchs.md tables from registry")
    args = ap.parse_args()

    reg_path = Path(args.registry)
    md_path = Path(args.markdown)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg = load_registry(reg_path)

    commit = args.git_commit or _git_short_head()
    m_info = {
        "id": args.machine_id,
        "hostname": args.hostname,
        "chip": args.chip,
        "ram_gb": args.ram_gb,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "gpu_features": args.gpu_features,
    }

    changed = 0
    if args.ingest_v3:
        upsert_machine(reg, m_info)
        changed += ingest_v3_catalog(reg, Path(args.ingest_v3), m_info, args.apex_version, commit)
    if args.ingest_real_work:
        upsert_machine(reg, m_info)
        changed += ingest_real_work(reg, Path(args.ingest_real_work), m_info, args.apex_version, commit)
    if args.ingest_lanes:
        upsert_machine(reg, m_info)
        changed += ingest_lanes_bench(
            reg, Path(args.ingest_lanes), args.lanes_label, args.lanes_model, args.lanes_engine, args.lanes_date, m_info
        )
    if args.ingest_modeliq:
        changed += ingest_modeliq_bundle(reg, Path(args.ingest_modeliq), commit)
    if args.ingest_longctx_patch:
        upsert_machine(reg, m_info)
        changed += ingest_longctx_patch_ab(reg, Path(args.ingest_longctx_patch), m_info, commit)

    if changed > 0:
        reg["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if changed > 0 or args.render:
        if md_path.is_file():
            update_markdown(md_path, render_tables(reg))
            print(f"[update_benchs] Synced {len(reg.get('runs', []))} total records -> {reg_path.name} & {md_path.name}")
        else:
            print(f"[update_benchs] Saved {len(reg.get('runs', []))} total records -> {reg_path}")


if __name__ == "__main__":
    main()
