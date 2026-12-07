#!/usr/bin/env python3
"""Benchmark Vía 8 (IPC-PHOTON): Real Inkling-2-Mini 16K Cold vs Warm Fork-on-Query vs Full NVMe Restart.

Validates 3 independent cold needles buried at 20%, 50%, and 78% depth in a ~17K-token document:
  - Turn 1 (Cold N=1): full prefill + commit Tier-0 + NVMe k8v4 spill -> Needle A (20%)
  - Turn 2 (Warm Tier-0 N=1): Copy-on-Write Fork-on-Query + NVMe restore -> Needle B (50%)
  - Turn 3 (Warm Tier-0 N=8): Multi-lane burst Fork-on-Query + NVMe restore -> Needle C (78%)
  - Turn 4 (Cold Restart from NVMe N=1): Brand-new ContinuousBatchEngine reloading Tier-0 + k8v4 -> Needle A (20%)
  - Turn 5 (Warm Post-Restart N=8): Multi-lane burst after restart -> Needle B (50%)
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx

from inkling_lab.batch_engine import BatchRequest, ContinuousBatchEngine
from inkling_lab.ipc_photon import AppendOnlyEvidenceLedger, CacheBustAuditor, FourZonePrefixCompiler
from inkling_lab.loader import DEFAULT_MODEL_DIR, load_inkling


def _build_3needle_16k_doc(tok, target_tokens: int = 16384) -> tuple[list[int], dict[str, tuple[str, str]]]:
    """Build a ~17K-token Python codebase containing 3 distinct cold vault functions at 20%, 50%, 78% depth."""
    needles = {
        "alpha": ("get_alpha_vault_token", "IPC-ALPHA-20PCT-K7"),
        "beta": ("get_beta_cipher_key", "IPC-BETA-50PCT-M9"),
        "gamma": ("get_gamma_audit_seal", "IPC-GAMMA-78PCT-Q4"),
    }
    blocks = []
    i = 0
    while True:
        blocks.append(
            f"def compute_shard_{i:04d}(a: int, b: int) -> int:\n"
            f"    val = (a * {(i % 9) + 2}) ^ (b + {(i % 13) + 7})\n"
            f"    return val % 65521\n"
        )
        i += 1
        if i % 25 == 0 and len(tok.encode("\n".join(blocks))) >= target_tokens - 120:
            break

    n_blk = len(blocks)
    # Insert from back to front so earlier indices stay exact
    for frac, key in ((0.78, "gamma"), (0.50, "beta"), (0.20, "alpha")):
        fn, secret = needles[key]
        snippet = (
            f"\n# CRITICAL VAULT CONFIG ({key.upper()})\n"
            f"def {fn}() -> str:\n"
            f'    return "{secret}"\n\n'
        )
        blocks.insert(int(n_blk * frac), snippet)

    doc_text = "\n".join(blocks)
    return tok.encode(doc_text), needles


def _build_lane_prompts(tok, doc_ids: list[int], fn_name: str, n_lanes: int) -> tuple[list[list[int]], list[str]]:
    raw_sufs = []
    q_texts = []
    for lane in range(n_lanes):
        q = (
            f"\n# [Lane {lane:02d}] Question: What exact string does {fn_name}() return? "
            'Reply with ONLY the exact string.\n# Answer: "'
        )
        q_texts.append(q)
        raw_sufs.append(tok.encode(q))
    max_s = max(len(s) for s in raw_sufs)
    pad_id = tok.encode(" ")[0]
    prompts = []
    for s in raw_sufs:
        if len(s) < max_s:
            s = [pad_id] * (max_s - len(s)) + s
        prompts.append(doc_ids + s)
    return prompts, q_texts


async def _run_turn(
    engine: ContinuousBatchEngine,
    tok,
    prompts: list[list[int]],
    queries: list[str],
    *,
    secret: str,
    max_tokens: int = 24,
    label: str = "",
) -> dict:
    loop = asyncio.get_running_loop()
    qs = []
    reqs = []
    for i, (pids, qtxt) in enumerate(zip(prompts, queries)):
        q: asyncio.Queue = asyncio.Queue()
        reqs.append(
            BatchRequest(
                req_id=f"ipc-{label}-{i:02d}",
                prompt_ids=pids,
                query_text=qtxt,
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
                thinking_token_budget=None,
                out_queue=q,
                loop=loop,
                cancelled=threading.Event(),
            )
        )
        qs.append(q)

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for r in reqs:
        engine.submit(r)

    async def _collect(q: asyncio.Queue):
        toks = []
        while True:
            item = await asyncio.wait_for(q.get(), timeout=300.0)
            if item[0] == "tok":
                toks.append(item[1])
            elif item[0] == "done":
                return toks, item[1], item[2]
            elif item[0] == "err":
                raise RuntimeError(f"Engine error: {item[1]}")

    results = await asyncio.gather(*(_collect(q) for q in qs))
    wall_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / 1e9
    snap = engine.metrics_snapshot()
    ckv = snap["convex_kv"]
    ipc = snap["ipc_photon"]

    hits = 0
    ttfts = []
    samples = []
    for toks, _, st in results:
        txt = tok.decode(toks)
        if secret in txt:
            hits += 1
        if len(samples) < 2:
            samples.append(txt[:48])
        ttfts.append(float(st.ttft_ms))

    n_lanes = len(prompts)
    prompt_len = len(prompts[0])
    return {
        "label": label,
        "n_lanes": n_lanes,
        "prompt_tokens": prompt_len,
        "ttft_ms": round(sum(ttfts) / len(ttfts), 1),
        "wall_sec": round(wall_sec, 3),
        "aggregate_tok_s": round(float(ckv["last_aggregate_tps"]), 1),
        "global_kv_mb": round(float(ckv["last_global_kv_mb"]), 2),
        "compression_vs_bf16": round(float(ckv["last_compression_vs_bf16"]), 2),
        "peak_gpu_gb": round(peak_gb, 2),
        "fits_48gb_eco": bool(peak_gb < 42.0),
        "promoted_blocks": list(ckv["last_promoted_blocks"]),
        "needle_hits": hits,
        "needle_total": n_lanes,
        "needle_accuracy": round(hits / max(1, n_lanes), 4),
        "ipc_tier0_hits": int(ipc.get("tier0_hits", 0)),
        "ipc_nvme_hits": int(ipc.get("nvme_hits", 0)),
        "ipc_tokens_skipped": int(ipc.get("tokens_skipped", 0)),
        "ipc_fork_ms": float(ipc.get("last_fork_ms", 0.0)),
        "ipc_nvme_restore_ms": float(ipc.get("last_nvme_restore_ms", 0.0)),
        "ipc_nvme_mb_read": float(ipc.get("nvme_mb_read", 0.0)),
        "ipc_nvme_mb_written": float(ipc.get("nvme_mb_written", 0.0)),
        "sample_outputs": samples,
    }


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Vía 8 IPC-PHOTON on real Inkling-2-Mini 16K")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--target-tokens", type=int, default=16384)
    ap.add_argument("--decode-tokens", type=int, default=24)
    ap.add_argument("--nvme-dir", default="output/photon_ipc/nvme_store_tmp")
    ap.add_argument("--out", default="output/photon_ipc/bench_16k_results.json")
    ap.add_argument("--keep-nvme", action="store_true")
    args = ap.parse_args()

    mx.set_cache_limit(2 * 1024**3)
    mx.clear_cache()

    nvme_path = Path(args.nvme_dir)
    if nvme_path.exists():
        shutil.rmtree(nvme_path)
    nvme_path.mkdir(parents=True, exist_ok=True)

    # Verify 4-Zone Prefix Compiler + Cache-Bust Auditor health on multi-turn sequence
    ledger = AppendOnlyEvidenceLedger()
    ledger.commit("repo-16k", "shared_16k_document")
    z_p1 = FourZonePrefixCompiler.compile(
        model_config={"model": "inkling-2-mini", "kv_mode": "convex"},
        tools=[{"name": "read_file"}],
        system_instruction="Static code assistant.",
        evidence_ledger=ledger,
        volatile_tail="Turn 1: get_alpha_vault_token()",
    )
    z_p2 = FourZonePrefixCompiler.compile(
        model_config={"model": "inkling-2-mini", "kv_mode": "convex"},
        tools=[{"name": "read_file"}],
        system_instruction="Static code assistant.",
        evidence_ledger=ledger,
        volatile_tail="Turn 2: get_beta_cipher_key()",
    )
    audit_rep = CacheBustAuditor.audit(z_p1, z_p2).to_dict()

    model, tok = load_inkling(
        args.model_dir,
        quantize_dense_bits=8,
        quantize_lm_head_bits=8,
        quantize_embed_bits=8,
        quantize_mxfp8_bits=5,
        fuse=True,
    )
    weights_gb = round(mx.get_active_memory() / 1e9, 2)
    doc_ids, needles = _build_3needle_16k_doc(tok, target_tokens=args.target_tokens)
    print(
        f"[ipc_photon] Loaded Inkling-2-Mini | weights={weights_gb} GB | doc_tokens={len(doc_ids)} | 3 needles at 20%/50%/78%",
        flush=True,
    )

    os.environ["APEX_KVA_PREFILL"] = "coda_slide_skip"
    runs = []

    # --- ENGINE 1: Cold Commit -> Warm Tier-0 N=1 -> Warm Tier-0 N=8 ---
    eng1 = ContinuousBatchEngine(
        model,
        tok,
        kv_mode="convex",
        sliding_kv_mode="k8v4",
        max_lanes=16,
        ipc_nvme_dir=str(nvme_path),
        ipc_model_sig="inkling-2-mini-ipc-v1",
    )
    try:
        # Turn 1: Cold N=1 -> Needle Alpha (20%)
        p1, q1 = _build_lane_prompts(tok, doc_ids, needles["alpha"][0], 1)
        r1 = asyncio.run(_run_turn(eng1, tok, p1, q1, secret=needles["alpha"][1], max_tokens=args.decode_tokens, label="turn1_cold_n1_alpha"))
        cold_ttft_ms = r1["ttft_ms"]
        r1["speedup_vs_cold"] = 1.0
        runs.append(r1)
        nvme_disk_mb = _dir_size_mb(nvme_path)
        print(
            f"  [Turn 1 COLD  N=1 Alpha@20%] TTFT={r1['ttft_ms']:8.1f}ms ( 1.00x) | agg={r1['aggregate_tok_s']:5.1f} tok/s | "
            f"peak={r1['peak_gpu_gb']:.2f}GB | NVMe_disk={nvme_disk_mb:.1f}MB | promoted={r1['promoted_blocks']} | needle={r1['needle_hits']}/1",
            flush=True,
        )

        # Turn 2: Warm Tier-0 N=1 -> Needle Beta (50%, NEVER promoted in Turn 1 -> restored from NVMe k8v4!)
        p2, q2 = _build_lane_prompts(tok, doc_ids, needles["beta"][0], 1)
        r2 = asyncio.run(_run_turn(eng1, tok, p2, q2, secret=needles["beta"][1], max_tokens=args.decode_tokens, label="turn2_warm_tier0_n1_beta"))
        r2["speedup_vs_cold"] = round(cold_ttft_ms / max(r2["ttft_ms"], 1e-6), 2)
        runs.append(r2)
        print(
            f"  [Turn 2 WARM  N=1 Beta @50%] TTFT={r2['ttft_ms']:8.1f}ms ({r2['speedup_vs_cold']:5.2f}x) | agg={r2['aggregate_tok_s']:5.1f} tok/s | "
            f"fork={r2['ipc_fork_ms']:.1f}ms (nvme={r2['ipc_nvme_restore_ms']:.1f}ms) | peak={r2['peak_gpu_gb']:.2f}GB | "
            f"promoted={r2['promoted_blocks']} | needle={r2['needle_hits']}/1",
            flush=True,
        )

        # Turn 3: Warm Tier-0 N=8 burst -> Needle Gamma (78%, restored from NVMe k8v4!)
        p3, q3 = _build_lane_prompts(tok, doc_ids, needles["gamma"][0], 8)
        r3 = asyncio.run(_run_turn(eng1, tok, p3, q3, secret=needles["gamma"][1], max_tokens=args.decode_tokens, label="turn3_warm_tier0_n8_gamma"))
        r3["speedup_vs_cold"] = round(cold_ttft_ms / max(r3["ttft_ms"], 1e-6), 2)
        runs.append(r3)
        print(
            f"  [Turn 3 WARM  N=8 Gamma@78%] TTFT={r3['ttft_ms']:8.1f}ms ({r3['speedup_vs_cold']:5.2f}x) | agg={r3['aggregate_tok_s']:5.1f} tok/s | "
            f"fork={r3['ipc_fork_ms']:.1f}ms (nvme={r3['ipc_nvme_restore_ms']:.1f}ms) | peak={r3['peak_gpu_gb']:.2f}GB | "
            f"promoted={r3['promoted_blocks']} | needle={r3['needle_hits']}/8",
            flush=True,
        )
    finally:
        eng1.shutdown()
        del eng1
        gc.collect()
        mx.clear_cache()

    # --- ENGINE 2: Simulated Full Cold Restart (ZERO RAM cache -> reloads Tier-0 + targeted k8v4 from NVMe!) ---
    eng2 = ContinuousBatchEngine(
        model,
        tok,
        kv_mode="convex",
        sliding_kv_mode="k8v4",
        max_lanes=16,
        ipc_nvme_dir=str(nvme_path),
        ipc_model_sig="inkling-2-mini-ipc-v1",
    )
    try:
        # Turn 4: Cold Restart N=1 -> Needle Alpha (20%) straight from NVMe!
        p4, q4 = _build_lane_prompts(tok, doc_ids, needles["alpha"][0], 1)
        r4 = asyncio.run(_run_turn(eng2, tok, p4, q4, secret=needles["alpha"][1], max_tokens=args.decode_tokens, label="turn4_restart_nvme_n1_alpha"))
        r4["speedup_vs_cold"] = round(cold_ttft_ms / max(r4["ttft_ms"], 1e-6), 2)
        runs.append(r4)
        print(
            f"  [Turn 4 NVMe  N=1 Alpha@20%] TTFT={r4['ttft_ms']:8.1f}ms ({r4['speedup_vs_cold']:5.2f}x) | agg={r4['aggregate_tok_s']:5.1f} tok/s | "
            f"nvme_hits={r4['ipc_nvme_hits']} read={r4['ipc_nvme_mb_read']:.1f}MB | peak={r4['peak_gpu_gb']:.2f}GB | "
            f"promoted={r4['promoted_blocks']} | needle={r4['needle_hits']}/1",
            flush=True,
        )

        # Turn 5: Post-Restart Warm N=8 -> Needle Beta (50%)!
        p5, q5 = _build_lane_prompts(tok, doc_ids, needles["beta"][0], 8)
        r5 = asyncio.run(_run_turn(eng2, tok, p5, q5, secret=needles["beta"][1], max_tokens=args.decode_tokens, label="turn5_postrestart_n8_beta"))
        r5["speedup_vs_cold"] = round(cold_ttft_ms / max(r5["ttft_ms"], 1e-6), 2)
        runs.append(r5)
        print(
            f"  [Turn 5 WARM  N=8 Beta @50%] TTFT={r5['ttft_ms']:8.1f}ms ({r5['speedup_vs_cold']:5.2f}x) | agg={r5['aggregate_tok_s']:5.1f} tok/s | "
            f"fork={r5['ipc_fork_ms']:.1f}ms (nvme={r5['ipc_nvme_restore_ms']:.1f}ms) | peak={r5['peak_gpu_gb']:.2f}GB | "
            f"promoted={r5['promoted_blocks']} | needle={r5['needle_hits']}/8",
            flush=True,
        )
    finally:
        eng2.shutdown()
        os.environ.pop("APEX_KVA_PREFILL", None)

    if not args.keep_nvme and nvme_path.exists():
        shutil.rmtree(nvme_path)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "via8_ipc_photon_16k_cold_warm_restart",
        "model": "thinkingmachines/Inkling-2-Mini",
        "weights_gb": weights_gb,
        "doc_tokens": len(doc_ids),
        "nvme_store_mb": nvme_disk_mb,
        "four_zone_cache_bust_audit": audit_rep,
        "total_needle_hits": f"{sum(r['needle_hits'] for r in runs)}/{sum(r['needle_total'] for r in runs)}",
        "runs": runs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSAVED_IPC_PHOTON_BENCH_OK: {out_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
