#!/usr/bin/env python3
"""Benchmark Hito C: ContinuousBatchEngine(kv_mode="convex") + Auto Byte-Engram Multi-Lane (48 GB Eco-VRAM).

Measures real Inkling-2-Mini across N in [1, 4, 8, 16] concurrent lanes at T=4K and T=16K,
plus a composed Hito B + Hito C run (APEX_KVA_PREFILL=coda_slide_skip + ConvexKV) at N=8, T=16K.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx

from inkling_lab.batch_engine import BatchRequest, ContinuousBatchEngine
from inkling_lab.loader import DEFAULT_MODEL_DIR, load_inkling


def _build_shared_prefix_and_lanes(
    tok,
    target_tokens: int,
    secret: str,
    n_lanes: int,
) -> tuple[list[int], list[list[int]], list[str]]:
    """Build a long shared document prefix with a deep cold needle + N equal-length lane prompts."""
    needle = (
        "\n# CRITICAL CONFIG\n"
        "def get_kva_vault_secret() -> str:\n"
        f'    return "{secret}"\n\n'
    )
    blocks = []
    i = 0
    while True:
        blocks.append(
            f"def compute_shard_{i:04d}(a: int, b: int) -> int:\n"
            f"    val = (a * {(i % 9) + 2}) ^ (b + {(i % 13) + 7})\n"
            f"    return val % 65521\n"
        )
        i += 1
        if i % 25 == 0 and len(tok.encode("\n".join(blocks))) >= target_tokens - 180:
            break
    # Place needle deep in cold region (~30% from start, guaranteed compressed in ConvexKV!)
    blocks.insert(int(len(blocks) * 0.30), needle)
    prefix_text = "\n".join(blocks)
    prefix_ids = tok.encode(prefix_text)

    # Distinct per-lane suffix with identical token length so ContinuousBatchEngine batches all N lanes!
    raw_suffixes = []
    q_texts = []
    for lane in range(n_lanes):
        q = (
            f"\n# [Lane {lane:02d}] Question: What exact string does get_kva_vault_secret() return? "
            'Reply with ONLY the exact string.\n# Answer: "'
        )
        q_texts.append(q)
        raw_suffixes.append(tok.encode(q))

    max_suf = max(len(s) for s in raw_suffixes)
    pad_id = tok.encode(" ")[0]
    prompts = []
    for s in raw_suffixes:
        if len(s) < max_suf:
            s = [pad_id] * (max_suf - len(s)) + s
        prompts.append(prefix_ids + s)
    return prefix_ids, prompts, q_texts


async def _run_burst(
    engine: ContinuousBatchEngine,
    tok,
    prompts: list[list[int]],
    q_texts: list[str],
    *,
    max_tokens: int,
    secret: str,
) -> dict:
    loop = asyncio.get_running_loop()
    queues: list[asyncio.Queue] = []
    reqs: list[BatchRequest] = []
    for i, (pids, qtxt) in enumerate(zip(prompts, q_texts)):
        q: asyncio.Queue = asyncio.Queue()
        req = BatchRequest(
            req_id=f"eco48-L{len(prompts)}-{i:02d}",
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
        queues.append(q)
        reqs.append(req)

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
                raise RuntimeError(f"ContinuousBatchEngine error: {item[1]}")

    results = await asyncio.gather(*(_collect(q) for q in queues))
    wall_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / 1e9
    active_gb = mx.get_active_memory() / 1e9
    snap = engine.metrics_snapshot()["convex_kv"]

    hits = 0
    samples = []
    ttfts = []
    dec_secs = []
    tot_gen = 0
    for toks, reason, st in results:
        text = tok.decode(toks)
        if secret in text:
            hits += 1
        if len(samples) < 2:
            samples.append(text[:48])
        ttfts.append(float(st.ttft_ms))
        dec_secs.append(float(st.decode_sec))
        tot_gen += int(st.generated_tokens)

    n_lanes = len(prompts)
    prompt_len = len(prompts[0])
    # Exact live global KV baseline directly from engine caches (exact visits x H_kv x offset x D x 4B)
    glob_mb = float(snap["last_global_kv_mb"])
    comp_bf16 = float(snap["last_compression_vs_bf16"])
    bf16_glob_mb = glob_mb * comp_bf16
    tiered_glob_mb = bf16_glob_mb / 2.91
    agg_tps = float(snap["last_aggregate_tps"])
    per_lane_tps = agg_tps / max(1, n_lanes)

    return {
        "n_lanes": n_lanes,
        "prompt_tokens": prompt_len,
        "ttft_ms": round(sum(ttfts) / len(ttfts), 1),
        "wall_sec": round(wall_sec, 3),
        "decode_sec": round(max(dec_secs), 3),
        "total_generated_tokens": tot_gen,
        "aggregate_tok_s": round(agg_tps, 1),
        "per_lane_tok_s": round(per_lane_tps, 2),
        "active_gpu_gb": round(active_gb, 2),
        "peak_gpu_gb": round(peak_gb, 2),
        "fits_48gb_eco": bool(peak_gb < 42.0),
        "global_kv_mb": round(glob_mb, 2),
        "bf16_global_kv_mb": round(bf16_glob_mb, 2),
        "tiered_global_kv_mb": round(tiered_glob_mb, 2),
        "compression_vs_bf16": round(bf16_glob_mb / max(glob_mb, 1e-6), 2),
        "compression_vs_tiered": round(tiered_glob_mb / max(glob_mb, 1e-6), 2),
        "promoted_blocks": list(snap["last_promoted_blocks"]),
        "total_promotions": int(snap["total_promotions"]),
        "needle_hits": hits,
        "needle_total": n_lanes,
        "needle_accuracy": round(hits / max(1, n_lanes), 4),
        "sample_outputs": samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Hito C ContinuousBatchEngine(convex) Eco-48GB")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--lengths", default="4096,16384")
    ap.add_argument("--lanes", default="1,4,8,16")
    ap.add_argument("--decode-tokens", type=int, default=24)
    ap.add_argument("--out", default="output/photon_convex_kv/batch_eco48_bench.json")
    args = ap.parse_args()

    mx.set_cache_limit(2 * 1024**3)
    mx.clear_cache()

    model, tok = load_inkling(
        args.model_dir,
        quantize_dense_bits=8,
        quantize_lm_head_bits=8,
        quantize_embed_bits=8,
        quantize_mxfp8_bits=5,
        fuse=True,
    )
    weights_gb = round(mx.get_active_memory() / 1e9, 2)
    print(f"[eco48] Loaded Inkling-2-Mini | weights={weights_gb} GB", flush=True)

    engine = ContinuousBatchEngine(
        model,
        tok,
        kv_mode="convex",
        sliding_kv_mode="k8v4",
        max_lanes=16,
    )

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    lane_counts = [int(x.strip()) for x in args.lanes.split(",") if x.strip()]
    rows = []

    try:
        os.environ.pop("APEX_KVA_PREFILL", None)
        for tgt_len in lengths:
            secret = f"ECO48-{tgt_len}-OK9"
            print(f"\n=== [Hito C ContinuousBatchEngine(convex) | Target T={tgt_len} | secret={secret}] ===", flush=True)
            for n_lanes in lane_counts:
                _, prompts, q_texts = _build_shared_prefix_and_lanes(tok, tgt_len, secret, n_lanes)
                gc.collect()
                mx.clear_cache()
                row = asyncio.run(
                    _run_burst(
                        engine,
                        tok,
                        prompts,
                        q_texts,
                        max_tokens=args.decode_tokens,
                        secret=secret,
                    )
                )
                row["kva_prefill"] = "off"
                rows.append(row)
                print(
                    f"  N={n_lanes:2d} T={row['prompt_tokens']:5d} | "
                    f"TTFT={row['ttft_ms']:7.1f}ms | agg={row['aggregate_tok_s']:6.1f} tok/s "
                    f"({row['per_lane_tok_s']:5.2f}/lane) | "
                    f"globalKV={row['global_kv_mb']:6.1f}MB ({row['compression_vs_bf16']:5.1f}x vs bf16, "
                    f"{row['compression_vs_tiered']:4.1f}x vs tiered) | "
                    f"peak={row['peak_gpu_gb']:5.2f}GB (Eco48={row['fits_48gb_eco']}) | "
                    f"promoted={row['promoted_blocks']} | needle={row['needle_hits']}/{row['needle_total']}",
                    flush=True,
                )
                gc.collect()
                mx.clear_cache()

        # Bonus Composed Hito B + Hito C run: N=8, T=16384 with APEX_KVA_PREFILL=coda_slide_skip
        if 16384 in lengths:
            secret = "ECO48-16384-KVA9"
            print(f"\n=== [Composed Hito B + Hito C: APEX_KVA_PREFILL=coda_slide_skip + ConvexKV | N=8, T=16384] ===", flush=True)
            os.environ["APEX_KVA_PREFILL"] = "coda_slide_skip"
            _, prompts, q_texts = _build_shared_prefix_and_lanes(tok, 16384, secret, 8)
            gc.collect()
            mx.clear_cache()
            row_comp = asyncio.run(
                _run_burst(
                    engine,
                    tok,
                    prompts,
                    q_texts,
                    max_tokens=args.decode_tokens,
                    secret=secret,
                )
            )
            row_comp["kva_prefill"] = "coda_slide_skip"
            rows.append(row_comp)
            print(
                f"  N= 8 T={row_comp['prompt_tokens']:5d} [KVA+Convex] | "
                f"TTFT={row_comp['ttft_ms']:7.1f}ms | agg={row_comp['aggregate_tok_s']:6.1f} tok/s | "
                f"globalKV={row_comp['global_kv_mb']:6.1f}MB ({row_comp['compression_vs_bf16']:5.1f}x vs bf16) | "
                f"peak={row_comp['peak_gpu_gb']:5.2f}GB (Eco48={row_comp['fits_48gb_eco']}) | "
                f"promoted={row_comp['promoted_blocks']} | needle={row_comp['needle_hits']}/{row_comp['needle_total']}",
                flush=True,
            )
            os.environ.pop("APEX_KVA_PREFILL", None)
    finally:
        engine.shutdown()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "hito_c_batch_convex_eco48",
        "model": "thinkingmachines/Inkling-2-Mini",
        "kv_mode": "convex",
        "sliding_kv_mode": "k8v4",
        "weights_gb": weights_gb,
        "decode_tokens": args.decode_tokens,
        "runs": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSAVED_ECO48_BENCH_OK: {out_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
