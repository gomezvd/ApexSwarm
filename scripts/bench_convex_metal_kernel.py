#!/usr/bin/env python3
"""Benchmark Vía 6: Fused ConvexKV Metal Kernel vs `_attention_reference` (Micro + Real Inkling-2-Mini E2E)."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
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
from inkling_lab.convex_kv import promote_convex_blocks_for_query
from inkling_lab.kernels import convex_relative_decode_attention
from inkling_lab.layers import _attention_reference, _positions
from inkling_lab.loader import DEFAULT_MODEL_DIR, load_inkling
from inkling_lab.parity_gate import ParityGateThresholds, evaluate_logit_parity


def _bench_kernel_micro() -> list[dict]:
    """Compare 8-visit global attention step latency: `_attention_reference` vs `convex_relative_decode_attention`."""
    Hq, Hkv, D, R = 24, 8, 128, 128
    scale = D ** -0.5
    configs = [
        ("16K_B1", 1, 768, 896, 16384),
        ("16K_B8", 8, 768, 896, 16384),
        ("16K_B16", 16, 768, 896, 16384),
        ("65K_B1", 1, 1088, 1152, 65536),
        ("65K_B8", 8, 1088, 1152, 65536),
        ("65K_B16", 16, 1088, 1152, 65536),
    ]
    rows = []
    for name, B, S, S_cap, q_pos_val in configs:
        mx.random.seed(123)
        q = (mx.random.normal((B, Hq, 1, D)) * 0.4).astype(mx.bfloat16)
        k_arena = (mx.random.normal((B, Hkv, S_cap, D)) * 0.4).astype(mx.bfloat16)
        v_arena = (mx.random.normal((B, Hkv, S_cap, D)) * 0.4).astype(mx.bfloat16)
        lm_vals = [0.0] * 64 + [math.log(256.0)] * min(256, S - 192) + [0.0] * max(0, S - 64 - min(256, S - 192))
        for u in (70, 71, 84, 85):
            if u < len(lm_vals):
                lm_vals[u] = -math.inf
        lm_arena = mx.array(mx.broadcast_to(mx.array(lm_vals + [0.0] * (S_cap - S), dtype=mx.float32)[None, None, :], (B, Hkv, S_cap)))
        pos_list = list(range(64)) + [64 + i * 60 for i in range(S - 128)] + list(range(q_pos_val - 63, q_pos_val + 1))
        key_pos = mx.array(pos_list, dtype=mx.int32)
        q_pos = _positions(q_pos_val, 1)
        rel = (mx.random.normal((B, 1, Hq, R)) * 0.2).astype(mx.bfloat16)
        sinks = (mx.random.normal((B, 1, Hq)) * 0.1).astype(mx.float32)
        mx.eval(q, k_arena, v_arena, lm_arena, key_pos, q_pos, rel, sinks)

        # Verify numerical parity first (fp16 exact + bf16 mean/max)
        ref0 = _attention_reference(
            q, k_arena[:, :, :S, :], v_arena[:, :, :S, :], rel, sinks,
            scale=scale, window=0, query_positions=q_pos, key_positions=key_pos, log_mass=lm_arena[:, :, :S],
        )
        got0 = convex_relative_decode_attention(
            q, k_arena, v_arena, lm_arena, key_pos, rel, sinks,
            scale=scale, q_start_pos=q_pos_val, num_slots=S, window=0,
        )
        mx.eval(ref0, got0)
        max_diff = float(mx.max(mx.abs(ref0.astype(mx.float32) - got0.astype(mx.float32))).item())
        mean_diff = float(mx.mean(mx.abs(ref0.astype(mx.float32) - got0.astype(mx.float32))).item())

        # Warmup
        for _ in range(5):
            r = _attention_reference(
                q, k_arena[:, :, :S, :], v_arena[:, :, :S, :], rel, sinks,
                scale=scale, window=0, query_positions=q_pos, key_positions=key_pos, log_mass=lm_arena[:, :, :S],
            )
            g = convex_relative_decode_attention(
                q, k_arena, v_arena, lm_arena, key_pos, rel, sinks,
                scale=scale, q_start_pos=q_pos_val, num_slots=S, window=0,
            )
            mx.eval(r, g)
        mx.synchronize()

        n_iters = 40
        t0 = time.perf_counter()
        for _ in range(n_iters):
            outs = [
                _attention_reference(
                    q, k_arena[:, :, :S, :], v_arena[:, :, :S, :], rel, sinks,
                    scale=scale, window=0, query_positions=q_pos, key_positions=key_pos, log_mass=lm_arena[:, :, :S],
                )
                for _ in range(8)
            ]
            mx.eval(*outs)
        mx.synchronize()
        ref_8visit_ms = ((time.perf_counter() - t0) / n_iters) * 1000.0

        t1 = time.perf_counter()
        for _ in range(n_iters):
            outs = [
                convex_relative_decode_attention(
                    q, k_arena, v_arena, lm_arena, key_pos, rel, sinks,
                    scale=scale, q_start_pos=q_pos_val, num_slots=S, window=0,
                )
                for _ in range(8)
            ]
            mx.eval(*outs)
        mx.synchronize()
        metal_8visit_ms = ((time.perf_counter() - t1) / n_iters) * 1000.0

        speedup = ref_8visit_ms / max(metal_8visit_ms, 1e-6)
        row = {
            "config": name,
            "B": B,
            "S_active": S,
            "logical_ctx": q_pos_val,
            "ref_8visit_ms": round(ref_8visit_ms, 3),
            "metal_8visit_ms": round(metal_8visit_ms, 3),
            "ref_per_layer_ms": round(ref_8visit_ms / 8.0, 4),
            "metal_per_layer_ms": round(metal_8visit_ms / 8.0, 4),
            "speedup_x": round(speedup, 2),
            "bf16_max_abs_diff": round(max_diff, 5),
            "bf16_mean_abs_diff": round(mean_diff, 6),
        }
        rows.append(row)
        print(
            f"  [Micro {name:7s}] ref_8v={row['ref_8visit_ms']:6.3f}ms -> metal_8v={row['metal_8visit_ms']:6.3f}ms "
            f"({row['speedup_x']:5.2f}x!) | per_layer={row['metal_per_layer_ms']:.4f}ms | bf16_mean_diff={row['bf16_mean_abs_diff']:.6f}",
            flush=True,
        )
    return rows


def _build_16k_prompts(tok, secret: str, n_lanes: int) -> tuple[list[int], list[list[int]], list[str]]:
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
        if i % 25 == 0 and len(tok.encode("\n".join(blocks))) >= 16384 - 180:
            break
    blocks.insert(int(len(blocks) * 0.30), needle)
    prefix_ids = tok.encode("\n".join(blocks))
    raw_sufs, q_texts = [], []
    for lane in range(n_lanes):
        q = (
            f"\n# [Lane {lane:02d}] Question: What exact string does get_kva_vault_secret() return? "
            'Reply with ONLY the exact string.\n# Answer: "'
        )
        q_texts.append(q)
        raw_sufs.append(tok.encode(q))
    max_s = max(len(s) for s in raw_sufs)
    pad_id = tok.encode(" ")[0]
    prompts = [prefix_ids + ([pad_id] * (max_s - len(s)) + s) for s in raw_sufs]
    return prefix_ids, prompts, q_texts


async def _run_engine_decode(engine: ContinuousBatchEngine, tok, prompts, q_texts, secret: str, max_tokens: int) -> dict:
    loop = asyncio.get_running_loop()
    qs, reqs = [], []
    for i, (pids, qtxt) in enumerate(zip(prompts, q_texts)):
        q: asyncio.Queue = asyncio.Queue()
        reqs.append(
            BatchRequest(
                req_id=f"mk-{len(prompts)}-{i:02d}",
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
    for r in reqs:
        engine.submit(r)

    async def _collect(q: asyncio.Queue):
        toks = []
        while True:
            item = await asyncio.wait_for(q.get(), timeout=300.0)
            if item[0] == "tok":
                toks.append(item[1])
            elif item[0] == "done":
                return toks, item[2]
            elif item[0] == "err":
                raise RuntimeError(item[1])

    results = await asyncio.gather(*(_collect(q) for q in qs))
    snap = engine.metrics_snapshot()["convex_kv"]
    hits = sum(1 for toks, _ in results if secret in tok.decode(toks))
    return {
        "n_lanes": len(prompts),
        "aggregate_tok_s": round(float(snap["last_aggregate_tps"]), 1),
        "per_lane_tok_s": round(float(snap["last_aggregate_tps"]) / len(prompts), 2),
        "needle_hits": hits,
        "needle_total": len(prompts),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Vía 6 Fused ConvexKV Metal Kernel")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--out", default="output/photon_convex_metal/bench_results.json")
    args = ap.parse_args()

    print("=== 1. Standalone 8-Visit Global Attention Microbenchmark (Ref vs Fused Metal) ===", flush=True)
    micro_rows = _bench_kernel_micro()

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
    print("\n=== 2. Real Inkling-2-Mini 16K ParityGate ε_A (Metal=0 Ref vs Metal=1 Fused) ===", flush=True)
    secret = "METAL-16K-OK9"
    prefix_ids, prompts1, q_texts1 = _build_16k_prompts(tok, secret, 1)
    suf = prompts1[0][len(prefix_ids) :]

    # Run identical 16K prompt + 16 decode steps under METAL=0 vs METAL=1 to audit ParityGate ε_A
    def _capture_decode_logits(use_metal: str):
        os.environ["APEX_CONVEX_METAL_KERNEL"] = use_metal
        caches = model.make_cache(kv_mode="convex", sliding_kv_mode="k8v4")
        x_pre = mx.array([prefix_ids], dtype=mx.int32)
        for s0 in range(0, len(prefix_ids), 512):
            lg = model(x_pre[:, s0 : min(len(prefix_ids), s0 + 512)], cache=caches)
            mx.eval(lg)
        promote_convex_blocks_for_query(caches, prefix_ids, tok, q_texts1[0], top_k=3, halo_blocks=1)
        lg = model(mx.array([suf], dtype=mx.int32), cache=caches)
        mx.eval(lg)
        step_lgs = [lg[:, -1, :]]
        nxt = mx.argmax(lg[:, -1, :], axis=-1)
        mx.eval(nxt)
        toks = [int(nxt.item())]
        for _ in range(15):
            lg = model(nxt[:, None], cache=caches)
            step_lgs.append(lg[:, -1, :])
            nxt = mx.argmax(lg[:, -1, :], axis=-1)
            mx.eval(nxt)
            toks.append(int(nxt.item()))
        stacked = mx.stack(step_lgs, axis=1)
        mx.eval(stacked)
        del caches
        gc.collect()
        mx.clear_cache()
        return stacked, toks, tok.decode(toks)

    ref_lgs, ref_toks, ref_txt = _capture_decode_logits("0")
    met_lgs, met_toks, met_txt = _capture_decode_logits("1")
    parity = evaluate_logit_parity(ref_lgs, met_lgs, thresholds=ParityGateThresholds(), generated_ids=met_toks)
    parity_dict = parity.to_dict()
    print(
        f"  [ParityGate ε_A] PASS={parity_dict['passed']} | KL={parity_dict['mean_kl_nats']:.6f} nats | "
        f"top1={parity_dict['top1_agreement']:.3f} | conf_top1={parity_dict['confident_top1_agreement']:.3f} | "
        f"exact_text_match={ref_txt == met_txt} | needle={secret in met_txt}",
        flush=True,
    )

    print(f"\n=== 3. Real Inkling-2-Mini 16K End-to-End Decode A/B ({args.decode_tokens} tok/lane, N=1,8,16) ===", flush=True)
    e2e_rows = []
    engine = ContinuousBatchEngine(model, tok, kv_mode="convex", sliding_kv_mode="k8v4", max_lanes=16, enable_prefix_cache=True)
    try:
        for n_lanes in (1, 8, 16):
            _, prompts_n, qs_n = _build_16k_prompts(tok, secret, n_lanes)
            # Prime warm Tier-0 prefix once so A/B isolates pure decode cleanly!
            os.environ["APEX_CONVEX_METAL_KERNEL"] = "0"
            r_ref = asyncio.run(_run_engine_decode(engine, tok, prompts_n, qs_n, secret, args.decode_tokens))
            os.environ["APEX_CONVEX_METAL_KERNEL"] = "1"
            r_met = asyncio.run(_run_engine_decode(engine, tok, prompts_n, qs_n, secret, args.decode_tokens))
            # Re-run Metal=0 warm if n_lanes==1 was cold on first call (so both are warm!)
            if n_lanes == 1:
                os.environ["APEX_CONVEX_METAL_KERNEL"] = "0"
                r_ref = asyncio.run(_run_engine_decode(engine, tok, prompts_n, qs_n, secret, args.decode_tokens))
            gain_pct = ((r_met["aggregate_tok_s"] - r_ref["aggregate_tok_s"]) / max(r_ref["aggregate_tok_s"], 1e-6)) * 100.0
            row = {
                "n_lanes": n_lanes,
                "prompt_tokens": len(prompts_n[0]),
                "decode_tokens": args.decode_tokens,
                "ref_agg_tok_s": r_ref["aggregate_tok_s"],
                "metal_agg_tok_s": r_met["aggregate_tok_s"],
                "ref_per_lane_tok_s": r_ref["per_lane_tok_s"],
                "metal_per_lane_tok_s": r_met["per_lane_tok_s"],
                "e2e_speedup_x": round(r_met["aggregate_tok_s"] / max(r_ref["aggregate_tok_s"], 1e-6), 3),
                "e2e_gain_pct": round(gain_pct, 2),
                "needle_hits": f"{r_met['needle_hits']}/{r_met['needle_total']}",
            }
            e2e_rows.append(row)
            print(
                f"  [E2E N={n_lanes:2d} T={row['prompt_tokens']}] ref={row['ref_agg_tok_s']:6.1f} tok/s -> "
                f"metal={row['metal_agg_tok_s']:6.1f} tok/s ({row['e2e_speedup_x']:.3f}x, {row['e2e_gain_pct']:+.2f}%) | "
                f"needle={row['needle_hits']}",
                flush=True,
            )
    finally:
        engine.shutdown()
        os.environ.pop("APEX_CONVEX_METAL_KERNEL", None)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "via6_convex_metal_kernel",
        "model": "thinkingmachines/Inkling-2-Mini",
        "micro_8visit_attention": micro_rows,
        "parity_gate_16k": {
            "passed": parity_dict["passed"],
            "mean_kl_nats": parity_dict["mean_kl_nats"],
            "top1_agreement": parity_dict["top1_agreement"],
            "confident_top1_agreement": parity_dict["confident_top1_agreement"],
            "exact_text_match": ref_txt == met_txt,
            "needle_hit": secret in met_txt,
        },
        "e2e_inkling_16k_decode": e2e_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSAVED_CONVEX_METAL_BENCH_OK: {out_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
