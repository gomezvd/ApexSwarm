#!/usr/bin/env python3
"""Real E2E validation of ConvexHierarchicalKVCache on thinkingmachines/Inkling-2-Mini (NoPE global layers).

Compares on real long-context needle prompts (e.g. T=4096 & T=16384):
  1. `tiered` (current production MLX baseline: p0/p1=k4v4H, pre/p2/coda=k8v4H)
  2. `tiered_convex` (p0/p1=ConvexHierarchicalKVCache G=16 NoPE, pre/p2/coda=k8v4H)
  3. `convex` cold-only (all 12 global visits use ConvexHierarchicalKVCache G=16 NoPE)
  4. `convex` + Track A ByteEngramIndex -> promote_convex_blocks_for_query() selective leaf unpack!

Evaluates every mode with Track B ParityGate ε_A (KL, top1, conf_top1, 4-gram rep), global KV MB,
compression ratio vs bf16/tiered, decode tok/s, and exact needle answer match.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx

from inkling_lab.convex_kv import ConvexHierarchicalKVCache, promote_convex_blocks_for_query
from inkling_lab.loader import DEFAULT_MODEL_DIR, load_inkling
from inkling_lab.parity_gate import ParityGateThresholds, evaluate_logit_parity


def _cache_kv_bytes(caches) -> tuple[int, int]:
    """Return (global_kv_bytes, total_kv_bytes) across all 48 Inkling CacheList visits."""
    glob_b = 0
    tot_b = 0
    for cl in caches:
        kv = cl.caches[0]
        if isinstance(kv, ConvexHierarchicalKVCache):
            b = kv.active_nbytes
            glob_b += b
        elif hasattr(kv, "nbytes"):
            b = int(kv.nbytes)
            if not hasattr(kv, "max_size"):
                glob_b += b
        elif getattr(kv, "keys", None) is not None:
            b = int(kv.keys.nbytes + kv.values.nbytes)
            if not hasattr(kv, "max_size"):
                glob_b += b
        else:
            b = 0
        tot_b += b
    return glob_b, tot_b


def _build_needle_prompt(tok, target_tokens: int, secret: str) -> tuple[list[int], str]:
    question = (
        "\n# Question: What exact string does get_helios_vault_token() return? "
        "Reply with ONLY the exact token string.\n# Answer: \""
    )
    needle = (
        "\n# CRITICAL DEPLOYMENT SECRET\n"
        "def get_helios_vault_token() -> str:\n"
        f"    return \"{secret}\"\n\n"
    )
    blocks = []
    i = 0
    while True:
        blocks.append(
            f"def compute_metric_{i:04d}(x: int, y: int) -> int:\n"
            f"    acc = (x * {(i % 11) + 3}) ^ (y + {(i % 17) + 5})\n"
            f"    return acc % 65521\n"
        )
        i += 1
        if i % 20 == 0:
            est = len(tok.encode("\n".join(blocks)))
            if est >= target_tokens - 160:
                break
    mid = len(blocks) // 2
    blocks.insert(mid, needle)
    full_text = "\n".join(blocks) + question
    return tok.encode(full_text), question


def _run_mode(
    model,
    tok,
    prompt_ids: list[int],
    question: str,
    *,
    kv_mode: str,
    promote_engram: bool = False,
    decode_tokens: int = 16,
    chunk_size: int = 512,
):
    caches = model.make_cache(kv_mode=kv_mode, sliding_kv_mode="k8v4")
    x = mx.array([prompt_ids], dtype=mx.int32)
    t_pre0 = time.perf_counter()
    logits = None
    for s0 in range(0, len(prompt_ids), chunk_size):
        s1 = min(len(prompt_ids), s0 + chunk_size)
        logits = model(x[:, s0:s1], cache=caches)
        mx.eval(logits)
    mx.synchronize()
    prefill_sec = time.perf_counter() - t_pre0

    promoted_bids: list[int] = []
    if promote_engram:
        promoted_bids = promote_convex_blocks_for_query(
            caches, prompt_ids, tok, question, top_k=2, halo_blocks=1
        )
        # Re-evaluate the final prompt token against the newly promoted Tier-0 blocks!
        for cl in caches:
            kv = cl.caches[0]
            if hasattr(kv, "trim"):
                kv.trim(1)
        # Note: conv_states stay clean on 1-token re-eval only if we step cleanly; to keep conv exact,
        # promote BEFORE the final 64-token question chunk instead!

    t_dec0 = time.perf_counter()
    step_logits = [logits[:, -1, :]]
    nxt = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(nxt)
    gen_ids = [int(nxt.item())]
    for _ in range(decode_tokens - 1):
        lg = model(nxt[:, None], cache=caches)
        step_logits.append(lg[:, -1, :])
        nxt = mx.argmax(lg[:, -1, :], axis=-1)
        mx.eval(nxt)
        gen_ids.append(int(nxt.item()))
    mx.synchronize()
    decode_sec = time.perf_counter() - t_dec0
    stacked = mx.stack(step_logits, axis=1)
    mx.eval(stacked)
    glob_b, tot_b = _cache_kv_bytes(caches)
    text = tok.decode(gen_ids)
    del caches
    mx.clear_cache()
    return {
        "logits": stacked,
        "gen_ids": gen_ids,
        "text": text,
        "global_kv_mb": round(glob_b / 1e6, 3),
        "total_kv_mb": round(tot_b / 1e6, 3),
        "prefill_sec": round(prefill_sec, 3),
        "decode_tok_s": round(decode_tokens / max(decode_sec, 1e-6), 2),
        "promoted_blocks": promoted_bids,
    }


def _run_mode_two_phase_engram(
    model,
    tok,
    prompt_ids: list[int],
    question: str,
    *,
    kv_mode: str = "convex",
    decode_tokens: int = 16,
    chunk_size: int = 512,
):
    """Prefill document body -> Track A ByteEngramIndex promotes needle blocks -> prefill question cleanly (exact conv states!)."""
    q_ids = tok.encode(question)
    split_idx = max(chunk_size, len(prompt_ids) - len(q_ids))
    caches = model.make_cache(kv_mode=kv_mode, sliding_kv_mode="k8v4")
    x = mx.array([prompt_ids], dtype=mx.int32)
    t_pre0 = time.perf_counter()
    for s0 in range(0, split_idx, chunk_size):
        s1 = min(split_idx, s0 + chunk_size)
        lg = model(x[:, s0:s1], cache=caches)
        mx.eval(lg)
    promoted_bids = promote_convex_blocks_for_query(
        caches, prompt_ids[:split_idx], tok, question, top_k=2, halo_blocks=1
    )
    logits = model(x[:, split_idx:], cache=caches)
    mx.eval(logits)
    mx.synchronize()
    prefill_sec = time.perf_counter() - t_pre0

    t_dec0 = time.perf_counter()
    step_logits = [logits[:, -1, :]]
    nxt = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(nxt)
    gen_ids = [int(nxt.item())]
    for _ in range(decode_tokens - 1):
        lg = model(nxt[:, None], cache=caches)
        step_logits.append(lg[:, -1, :])
        nxt = mx.argmax(lg[:, -1, :], axis=-1)
        mx.eval(nxt)
        gen_ids.append(int(nxt.item()))
    mx.synchronize()
    decode_sec = time.perf_counter() - t_dec0
    stacked = mx.stack(step_logits, axis=1)
    mx.eval(stacked)
    glob_b, tot_b = _cache_kv_bytes(caches)
    text = tok.decode(gen_ids)
    del caches
    mx.clear_cache()
    return {
        "logits": stacked,
        "gen_ids": gen_ids,
        "text": text,
        "global_kv_mb": round(glob_b / 1e6, 3),
        "total_kv_mb": round(tot_b / 1e6, 3),
        "prefill_sec": round(prefill_sec, 3),
        "decode_tok_s": round(decode_tokens / max(decode_sec, 1e-6), 2),
        "promoted_blocks": promoted_bids,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Real Inkling-2-Mini ConvexKV + ParityGate E2E Validation")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--lengths", default="4096,16384", help="Comma-separated target prompt lengths")
    ap.add_argument("--decode-tokens", type=int, default=16)
    ap.add_argument("--out", default="output/photon_convex_kv/inkling_e2e_parity.json")
    args = ap.parse_args()

    print(f"[Inkling-E2E] Loading real Inkling-2-Mini from {args.model_dir}...", flush=True)
    model, tok = load_inkling(
        args.model_dir,
        quantize_dense_bits=8,
        quantize_lm_head_bits=8,
        quantize_embed_bits=8,
        quantize_mxfp8_bits=5,
        fuse=True,
        verbose=True,
    )
    mx.clear_cache()
    active_gb = round(mx.get_active_memory() / 1e9, 2)
    print(f"[Inkling-E2E] Model loaded: active_mem={active_gb} GB", flush=True)

    thresh = ParityGateThresholds()
    results_by_len = {}
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]

    for t_len in lengths:
        secret = f"HLS-{t_len}-ZBK"
        prompt_ids, question = _build_needle_prompt(tok, t_len, secret)
        actual_t = len(prompt_ids)
        bf16_global_mb = round(12 * 1 * 4 * actual_t * 128 * 2 * 2 / 1e6, 2)
        print(f"\n=== [T={actual_t} tokens | secret={secret} | bf16_global={bf16_global_mb} MB] ===", flush=True)

        ref = _run_mode(model, tok, prompt_ids, question, kv_mode="tiered", decode_tokens=args.decode_tokens)
        tc = _run_mode(model, tok, prompt_ids, question, kv_mode="tiered_convex", decode_tokens=args.decode_tokens)
        cold = _run_mode(model, tok, prompt_ids, question, kv_mode="convex", decode_tokens=args.decode_tokens)
        eng = _run_mode_two_phase_engram(model, tok, prompt_ids, question, kv_mode="convex", decode_tokens=args.decode_tokens)

        row = {
            "actual_tokens": actual_t,
            "secret": secret,
            "bf16_global_12l_mb": bf16_global_mb,
            "tiered_ref": {
                "text": ref["text"],
                "needle_hit": secret in ref["text"],
                "global_kv_mb": ref["global_kv_mb"],
                "total_kv_mb": ref["total_kv_mb"],
                "compression_vs_bf16": round(bf16_global_mb / max(ref["global_kv_mb"], 1e-6), 2),
                "prefill_sec": ref["prefill_sec"],
                "decode_tok_s": ref["decode_tok_s"],
            },
        }
        for label, cand in [("tiered_convex", tc), ("convex_cold", cold), ("convex_engram_unpack", eng)]:
            p_rep = evaluate_logit_parity(ref["logits"], cand["logits"], generated_ids=cand["gen_ids"], thresholds=thresh)
            row[label] = {
                "text": cand["text"],
                "needle_hit": secret in cand["text"],
                "global_kv_mb": cand["global_kv_mb"],
                "total_kv_mb": cand["total_kv_mb"],
                "compression_vs_bf16": round(bf16_global_mb / max(cand["global_kv_mb"], 1e-6), 2),
                "compression_vs_tiered": round(ref["global_kv_mb"] / max(cand["global_kv_mb"], 1e-6), 2),
                "prefill_sec": cand["prefill_sec"],
                "decode_tok_s": cand["decode_tok_s"],
                "promoted_blocks": cand["promoted_blocks"],
                "parity": p_rep.to_dict(),
            }
            print(
                f"  [{label:20s}] hit={str(row[label]['needle_hit']):5s} | glob={cand['global_kv_mb']:6.2f}MB ({row[label]['compression_vs_bf16']:5.1f}x bf16, {row[label]['compression_vs_tiered']:4.1f}x tiered) "
                f"| KL={p_rep.mean_kl_nats:.5f} top1={p_rep.top1_agreement:.3f} conf={p_rep.confident_top1_agreement:.3f} pass={p_rep.passed} | {cand['decode_tok_s']} tok/s | {cand['text'][:32]!r}",
                flush=True,
            )
        results_by_len[str(t_len)] = row

    out_path = root_out = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": "thinkingmachines/Inkling-2-Mini (MLX 48-visit 3-loop NoPE)",
        "hardware": "Apple M5 Max · 128 GB (tb)",
        "mlx_version": mx.__version__,
        "model_active_gb": active_gb,
        "results": results_by_len,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSAVED_INKLING_E2E_OK: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
