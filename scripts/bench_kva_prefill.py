#!/usr/bin/env python3
"""Benchmark Clean-Room KVA Split Prefill modes on real Inkling-2-Mini with Track B ParityGate ε_A."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx

from inkling_lab.kva_prefill import prefill_inkling_kva
from inkling_lab.loader import DEFAULT_MODEL_DIR, load_inkling
from inkling_lab.parity_gate import ParityGateThresholds, evaluate_logit_parity


def _build_needle_prompt(tok, target_tokens: int, secret: str) -> tuple[list[int], str]:
    question = (
        "\n# Question: What exact string does get_kva_vault_secret() return? "
        "Reply with ONLY the exact string.\n# Answer: \""
    )
    needle = (
        "\n# CRITICAL CONFIG\n"
        "def get_kva_vault_secret() -> str:\n"
        f"    return \"{secret}\"\n\n"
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
        if i % 25 == 0 and len(tok.encode("\n".join(blocks))) >= target_tokens - 200:
            break
    # Place needle deep in the cold prefix (~35% from start, well outside tail 1024+512!)
    blocks.insert(int(len(blocks) * 0.35), needle)
    return tok.encode("\n".join(blocks) + question), question


def _decode_from_logits(model, tok, caches, first_logits, decode_tokens: int = 16):
    step_logits = [first_logits[:, -1, :]]
    nxt = mx.argmax(first_logits[:, -1, :], axis=-1)
    mx.eval(nxt)
    gen_ids = [int(nxt.item())]
    for _ in range(decode_tokens - 1):
        lg = model(nxt[:, None], cache=caches)
        step_logits.append(lg[:, -1, :])
        nxt = mx.argmax(lg[:, -1, :], axis=-1)
        mx.eval(nxt)
        gen_ids.append(int(nxt.item()))
    stacked = mx.stack(step_logits, axis=1)
    mx.eval(stacked)
    return stacked, gen_ids, tok.decode(gen_ids)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark KVA Split Prefill on real Inkling-2-Mini")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--lengths", default="8192,16384")
    ap.add_argument("--decode-tokens", type=int, default=16)
    ap.add_argument("--out", default="output/photon_kva_prefill/bench_results.json")
    args = ap.parse_args()

    model, tok = load_inkling(
        args.model_dir,
        quantize_dense_bits=8,
        quantize_lm_head_bits=8,
        quantize_embed_bits=8,
        quantize_mxfp8_bits=5,
        fuse=True,
        verbose=True,
    )
    mx.set_cache_limit(2 * 1024**3)
    mx.clear_cache()

    # Warmup small prefill
    wc = model.make_cache(kv_mode="tiered", sliding_kv_mode="k8v4")
    _ = model(mx.array([tok.encode("def f(x): return x + 1")], dtype=mx.int32), cache=wc)
    mx.eval(_)
    del wc
    mx.clear_cache()

    modes = [
        "exact",
        "moe_tail_prune",
        "moe_aggressive_prune",
        "coda_slide_skip",
        "coda_slide_skip_moe4",
        "kva_75_slide_skip",
        "kva_75_corefresh",
    ]
    thresh = ParityGateThresholds()
    results = {}

    for t_len in [int(x.strip()) for x in args.lengths.split(",") if x.strip()]:
        secret = f"KVA-{t_len}-OK9"
        prompt_ids, question = _build_needle_prompt(tok, t_len, secret)
        actual_t = len(prompt_ids)
        print(f"\n=== [KVA Benchmark T={actual_t} | secret={secret}] ===", flush=True)

        ref_logits = None
        ref_sec = None
        row = {"actual_tokens": actual_t, "secret": secret, "modes": {}}

        for mode in modes:
            caches = model.make_cache(kv_mode="tiered", sliding_kv_mode="k8v4")
            logits0, plan, tel = prefill_inkling_kva(
                model,
                prompt_ids,
                caches,
                mode=mode,
                chunk_size=512,
                exact_suffix=512,
                min_prompt=4096,
                tokenizer=tok,
                query_text=question,
            )
            stacked, gen_ids, txt = _decode_from_logits(
                model, tok, caches, logits0, decode_tokens=args.decode_tokens
            )
            del caches
            gc.collect()
            mx.clear_cache()

            prefill_sec = tel["prefill_sec"]
            if mode == "exact":
                ref_logits = stacked
                ref_sec = prefill_sec
                parity_dict = evaluate_logit_parity(ref_logits, stacked, generated_ids=gen_ids, thresholds=thresh).to_dict()
            else:
                parity_dict = evaluate_logit_parity(ref_logits, stacked, generated_ids=gen_ids, thresholds=thresh).to_dict()

            ttft_reduction_pct = round((1.0 - prefill_sec / max(ref_sec, 1e-6)) * 100.0, 2)
            ttft_speedup = round(ref_sec / max(prefill_sec, 1e-6), 3)
            hit = secret in txt
            row["modes"][mode] = {
                "plan": plan.to_dict(),
                "prefill_sec": prefill_sec,
                "prefill_tok_s": round(actual_t / max(prefill_sec, 1e-6), 1),
                "ttft_reduction_pct": ttft_reduction_pct,
                "ttft_speedup_x": ttft_speedup,
                "corefresh_tokens": tel["corefresh_tokens"],
                "needle_hit": hit,
                "text": txt,
                "parity": parity_dict,
            }
            print(
                f"  [{mode:20s}] prefill={prefill_sec:6.3f}s ({ttft_reduction_pct:+6.2f}% TTFT, {ttft_speedup:.2f}x) | "
                f"hit={str(hit):5s} | KL={parity_dict['mean_kl_nats']:.5f} top1={parity_dict['top1_agreement']:.3f} "
                f"conf={parity_dict['confident_top1_agreement']:.3f} PASS={parity_dict['passed']} | {txt[:30]!r}",
                flush=True,
            )
        results[str(t_len)] = row

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": "thinkingmachines/Inkling-2-Mini (48-visit 3-loop MoE)",
        "hardware": "Apple M5 Max · 128 GB (tb)",
        "mlx_version": mx.__version__,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSAVED_KVA_BENCH_OK: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
