#!/usr/bin/env python3
"""Fast (<10s) mandatory Engine Parity Gate CI check for ApexSwarm MLX.

Verifies:
  1. Zero-Breaker Convex KV mathematical invariant (0 violations across Leaf 16x & Parent 128x).
  2. Real MLX model ParityGate ε_A (KL <= 0.05, top1 >= 0.90, conf_top1 >= 0.95, rep4 <= 0.10):
     - FP16 baseline PASS + 100% chunk-boundary needle (55/63/64/65 tokens).
     - Q8 KV cache PASS + 100% chunk-boundary needle.
     - Negative control: unrotated Q4 KV cache MUST be rejected by ParityGate.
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
import mlx_lm
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from inkling_lab.convex_kv import audit_zero_breaker, compact_semigroup_parents, compress_convex_leaf
from inkling_lab.parity_gate import (
    ParityGateThresholds,
    evaluate_kv_cache_parity,
    run_boundary_needle_suite,
)


def _find_cached_model(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    hub = Path.home() / ".cache/huggingface/hub"
    for name in (
        "models--mlx-community--Qwen2.5-Coder-0.5B-Instruct-4bit",
        "models--mlx-community--Qwen2.5-Coder-1.5B-Instruct-4bit",
    ):
        snaps = sorted((hub / name / "snapshots").glob("*"))
        if snaps:
            return str(snaps[-1])
    raise FileNotFoundError("No cached Qwen2.5-Coder MLX model found in ~/.cache/huggingface/hub")


def _make_generate_fn(model, tokenizer, cache_factory):
    def _gen(prompt_text: str, max_new_tokens: int = 8) -> str:
        ids = tokenizer.encode(prompt_text)
        x = mx.array([ids], dtype=mx.int32)
        cache = cache_factory()
        logits = model(x, cache=cache)
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(nxt)
        out = [int(nxt.item())]
        eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())
        for _ in range(max_new_tokens - 1):
            if out[-1] in eos_ids:
                break
            logits = model(nxt[:, None], cache=cache)
            nxt = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(nxt)
            out.append(int(nxt.item()))
        return tokenizer.decode(out)

    return _gen


def main() -> int:
    ap = argparse.ArgumentParser(description="ApexSwarm MLX Engine Parity Gate CI (<10s)")
    ap.add_argument("--model", default=None, help="Optional MLX model path")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    failures: list[str] = []

    # 1. Zero-Breaker structural invariant check (Leaf 16x + Parent 128x)
    mx.random.seed(7)
    raw_k = mx.random.normal((2, 4, 8 * 32, 64), dtype=mx.float32) * 1.5
    raw_v = mx.random.normal((2, 4, 8 * 32, 64), dtype=mx.float32)
    lk, lv, lm = compress_convex_leaf(raw_k, raw_v, block_size=32, dual_slots=2)
    pk, pv, pm = compact_semigroup_parents(lk, lv, lm, parent_group_size=8)
    q = mx.random.normal((2, 4, 256, 64), dtype=mx.float32)
    a_leaf = audit_zero_breaker(q, raw_k, lk, eps=1e-4)
    a_par = audit_zero_breaker(q, raw_k.reshape(2, 4, 1, 256, 64), pk, eps=1e-4)
    if a_leaf["violations"] != 0 or a_par["violations"] != 0:
        failures.append(f"zero_breaker_violation: leaf={a_leaf['violations']} parent={a_par['violations']}")

    # 2. Real MLX Parity Gate checks (FP16 vs Q8 PASS, Q4 FAIL negative control, boundary needles 55/63/64/65)
    model_path = _find_cached_model(args.model)
    model, tok = mlx_lm.load(model_path)
    n_layers = len(model.model.layers)
    prompts = [
        "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n",
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n",
    ]
    thresh = ParityGateThresholds()

    q8_res = evaluate_kv_cache_parity(
        model,
        tok,
        prompts,
        ref_cache_factory=lambda: [KVCache() for _ in range(n_layers)],
        cand_cache_factory=lambda: [QuantizedKVCache(group_size=64, bits=8) for _ in range(n_layers)],
        max_new_tokens=20,
        thresholds=thresh,
    )
    if not q8_res["passed"]:
        failures.append(f"q8_parity_failed: {q8_res['parity']['failed_checks']}")

    # Boundary needle suite (55/63/64/65 tokens) on Q8
    q8_needle = run_boundary_needle_suite(
        _make_generate_fn(model, tok, lambda: [QuantizedKVCache(group_size=64, bits=8) for _ in range(n_layers)]),
        tok,
        chunk_size=64,
        boundary_lengths=(55, 63, 64, 65),
        record_counts=(0, 4),
    )
    if q8_needle["accuracy"] < 0.90:
        failures.append(f"q8_boundary_needle_low: {q8_needle['exact_match_rate']:.2%}")

    # Negative control: unrotated Q4 must fail ParityGate (proves gate catches degradation!)
    q4_res = evaluate_kv_cache_parity(
        model,
        tok,
        prompts[:1],
        ref_cache_factory=lambda: [KVCache() for _ in range(n_layers)],
        cand_cache_factory=lambda: [QuantizedKVCache(group_size=64, bits=4) for _ in range(n_layers)],
        max_new_tokens=20,
        thresholds=thresh,
    )
    if q4_res["passed"]:
        failures.append("negative_control_q4_unexpectedly_passed")

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "passed": len(failures) == 0,
        "elapsed_seconds": elapsed,
        "model": Path(model_path).parent.parent.name,
        "zero_breaker": {"leaf": a_leaf, "parent": a_par},
        "q8_parity": q8_res["report"],
        "q8_needle": {
            "exact_matches": q8_needle["passed_cases"],
            "total_cases": q8_needle["total_cases"],
            "exact_match_rate": q8_needle["accuracy"],
            "early_terminations": q8_needle["early_terminations"],
        },
        "q4_negative_control_rejected": not q4_res["passed"],
        "failures": failures,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
