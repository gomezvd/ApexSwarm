"""Real 16-Lane Concurrency + Unseen CodeT Mutant-Kill Benchmark on Apple Silicon MLX GPU."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import KVCache

from .codet_pool import PhotonCodeTPool, SAMPLE_CODET_TASKS, VanillaCodeTPool
from .model import (
    PHOTONUptrainLM,
    cache_active_nbytes,
    cache_allocated_nbytes,
    resolve_default_backbone_path,
    sample_next_tokens,
)


def _make_python_context_ids(tokenizer: Any, context_len: int, n_lanes: int) -> mx.array:
    snippet = (
        "import pytest\n\n"
        "def compute_window_stats(values: list[float], k: int) -> list[float]:\n"
        "    if k <= 0 or k > len(values):\n"
        "        return []\n"
        "    acc = sum(values[:k])\n"
        "    res = [acc / k]\n"
        "    for i in range(k, len(values)):\n"
        "        acc += values[i] - values[i - k]\n"
        "        res.append(acc / k)\n"
        "    return res\n\n"
        "def test_window_stats_edges():\n"
        "    assert compute_window_stats([], 1) == []\n"
        "    assert compute_window_stats([2.0, 4.0, 6.0], 2) == [3.0, 5.0]\n\n"
    )
    toks = tokenizer.encode(snippet)
    reps = (context_len // max(len(toks), 1)) + 2
    base = (toks * reps)[:context_len]
    rows = []
    vocab_sz = int(getattr(tokenizer, "vocab_size", 151936))
    for lane in range(n_lanes):
        row = list(base)
        row[-1] = (row[-1] + lane) % vocab_sz
        rows.append(row)
    return mx.array(rows, dtype=mx.int32)


def benchmark_vanilla_qwen(
    vanilla_model: Any,
    prompt_ids: mx.array,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    n_lanes, ctx_len = prompt_ids.shape
    cache = [KVCache() for _ in range(len(vanilla_model.model.layers))]

    mx.reset_peak_memory()
    mx.synchronize()

    t0 = time.perf_counter()
    logits = vanilla_model(prompt_ids, cache=cache)
    next_tok = sample_next_tokens(logits[:, -1, :], temperature=temperature)
    mx.eval(next_tok, *[c.keys for c in cache], *[c.values for c in cache])
    mx.synchronize()
    prefill_sec = time.perf_counter() - t0

    generated = [next_tok]
    t1 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        step_logits = vanilla_model(next_tok[:, None], cache=cache)
        next_tok = sample_next_tokens(step_logits[:, -1, :], temperature=temperature)
        mx.eval(next_tok)
        generated.append(next_tok)
    mx.synchronize()
    decode_sec = time.perf_counter() - t1

    active_b = cache_active_nbytes(cache)
    alloc_b = cache_allocated_nbytes(cache)
    kv_len = int(cache[0].offset)
    total_new = int(n_lanes * max_new_tokens)
    agg_tps = total_new / max(decode_sec, 1e-9)
    active_mb = active_b / 1e6
    alloc_mb = alloc_b / 1e6
    peak_mb = mx.get_peak_memory() / 1e6

    del cache, generated, logits
    mx.clear_cache()

    return {
        "model": "vanilla_qwen2.5_coder_0.5b_4bit",
        "n_lanes": int(n_lanes),
        "context_len": int(ctx_len),
        "max_new_tokens": int(max_new_tokens),
        "kv_cache_len": kv_len,
        "kv_cache_active_mb": round(active_mb, 4),
        "kv_cache_allocated_mb": round(alloc_mb, 4),
        "prefill_seconds": round(prefill_sec, 5),
        "decode_seconds": round(decode_sec, 5),
        "agg_tok_per_sec": round(agg_tps, 2),
        "tpm_active_tok_s_per_mb": round(agg_tps / max(active_mb, 1e-9), 2),
        "tpm_allocated_tok_s_per_mb": round(agg_tps / max(alloc_mb, 1e-9), 2),
        "peak_memory_mb": round(peak_mb, 2),
    }


def benchmark_photon_recgen(
    photon_model: PHOTONUptrainLM,
    prompt_ids: mx.array,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    n_lanes, ctx_len = prompt_ids.shape
    out = photon_model.generate_batch_recgen(
        prompt_ids=prompt_ids,
        n_lanes=n_lanes,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=42,
    )
    active_mb = out.kv_cache_active_bytes / 1e6
    alloc_mb = out.kv_cache_allocated_bytes / 1e6
    agg_tps = out.agg_tok_per_sec
    peak_mb = out.peak_memory_bytes / 1e6
    mx.clear_cache()

    return {
        "model": "photon_uptrain_v2_recgen",
        "n_lanes": int(n_lanes),
        "context_len": int(ctx_len),
        "max_new_tokens": int(max_new_tokens),
        "meta_context_B": int(photon_model.config.meta_context),
        "n_levels_L": int(photon_model.config.n_levels),
        "kv_cache_len": int(out.kv_cache_len),
        "kv_cache_active_mb": round(active_mb, 4),
        "kv_cache_allocated_mb": round(alloc_mb, 4),
        "prefill_seconds": round(out.prefill_seconds, 5),
        "decode_seconds": round(out.decode_seconds, 5),
        "agg_tok_per_sec": round(agg_tps, 2),
        "tpm_active_tok_s_per_mb": round(agg_tps / max(active_mb, 1e-9), 2),
        "tpm_allocated_tok_s_per_mb": round(agg_tps / max(alloc_mb, 1e-9), 2),
        "peak_memory_mb": round(peak_mb, 2),
    }


def _summarize_codet_reports(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_lanes = sum(r["n_lanes"] for r in reports)
    total_raw_ast = sum(r["raw_ast_valid_count"] for r in reports)
    total_ast = sum(r["ast_valid_count"] for r in reports)
    total_pass = sum(r["passing_count"] for r in reports)
    total_edges = sum(r["unique_edge_cases_count"] for r in reports)
    total_killed = sum(r["mutants_killed"] for r in reports)
    total_mutants = sum(r["mutants_total"] for r in reports)
    tot_decode_s = sum(r["recgen_stats"]["decode_seconds"] for r in reports)
    tot_prefill_s = sum(r["recgen_stats"]["prefill_seconds"] for r in reports)
    tot_wall_s = sum(r["recgen_stats"]["wall_seconds"] for r in reports)
    avg_kv_mb = sum(r["recgen_stats"]["kv_cache_active_mb"] for r in reports) / max(len(reports), 1)
    max_peak_mb = max((r["recgen_stats"]["peak_memory_mb"] for r in reports), default=0.0)
    tot_gen_toks = sum(r["recgen_stats"]["total_new_tokens"] for r in reports)

    return {
        "tasks_evaluated": len(reports),
        "total_lanes": total_lanes,
        "total_raw_ast_valid": total_raw_ast,
        "raw_ast_valid_rate": round(total_raw_ast / max(total_lanes, 1), 4),
        "total_ast_valid": total_ast,
        "ast_valid_rate": round(total_ast / max(total_lanes, 1), 4),
        "total_passing": total_pass,
        "passing_rate": round(total_pass / max(total_lanes, 1), 4),
        "total_unique_edge_cases": total_edges,
        "mutants_killed": total_killed,
        "mutants_total": total_mutants,
        "mutant_kill_rate": round(total_killed / max(total_mutants, 1), 4),
        "total_prefill_seconds": round(tot_prefill_s, 4),
        "total_decode_seconds": round(tot_decode_s, 4),
        "total_wall_seconds": round(tot_wall_s, 4),
        "avg_agg_tok_per_sec": round(tot_gen_toks / max(tot_decode_s, 1e-9), 1),
        "avg_kv_cache_active_mb": round(avg_kv_mb, 4),
        "max_peak_memory_mb": round(max_peak_mb, 1),
        "per_task": reports,
    }


def run_benchmark(
    checkpoint_dir: Path,
    output_path: Path,
    lanes_list: Sequence[int] = (1, 4, 8, 16),
    contexts: Sequence[int] = (512, 1024, 2048),
    max_new_tokens: int = 64,
    codet_new_tokens: int = 48,
    codet_temperature: float = 0.45,
) -> Dict[str, Any]:
    print(f"[Bench] Loading PHOTON-Uptrain v2 checkpoint from {checkpoint_dir}", flush=True)
    photon_model, tokenizer = PHOTONUptrainLM.from_checkpoint(checkpoint_dir)
    backbone_path = photon_model.config.backbone_path or resolve_default_backbone_path()

    warm_ids = _make_python_context_ids(tokenizer, 64, 2)
    _ = benchmark_photon_recgen(photon_model, warm_ids, max_new_tokens=16)

    photon_rows: List[Dict[str, Any]] = []
    for ctx in contexts:
        for n in lanes_list:
            ids = _make_python_context_ids(tokenizer, ctx, n)
            row = benchmark_photon_recgen(photon_model, ids, max_new_tokens=max_new_tokens)
            photon_rows.append(row)
            print(
                f"  [PHOTON] N={n:2d} T={ctx:4d} | KV_act={row['kv_cache_active_mb']:7.3f} MB "
                f"(len={row['kv_cache_len']:3d}) | {row['agg_tok_per_sec']:8.1f} tok/s | "
                f"TPM={row['tpm_active_tok_s_per_mb']:8.1f} tok/s/MB | peak={row['peak_memory_mb']:.0f} MB",
                flush=True,
            )

    print(
        f"[Bench] Running 16-lane PhotonCodeTPool sandbox evaluation on {len(SAMPLE_CODET_TASKS)} unseen tasks...",
        flush=True,
    )
    pool = PhotonCodeTPool(photon_model, tokenizer, sandbox_timeout=3.0)
    codet_reports: List[Dict[str, Any]] = []
    for idx, task in enumerate(SAMPLE_CODET_TASKS):
        rep = pool.generate_and_verify(
            task,
            n_lanes=16,
            max_new_tokens=codet_new_tokens,
            temperature=codet_temperature,
            top_p=0.90,
            top_k=28,
            seed=100 + idx,
        )
        d = rep.to_dict()
        codet_reports.append(d)
        print(
            f"  [PHOTON CodeT] {task.name:24s} | AST={rep.ast_valid_count:2d}/16 "
            f"| PASS={rep.passing_count:2d}/16 | edges={len(rep.unique_edge_cases):2d} "
            f"| mutants={rep.mutants_killed}/{rep.mutants_total} "
            f"| dec={rep.recgen_stats['decode_seconds']:.3f}s ({rep.recgen_stats['agg_tok_per_sec']:.1f} tok/s)",
            flush=True,
        )

    del pool, photon_model
    gc.collect()
    mx.clear_cache()

    print(f"[Bench] Loading Vanilla Qwen2.5-Coder-0.5B-Instruct-4bit: {backbone_path}", flush=True)
    vanilla_model, _ = mlx_lm.load(backbone_path)
    _ = benchmark_vanilla_qwen(vanilla_model, warm_ids, max_new_tokens=16)

    vanilla_rows: List[Dict[str, Any]] = []
    for ctx in contexts:
        for n in lanes_list:
            ids = _make_python_context_ids(tokenizer, ctx, n)
            row = benchmark_vanilla_qwen(vanilla_model, ids, max_new_tokens=max_new_tokens)
            vanilla_rows.append(row)
            print(
                f"  [VANILLA] N={n:2d} T={ctx:4d} | KV_act={row['kv_cache_active_mb']:7.3f} MB "
                f"(len={row['kv_cache_len']:4d}) | {row['agg_tok_per_sec']:8.1f} tok/s | "
                f"TPM={row['tpm_active_tok_s_per_mb']:8.1f} tok/s/MB | peak={row['peak_memory_mb']:.0f} MB",
                flush=True,
            )

    print(
        f"[Bench] Running 16-lane VanillaCodeTPool head-to-head on the same {len(SAMPLE_CODET_TASKS)} unseen tasks...",
        flush=True,
    )
    vpool = VanillaCodeTPool(vanilla_model, tokenizer, sandbox_timeout=3.0)
    vanilla_codet_reports: List[Dict[str, Any]] = []
    for idx, task in enumerate(SAMPLE_CODET_TASKS):
        rep = vpool.generate_and_verify(
            task,
            n_lanes=16,
            max_new_tokens=codet_new_tokens,
            temperature=codet_temperature,
            top_p=0.90,
            top_k=28,
            seed=100 + idx,
        )
        d = rep.to_dict()
        vanilla_codet_reports.append(d)
        print(
            f"  [VANILLA CodeT] {task.name:23s} | AST={rep.ast_valid_count:2d}/16 "
            f"| PASS={rep.passing_count:2d}/16 | edges={len(rep.unique_edge_cases):2d} "
            f"| mutants={rep.mutants_killed}/{rep.mutants_total} "
            f"| dec={rep.recgen_stats['decode_seconds']:.3f}s ({rep.recgen_stats['agg_tok_per_sec']:.1f} tok/s)",
            flush=True,
        )

    del vpool, vanilla_model
    gc.collect()
    mx.clear_cache()

    p_map = {(r["n_lanes"], r["context_len"]): r for r in photon_rows}
    v_map = {(r["n_lanes"], r["context_len"]): r for r in vanilla_rows}
    comparisons: List[Dict[str, Any]] = []
    for ctx in contexts:
        for n in lanes_list:
            pr = p_map[(n, ctx)]
            vr = v_map[(n, ctx)]
            comparisons.append(
                {
                    "n_lanes": n,
                    "context_len": ctx,
                    "photon_kv_active_mb": pr["kv_cache_active_mb"],
                    "vanilla_kv_active_mb": vr["kv_cache_active_mb"],
                    "kv_compression_active_x": round(
                        vr["kv_cache_active_mb"] / max(pr["kv_cache_active_mb"], 1e-9), 2
                    ),
                    "photon_kv_allocated_mb": pr["kv_cache_allocated_mb"],
                    "vanilla_kv_allocated_mb": vr["kv_cache_allocated_mb"],
                    "kv_compression_allocated_x": round(
                        vr["kv_cache_allocated_mb"] / max(pr["kv_cache_allocated_mb"], 1e-9), 2
                    ),
                    "photon_agg_tok_s": pr["agg_tok_per_sec"],
                    "vanilla_agg_tok_s": vr["agg_tok_per_sec"],
                    "throughput_speedup_x": round(
                        pr["agg_tok_per_sec"] / max(vr["agg_tok_per_sec"], 1e-9), 2
                    ),
                    "photon_tpm_active": pr["tpm_active_tok_s_per_mb"],
                    "vanilla_tpm_active": vr["tpm_active_tok_s_per_mb"],
                    "tpm_gain_active_x": round(
                        pr["tpm_active_tok_s_per_mb"] / max(vr["tpm_active_tok_s_per_mb"], 1e-9), 2
                    ),
                    "photon_peak_memory_mb": pr["peak_memory_mb"],
                    "vanilla_peak_memory_mb": vr["peak_memory_mb"],
                }
            )

    train_summary: Dict[str, Any] = {}
    train_log_path = checkpoint_dir / "train_log.json"
    if train_log_path.exists():
        tl = json.loads(train_log_path.read_text(encoding="utf-8"))
        train_summary = {
            "steps_completed": tl.get("hyperparams", {}).get("steps_completed"),
            "best_val_step": tl.get("hyperparams", {}).get("best_val_step"),
            "total_tokens_seen": tl.get("total_tokens_seen"),
            "total_train_seconds": tl.get("total_train_seconds"),
            "trainable_params": tl.get("trainable_params"),
            "checkpoint_size_mb": tl.get("checkpoint_size_mb"),
            "peak_memory_mb": tl.get("peak_memory_mb"),
            "convergence_summary": tl.get("convergence_summary", {}),
        }

    photon_codet_summary = _summarize_codet_reports(codet_reports)
    vanilla_codet_summary = _summarize_codet_reports(vanilla_codet_reports)

    results = {
        "benchmark": "PHOTON-Uptrain v2 16-Lane Concurrent RecGen vs Vanilla Qwen2.5-Coder-0.5B",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "machine": platform.machine(),
        "device": str(mx.default_device()),
        "mlx_version": mx.__version__,
        "backbone": backbone_path,
        "checkpoint_dir": str(checkpoint_dir),
        "max_new_tokens": max_new_tokens,
        "codet_new_tokens": codet_new_tokens,
        "codet_temperature": codet_temperature,
        "training_summary": train_summary,
        "concurrency_grid": {
            "photon_recgen": photon_rows,
            "vanilla_qwen": vanilla_rows,
            "comparisons": comparisons,
        },
        "codet_16lane_sandbox": photon_codet_summary,
        "codet_16lane_vanilla_baseline": vanilla_codet_summary,
        "codet_head_to_head": {
            "photon_ast_valid_rate": photon_codet_summary["ast_valid_rate"],
            "vanilla_ast_valid_rate": vanilla_codet_summary["ast_valid_rate"],
            "photon_passing_rate": photon_codet_summary["passing_rate"],
            "vanilla_passing_rate": vanilla_codet_summary["passing_rate"],
            "photon_mutant_kill_rate": photon_codet_summary["mutant_kill_rate"],
            "vanilla_mutant_kill_rate": vanilla_codet_summary["mutant_kill_rate"],
            "photon_mutants_killed": f"{photon_codet_summary['mutants_killed']}/{photon_codet_summary['mutants_total']}",
            "vanilla_mutants_killed": f"{vanilla_codet_summary['mutants_killed']}/{vanilla_codet_summary['mutants_total']}",
            "photon_decode_seconds": photon_codet_summary["total_decode_seconds"],
            "vanilla_decode_seconds": vanilla_codet_summary["total_decode_seconds"],
            "decode_speedup_x": round(
                vanilla_codet_summary["total_decode_seconds"]
                / max(photon_codet_summary["total_decode_seconds"], 1e-9),
                2,
            ),
            "photon_wall_seconds": photon_codet_summary["total_wall_seconds"],
            "vanilla_wall_seconds": vanilla_codet_summary["total_wall_seconds"],
            "photon_avg_kv_mb": photon_codet_summary["avg_kv_cache_active_mb"],
            "vanilla_avg_kv_mb": vanilla_codet_summary["avg_kv_cache_active_mb"],
            "kv_compression_codet_x": round(
                vanilla_codet_summary["avg_kv_cache_active_mb"]
                / max(photon_codet_summary["avg_kv_cache_active_mb"], 1e-9),
                2,
            ),
            "photon_max_peak_mb": photon_codet_summary["max_peak_memory_mb"],
            "vanilla_max_peak_mb": vanilla_codet_summary["max_peak_memory_mb"],
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[Bench] Saved results to {output_path}", flush=True)
    print(f"[Bench] CodeT Head-to-Head: {json.dumps(results['codet_head_to_head'], indent=2)}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="16-Lane Concurrency + CodeT Benchmark for PHOTON-Uptrain v2")
    parser.add_argument("--checkpoint-dir", type=str, default="output/photon_uptrain")
    parser.add_argument("--output", type=str, default="output/photon_uptrain/bench_results.json")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--codet-new-tokens", type=int, default=48)
    parser.add_argument("--codet-temperature", type=float, default=0.45)
    args = parser.parse_args()

    run_benchmark(
        checkpoint_dir=Path(args.checkpoint_dir),
        output_path=Path(args.output),
        max_new_tokens=args.max_new_tokens,
        codet_new_tokens=args.codet_new_tokens,
        codet_temperature=args.codet_temperature,
    )


if __name__ == "__main__":
    main()
