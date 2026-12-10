#!/usr/bin/env python3
"""Live Single-Stream User-Visible `tok/s` Benchmark for V3 Qwen3.6-35B-A3B + DFlash Engine.

Benchmarks 4 realistic single-user workloads (`python_code`, `json_toolcall`,
`git_diff_refactor`, `technical_prose`) across AR baseline, native `L=16` DFlash,
chained `16+16=32` DFlash, TSD-stretched `L=24/32` DFlash, and MoE-Spec budgets
(`B=20, 24, 32`), optionally plugging into `deltanet_metal.patch_qwen_v3_fast_verify`.

Usage (Phase 2 Live GPU on tb):
    python ApexSwarm/scripts/bench_v3_e2e_visible_tps.py \
        --modes ar_baseline,dflash_L16,dflash_L16_moespec24,dflash_L16_chained32_moespec24 \
        --max-tokens 256 \
        --output ApexSwarm/benchmarks/rd_2026_12_10_v3_e2e_visible_tps.json

Usage (CPU-only Dry-Run):
    python ApexSwarm/scripts/bench_v3_e2e_visible_tps.py --dry-run --output <path>
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from typing import Any

# Ensure ApexSwarm package root resolves ahead of any legacy root inkling_lab
_APEX_ROOT = Path(__file__).resolve().parents[1]
if str(_APEX_ROOT) not in sys.path:
    sys.path.insert(0, str(_APEX_ROOT))

import mlx.core as mx

from inkling_lab.v3_spec_engine import (
    DEFAULT_TARGET_MODEL_DIR,
    SUPPORTED_MODES,
    Qwen36DFlashConfig,
    Qwen36DFlashDrafter,
    SpecDecodeConfig,
    SpecDecodeEngine,
    SyntheticHybridTargetModel,
    find_local_qwen36_dflash_dir,
)

# ---------------------------------------------------------------------------
# 4 Real Single-User Workload Prompts
# ---------------------------------------------------------------------------

BENCHMARK_PROMPTS: dict[str, str] = {
    "python_code": (
        "Write a clean, production-grade Python 3.12 `AsyncTokenBucketLimiter` class "
        "implementing an async token-bucket rate limiter with burst capacity, per-key "
        "isolation, monotonic clock refill, async context manager support, full type "
        "annotations, and two concise pytest-style test functions. Output code directly."
    ),
    "json_toolcall": (
        "Respond ONLY with a valid JSON object containing a `plan_id` string and a "
        "`tool_calls` array of exactly 4 tool invocations for a coding agent diagnosing a "
        "failing pytest suite (`search_code`, `read_file`, `run_tests`, `apply_patch`). "
        "Each item must have keys `id`, `tool_name`, `arguments`, `timeout_ms`, and `priority`."
    ),
    "git_diff_refactor": (
        "Produce a clean unified `git diff` refactoring a Python file `cache_utils.py` "
        "that replaces a naive recursive `fib(n)` and unguarded JSON disk read/write helper "
        "with an iterative `functools.lru_cache` implementation, atomic temp-file writes, "
        "structured logging, and explicit error handling."
    ),
    "technical_prose": (
        "Write a concise, quantitative engineering architecture note explaining the speed "
        "vs. quality trade-offs of speculative decoding (`L=16` vs `L=32` draft blocks), "
        "hybrid GatedDeltaNet + Full-Attention cache rewind, and MoE-Spec expert budgeting "
        "(`B=24` of 256 experts) on unified-memory Apple Silicon."
    ),
}

_MOESPEC_SUFFIX_RE = re.compile(r"^(?P<base>.+)_moespec(?P<budget>\d+)$")


def parse_mode_spec(spec: str) -> tuple[str, int | None]:
    """Parse composite CLI mode strings like `dflash_L16_chained32_moespec24`."""
    raw = spec.strip()
    m = _MOESPEC_SUFFIX_RE.match(raw)
    if m:
        base = m.group("base")
        budget = int(m.group("budget"))
    else:
        base = raw
        budget = None
    if base not in SUPPORTED_MODES:
        raise ValueError(
            f"Unknown mode spec {spec!r} (parsed base={base!r}, budget={budget}); "
            f"supported bases: {SUPPORTED_MODES}"
        )
    return base, budget


def check_text_coherence(text: str, token_ids: list[int]) -> dict[str, Any]:
    """Basic objective coherence & degeneracy guard (empty output or token-loop collapse)."""
    n_tok = len(token_ids)
    if n_tok < 4:
        return {
            "non_empty": bool(text.strip()) or n_tok > 0,
            "char_len": len(text),
            "unique_4gram_ratio": 1.0,
            "is_coherent": n_tok > 0,
        }
    ngrams = [tuple(token_ids[i : i + 4]) for i in range(n_tok - 3)]
    unique_ratio = float(len(set(ngrams))) / float(len(ngrams))
    non_empty = len(text.strip()) > 0
    return {
        "non_empty": non_empty,
        "char_len": len(text),
        "unique_4gram_ratio": round(unique_ratio, 4),
        "is_coherent": non_empty and unique_ratio >= 0.20,
    }


def _collect_hardware_metadata(is_dry_run: bool) -> dict[str, Any]:
    def _cmd(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    ram_raw = _cmd(["sysctl", "-n", "hw.memsize"])
    ram_gb = round(int(ram_raw) / (1024 ** 3), 1) if ram_raw.isdigit() else None
    git_sha = _cmd(["git", "-C", str(_APEX_ROOT), "rev-parse", "--short", "HEAD"])
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "chip": _cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "ram_gb": ram_gb,
        "python_version": platform.python_version(),
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "mlx_default_device": str(mx.default_device()),
        "apexswarm_commit": git_sha,
        "dry_run": bool(is_dry_run),
    }


def _try_load_fast_verify_patcher(enabled: bool):
    if not enabled:
        return None, "disabled_by_flag"
    try:
        from inkling_lab import deltanet_metal  # type: ignore[import-not-found]
    except Exception:
        return None, "deltanet_metal_not_installed"
    patcher = getattr(deltanet_metal, "patch_qwen_v3_fast_verify", None)
    if patcher is None:
        return None, "patch_qwen_v3_fast_verify_missing"
    return patcher, "deltanet_metal.patch_qwen_v3_fast_verify"


class _SyntheticCharTokenizer:
    """Deterministic lightweight tokenizer for `--dry-run` CPU smoke benchmarks."""

    eos_token_id = 0

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size

    def encode(self, text: str) -> list[int]:
        ids = [1 + (b % (self.vocab_size - 2)) for b in text.encode("utf-8")[:48]]
        return ids or [1]

    def decode(self, token_ids: list[int]) -> str:
        chars = [chr(32 + (int(t) % 95)) for t in token_ids]
        return "".join(chars)


def _build_dry_run_bundle() -> tuple[Any, Qwen36DFlashDrafter, Any]:
    """Construct tiny CPU-only synthetic hybrid model + DFlash drafter."""
    mx.random.seed(42)
    target = SyntheticHybridTargetModel(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        full_attention_interval=4,
    )
    dcfg = Qwen36DFlashConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        block_size=16,
        mask_token_id=255,
        target_layer_ids=(1, 3, 5, 6, 7),
        num_target_layers=8,
        rope_scaling=None,
    )
    drafter = Qwen36DFlashDrafter(dcfg)
    mx.eval(target.parameters(), drafter.parameters())
    tokenizer = _SyntheticCharTokenizer(vocab_size=256)
    return target, drafter, tokenizer


def _load_live_models(
    target_path: str,
    dflash_path: str | None,
    *,
    dflash_quant_bits: int | None = None,
) -> tuple[Any, Qwen36DFlashDrafter, Any]:
    from mlx_lm import load as mlx_lm_load

    t0 = time.perf_counter()
    print(f"[bench_v3] Loading target model: {target_path}", flush=True)
    target_model, tokenizer = mlx_lm_load(target_path)
    print(f"[bench_v3] Target loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    resolved_dflash = (
        Path(dflash_path).expanduser()
        if dflash_path is not None
        else find_local_qwen36_dflash_dir()
    )
    if resolved_dflash is None:
        raise FileNotFoundError(
            "Could not locate z-lab/Qwen3.6-35B-A3B-DFlash snapshot; pass --dflash-model explicitly."
        )
    print(f"[bench_v3] Loading DFlash drafter: {resolved_dflash}", flush=True)
    drafter = Qwen36DFlashDrafter.from_pretrained(
        resolved_dflash,
        strict=True,
        quantize_bits=dflash_quant_bits,
    )
    rep = drafter.load_report
    assert rep is not None
    print(
        f"[bench_v3] Drafter loaded in {rep.load_sec:.2f}s "
        f"({rep.num_loaded}/{rep.num_expected} keys, {rep.total_parameters / 1e6:.1f}M params, "
        f"layers={drafter.config.num_hidden_layers}, taps={list(drafter.target_layer_ids)})",
        flush=True,
    )
    return target_model, drafter, tokenizer


def _print_summary_table(aggregates: dict[str, dict[str, Any]]) -> None:
    print("\n=== V3 Single-Stream User-Visible tok/s Summary ===")
    header = (
        f"| {'Mode':<32} | {'Visible tok/s':>13} | {'E2E tok/s':>9} | {'vs AR':>6} | "
        f"{'Avg TPF':>7} | {'Accept%':>7} | {'Draft ms':>8} | {'Verify ms':>9} | "
        f"{'Rewind ms':>9} | {'Parity':>6} |"
    )
    sep = (
        f"|{'-' * 34}|{'-' * 15}|{'-' * 11}|{'-' * 8}|"
        f"{'-' * 9}|{'-' * 9}|{'-' * 10}|{'-' * 11}|"
        f"{'-' * 11}|{'-' * 8}|"
    )
    print(header)
    print(sep)
    for mode_spec, agg in aggregates.items():
        spd = f"{agg['speedup_vs_ar']:.2f}x" if agg.get("speedup_vs_ar") is not None else "n/a"
        par = (
            "100%"
            if agg.get("all_greedy_parity") is True
            else ("DIFF" if agg.get("all_greedy_parity") is False else "n/a")
        )
        print(
            f"| {mode_spec:<32} | {agg['mean_visible_tps']:>13.2f} | {agg['mean_e2e_tps']:>9.2f} | "
            f"{spd:>6} | {agg['mean_avg_tpf']:>7.2f} | {agg['mean_accept_rate'] * 100:>6.1f}% | "
            f"{agg['mean_draft_ms']:>8.2f} | {agg['mean_verify_ms']:>9.2f} | "
            f"{agg['mean_rewind_ms']:>9.2f} | {par:>6} |"
        )


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    mode_specs = [m.strip() for m in args.modes.split(",") if m.strip()]
    parsed_modes = [(spec, *parse_mode_spec(spec)) for spec in mode_specs]

    prompt_names = [p.strip() for p in args.prompts.split(",") if p.strip()]
    for name in prompt_names:
        if name not in BENCHMARK_PROMPTS:
            raise ValueError(
                f"Unknown prompt name {name!r}; choose from {sorted(BENCHMARK_PROMPTS.keys())}"
            )

    prev_device = mx.default_device()
    if args.dry_run:
        mx.set_default_device(mx.cpu)

    try:
        if args.dry_run:
            target_model, drafter, tokenizer = _build_dry_run_bundle()
            fast_patcher, fast_patcher_name = None, "dry_run_cpu_none"
            max_tokens = min(int(args.max_tokens), 32)
            warmup_tokens = min(int(args.warmup_tokens), 4)
        else:
            target_model, drafter, tokenizer = _load_live_models(
                args.target_model,
                args.dflash_model,
                dflash_quant_bits=args.dflash_quant_bits,
            )
            fast_patcher, fast_patcher_name = _try_load_fast_verify_patcher(
                args.enable_fast_verify
            )
            max_tokens = int(args.max_tokens)
            warmup_tokens = int(args.warmup_tokens)

        engine = SpecDecodeEngine(
            target_model,
            drafter=drafter,
            tokenizer=tokenizer,
            fast_verify_patcher=fast_patcher,
        )

        # Warmup pass to compile MLX/Metal graphs cleanly before timing
        if warmup_tokens > 0:
            first_mode_spec, first_base, first_budget = parsed_modes[0]
            warm_cfg = SpecDecodeConfig(
                mode=first_base,
                max_tokens=warmup_tokens,
                moespec_budget=first_budget,
                moespec_backend=args.moespec_backend,
                moespec_min_tokens=args.moespec_min_tokens,
                chain_mode=args.chain_mode,
                rewind_strategy=args.rewind_strategy,
                stop_on_eos=False,
            )
            _ = engine.generate(BENCHMARK_PROMPTS[prompt_names[0]], warm_cfg)

        results_by_mode: dict[str, dict[str, Any]] = {}
        ar_refs: dict[str, list[int]] = {}

        # Run ar_baseline first if present so every other mode gets exact greedy parity vs AR
        ordered_modes = sorted(
            parsed_modes, key=lambda item: (0 if item[1] == "ar_baseline" else 1)
        )

        for mode_spec, base_mode, moespec_budget in ordered_modes:
            per_prompt: dict[str, Any] = {}
            print(
                f"\n[bench_v3] Running mode={mode_spec} (base={base_mode}, "
                f"moespec_budget={moespec_budget}, fast_verify={fast_patcher_name})",
                flush=True,
            )
            for pname in prompt_names:
                prompt_text = BENCHMARK_PROMPTS[pname]
                cfg = SpecDecodeConfig(
                    mode=base_mode,
                    max_tokens=max_tokens,
                    moespec_budget=moespec_budget,
                    moespec_backend=args.moespec_backend,
                    moespec_min_tokens=args.moespec_min_tokens,
                    chain_mode=args.chain_mode,
                    rewind_strategy=args.rewind_strategy,
                    stop_on_eos=not args.dry_run,
                )
                res = engine.generate(
                    prompt_text,
                    cfg,
                    ar_reference_ids=ar_refs.get(pname),
                )
                if base_mode == "ar_baseline" and moespec_budget is None:
                    ar_refs[pname] = list(res.token_ids)
                    res.metrics.greedy_parity_vs_ar = True
                    res.metrics.parity_first_mismatch_idx = None

                coherence = check_text_coherence(res.text, res.token_ids)
                per_prompt[pname] = {
                    "metrics": res.metrics.to_dict(),
                    "coherence": coherence,
                    "preview": res.text[:240],
                }
                print(
                    f"  - {pname:<18}: visible={res.metrics.visible_tps:7.2f} tok/s | "
                    f"tpf={res.metrics.avg_tpf:5.2f} | acc={res.metrics.accept_rate * 100:5.1f}% | "
                    f"draft={res.metrics.draft_ms_avg:5.2f}ms verify={res.metrics.verify_ms_avg:5.2f}ms "
                    f"rewind={res.metrics.rewind_ms_avg:5.2f}ms | "
                    f"toks={res.metrics.generated_visible_tokens} | "
                    f"parity={res.metrics.greedy_parity_vs_ar} | coherent={coherence['is_coherent']}",
                    flush=True,
                )

            results_by_mode[mode_spec] = per_prompt

        # Aggregate summary per mode (in user-requested CLI order)
        aggregates: dict[str, dict[str, Any]] = {}
        ar_mean_tps: float | None = None
        if "ar_baseline" in results_by_mode:
            ar_vals = [
                results_by_mode["ar_baseline"][p]["metrics"]["visible_tps"] for p in prompt_names
            ]
            ar_mean_tps = sum(ar_vals) / max(len(ar_vals), 1)

        for mode_spec, base_mode, moespec_budget in parsed_modes:
            pdict = results_by_mode[mode_spec]
            n = max(len(prompt_names), 1)
            mean_vis = sum(pdict[p]["metrics"]["visible_tps"] for p in prompt_names) / n
            mean_e2e = sum(pdict[p]["metrics"]["e2e_tps"] for p in prompt_names) / n
            mean_tpf = sum(pdict[p]["metrics"]["avg_tpf"] for p in prompt_names) / n
            mean_acc = sum(pdict[p]["metrics"]["accept_rate"] for p in prompt_names) / n
            mean_draft = sum(pdict[p]["metrics"]["draft_ms_avg"] for p in prompt_names) / n
            mean_verify = sum(pdict[p]["metrics"]["verify_ms_avg"] for p in prompt_names) / n
            mean_rewind = sum(pdict[p]["metrics"]["rewind_ms_avg"] for p in prompt_names) / n
            mean_ttft = sum(pdict[p]["metrics"]["ttft_ms"] for p in prompt_names) / n
            parities = [pdict[p]["metrics"]["greedy_parity_vs_ar"] for p in prompt_names]
            all_parity = (
                all(x is True for x in parities)
                if all(x is not None for x in parities)
                else None
            )
            all_coherent = all(pdict[p]["coherence"]["is_coherent"] for p in prompt_names)
            aggregates[mode_spec] = {
                "base_mode": base_mode,
                "moespec_budget": moespec_budget,
                "mean_visible_tps": round(mean_vis, 3),
                "mean_e2e_tps": round(mean_e2e, 3),
                "speedup_vs_ar": (
                    round(mean_vis / ar_mean_tps, 3)
                    if (ar_mean_tps is not None and ar_mean_tps > 0)
                    else None
                ),
                "mean_avg_tpf": round(mean_tpf, 3),
                "mean_accept_rate": round(mean_acc, 4),
                "mean_draft_ms": round(mean_draft, 3),
                "mean_verify_ms": round(mean_verify, 3),
                "mean_rewind_ms": round(mean_rewind, 3),
                "mean_ttft_ms": round(mean_ttft, 3),
                "all_greedy_parity": all_parity,
                "all_coherent": all_coherent,
            }

        _print_summary_table(aggregates)

        payload: dict[str, Any] = {
            "benchmark": "v3_e2e_single_stream_visible_tps",
            "hardware": _collect_hardware_metadata(args.dry_run),
            "config": {
                "target_model": "synthetic_hybrid_cpu" if args.dry_run else str(args.target_model),
                "dflash_model": (
                    "synthetic_dflash_cpu"
                    if args.dry_run
                    else str(args.dflash_model or find_local_qwen36_dflash_dir())
                ),
                "modes": mode_specs,
                "prompts": prompt_names,
                "max_tokens": max_tokens,
                "fast_verify_patcher": fast_patcher_name,
                "rewind_strategy": args.rewind_strategy,
                "chain_mode": args.chain_mode,
                "moespec_backend": args.moespec_backend,
                "moespec_min_tokens": args.moespec_min_tokens,
                "dflash_quant_bits": args.dflash_quant_bits,
            },
            "aggregates": aggregates,
            "per_mode": results_by_mode,
        }

        if args.output:
            out_path = Path(args.output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
            print(f"\n[bench_v3] Saved benchmark JSON -> {out_path}", flush=True)

        return payload
    finally:
        mx.set_default_device(prev_device)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark honest single-stream user-visible tok/s for V3 Qwen3.6 DFlash engine."
    )
    p.add_argument(
        "--target-model",
        type=str,
        default=str(DEFAULT_TARGET_MODEL_DIR),
        help="Path or HF ID of Qwen3.6-35B-A3B 4-bit target model.",
    )
    p.add_argument(
        "--dflash-model",
        type=str,
        default=None,
        help="Path to pretrained or TSD-stretched DFlash checkpoint (auto-detects z-lab cache).",
    )
    p.add_argument(
        "--modes",
        type=str,
        default="ar_baseline,dflash_L16,dflash_L16_moespec24,dflash_L16_chained32_moespec24",
        help="Comma-separated modes (e.g. ar_baseline,dflash_L16,dflash_L16_chained32_moespec24,dflash_L32_tsd_moespec24).",
    )
    p.add_argument(
        "--prompts",
        type=str,
        default="python_code,json_toolcall,git_diff_refactor,technical_prose",
        help="Comma-separated prompt keys to benchmark.",
    )
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--warmup-tokens", type=int, default=16)
    p.add_argument(
        "--enable-fast-verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-attach deltanet_metal.patch_qwen_v3_fast_verify when installed.",
    )
    p.add_argument(
        "--rewind-strategy",
        type=str,
        default="auto",
        choices=("auto", "step_state", "ssm_replay", "snapshot_recommit"),
    )
    p.add_argument(
        "--chain-mode",
        type=str,
        default="noise_refill",
        choices=("noise_refill", "ephemeral_ctx"),
    )
    p.add_argument("--moespec-backend", type=str, default="auto")
    p.add_argument("--moespec-min-tokens", type=int, default=8)
    p.add_argument("--dflash-quant-bits", type=int, default=None)
    p.add_argument(
        "--output",
        type=str,
        default="ApexSwarm/benchmarks/rd_2026_12_10_v3_e2e_visible_tps.json",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run CPU-only smoke validation using a synthetic hybrid model (ZERO GPU).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
