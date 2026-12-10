#!/usr/bin/env python3
"""Train and benchmark a real 4-layer BF16 ShallowTSDBlockDrafter (L=24 & L=32) on Qwen4/Qwen3.6-35B-A3B.

Pipeline (memory-safe <= 24 GB peak GPU RAM on Apple M5 Max):
  Stage 1: Collect real greedy on-policy rollouts from live `:18970` (`Qwen4-35B-A3B`)
           across 4 domains (Python/MLX code, JSON/tool-calls, unified diffs, reasoning/SQL/bash)
           with a strict disjoint train/eval prompt split.
  Stage 2: Single-load `qwen3.6-35b-a3b-4bit` (19.5 GB, matching 256E/40L/D=2048/V=248320
           topology; guarded by >= 28 GB free+inactive RAM check):
             - Generate additional pure on-policy greedy rollouts (train + strictly held-out eval)
             - Extract real 4-layer hidden taps `[9, 19, 29, 39]` + top-16 teacher logits
             - Export frozen target `embed_tokens` + 4-bit `lm_head`
             - Immediately unload target model (`mx.clear_cache()` -> 0 GB)
  Stage 3: Train 4-layer BF16 `ShallowTSDBlockDrafter` (`L=24` & `L=32` mixed curriculum)
           with canonical `compute_tsd_loss` (CE + Target-Logit KL + Reverse TSD KL) on GPU
           (< 5 GB RAM), saving checkpoint to `ApexSwarm/output/tsd_drafter_qwen4/`.
  Stage 4: Measure real M5 Max GPU `draft_ms` (`B=1, L in {16, 24, 32}`) and real held-out
           `H0`, `low_ent_015`, `low_ent_080`, `step0/commit top-1`, and empirical greedy `TPF`
           before vs after TSD training!
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any
import urllib.request

import mlx.core as mx
from mlx import nn, optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab.tsd_drafter import (
    ShallowTSDBlockDrafter,
    TSDDrafterConfig,
    build_on_policy_commit_block,
    compute_tsd_loss,
    entropy_gated_block_draft,
    safe_token_entropy,
)

DEFAULT_TEACHER_DIR = Path("/Users/gomezvd/.cache/kapitsa/models/qwen3.6-35b-a3b-4bit")
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "tsd_drafter_qwen4"
DEFAULT_QWEN4_URL = "http://127.0.0.1:18970/v1/chat/completions"
DEFAULT_QWEN4_MODEL = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"
TAP_LAYERS = (9, 19, 29, 39)


# ---------------------------------------------------------------------------
# Strict Zero-Overlap 4-Domain Prompt Bank (48 train / 16 held-out eval)
# ---------------------------------------------------------------------------

PROMPTS: dict[str, dict[str, list[str]]] = {
    "python_code": {
        "train": [
            "Write a Python dataclass LRUCache with get, put, and O(1) eviction using OrderedDict.",
            "Write a Python function merge_intervals(intervals: list[tuple[int, int]]) with type hints and docstring.",
            "Implement an async Python rate limiter using a token bucket algorithm with asyncio.",
            "Write a Python function parse_semver(version: str) returning a comparable tuple.",
            "Implement a Python trie class with insert, search, and starts_with methods.",
            "Write a Python generator chunked(iterable, size: int) that yields fixed-size lists.",
            "Implement binary search lower_bound and upper_bound in Python with type annotations.",
            "Write a Python context manager timed_section(label: str) that measures elapsed milliseconds.",
            "Implement a Python function topological_sort(graph: dict[str, list[str]]) detecting cycles.",
            "Write a Python ring buffer class fixed-capacity queue backed by a list.",
            "Implement a Python function flatten_dict(d: dict, sep: str = .) for nested dictionaries.",
            "Write a Python function retry_with_backoff(fn, retries=3, base_delay=0.1).",
        ],
        "eval": [
            "Write a Python class DisjointSet (Union-Find) with path compression and union by rank.",
            "Implement a Python function compute_histogram_quantiles(values: list[float], qs: list[float]).",
            "Write a Python decorator memoize_ttl(seconds: float) that caches function results with expiration.",
            "Implement a Python function shortest_path_dijkstra(graph: dict[str, list[tuple[str, float]]], start: str).",
        ],
    },
    "json_toolcall": {
        "train": [
            "Return strictly valid JSON for a tool call `search_files` with parameters path, pattern, max_results, and exclude_globs.",
            "Output a JSON OpenAPI 3.1 schema for a POST /v1/embeddings endpoint accepting model and input array.",
            "Return strictly valid JSON describing a Kubernetes Deployment manifest for an inference worker with GPU limits.",
            "Generate a JSON array of 4 tool calls to inspect git status, run pytest, build a package, and tag a release.",
            "Output a strict JSON configuration object for an MoE inference server with budget, block_size, cache_mb, and timeouts.",
            "Return valid JSON representing a benchmark report with hardware, model, latency_ms percentiles, and pass_rate.",
            "Generate a strict JSON webhook payload for a pull request review event with files, line comments, and status.",
            "Output valid JSON for a database migration plan with version, tables_added, indexes, and rollback_steps.",
            "Return strictly valid JSON describing a 3-stage CI pipeline with lint, test, and package jobs.",
            "Output valid JSON for a structured error response following RFC 7807 Problem Details with field violations.",
            "Generate a strict JSON tool call `edit_file` specifying path, target_snippet, replacement_snippet, and dry_run.",
            "Return valid JSON describing a multi-agent routing table with lane_id, model, max_tokens, and priority.",
        ],
        "eval": [
            "Return strictly valid JSON for a tool call `run_benchmark` with suite, warmup_iters, measure_iters, and output_path.",
            "Output a strict JSON schema for a speculative decoding telemetry record with draft_ms, verify_ms, tpf, and kl_nats.",
            "Generate valid JSON for a 3-node distributed cluster inventory with host, ram_gb, bandwidth_gbs, and role.",
            "Return strictly valid JSON describing a REST API pagination response with items, next_cursor, and total_count.",
        ],
    },
    "git_diff": {
        "train": [
            "Write a unified git diff fixing an off-by-one bug in a Python pagination slice function in api/paging.py.",
            "Write a unified git diff adding input validation for negative timeout values in net/client.py.",
            "Write a unified git diff replacing string concatenation in a loop with list join in utils/format.py.",
            "Write a unified git diff adding a thread-safe lock around a shared cache dict in core/cache.py.",
            "Write a unified git diff fixing a division-by-zero edge case in metrics/stats.py mean and variance.",
            "Write a unified git diff adding a `--dry-run` argparse flag to scripts/deploy.py.",
            "Write a unified git diff changing a blocking file read to UTF-8 with explicit error handling in io/loader.py.",
            "Write a unified git diff optimizing nested loop membership checks using a set in graph/filter.py.",
            "Write a unified git diff adding JSON serialization support to a Config dataclass in config/settings.py.",
            "Write a unified git diff fixing a mutable default argument `items=[]` bug in models/batch.py.",
            "Write a unified git diff adding structured logging on retry attempts in worker/queue.py.",
            "Write a unified git diff fixing resource leak by switching open() to a with-statement in store/writer.py.",
        ],
        "eval": [
            "Write a unified git diff fixing a NaN bug in softmax entropy calculation `p * log(p)` when `p == 0` in math/entropy.py.",
            "Write a unified git diff adding a context manager to restore device state on exception in runtime/device.py.",
            "Write a unified git diff caching compiled regex patterns at module level in parser/tokens.py.",
            "Write a unified git diff adding bounds checking to ring buffer indexing in buffers/ring.py.",
        ],
    },
    "reasoning_sql_bash": {
        "train": [
            "Write a PostgreSQL query to compute 7-day rolling active users and week-over-week growth from an events table.",
            "Explain step-by-step how to calculate arithmetic intensity (FLOPs/byte) for a 4-bit quantized GEMM M=32, N=2048, K=2048.",
            "Write a safe bash script that backs up a directory with timestamped tar.gz archives and prunes backups older than 7 days.",
            "Write a SQL query using a CTE and window functions to find the top 3 highest-revenue products per category.",
            "Derive the expected tokens per forward pass (TPF) for speculative decoding with block size L=24 and per-token acceptance alpha=0.85.",
            "Write a zsh one-liner using find, xargs, and awk to report total line counts grouped by file extension.",
            "Explain concisely why grouped GEMM outperforms ungrouped GEMV once batch size exceeds the hardware ridge point.",
            "Write a PostgreSQL query to detect duplicate email records and keep only the most recently updated row.",
            "Calculate memory bandwidth required to stream 40 layers of 24 active 4-bit experts (1.6875 MB each) in 5 milliseconds.",
            "Write a bash function wait_for_port(host, port, timeout_s) that polls cleanly without busy-looping.",
            "Write a SQL query joining orders and refunds to calculate net monthly revenue by region with zero-filled months.",
            "Explain step-by-step how reverse KL divergence KL(p_early || stop_grad(p_commit)) sharpens draft entropy H0.",
        ],
        "eval": [
            "Write a PostgreSQL query using window functions to compute p50 and p95 request latency per endpoint over the last 24 hours.",
            "Calculate the single-stream throughput in tok/s when draft_ms=3.1, verify_ms=11.5, and average accepted TPF=12.0.",
            "Write a safe bash script that checks HTTP 200 health across a list of local ports and exits non-zero if any fail.",
            "Explain step-by-step how affine 4-bit group quantization factors into `(X @ Q^T) * scale + row_sum(X) * bias`.",
        ],
    },
}


def check_free_ram_gb() -> dict[str, float]:
    out = subprocess.check_output(["vm_stat"]).decode()
    ps = int(re.search(r"page size of (\d+)", out).group(1))
    def _pages(label: str) -> float:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)", out)
        return (int(m.group(1)) * ps) / (1024.0 ** 3) if m else 0.0
    free_gb = _pages("Pages free")
    inact_gb = _pages("Pages inactive")
    active_gb = _pages("Pages active")
    wired_gb = _pages("Pages wired down")
    return {
        "free_gb": round(free_gb, 2),
        "inactive_gb": round(inact_gb, 2),
        "available_gb": round(free_gb + inact_gb, 2),
        "active_gb": round(active_gb, 2),
        "wired_gb": round(wired_gb, 2),
    }


def query_qwen4_18970(prompt: str, *, max_tokens: int = 160, url: str = DEFAULT_QWEN4_URL, model: str = DEFAULT_QWEN4_MODEL) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Be concise, direct, and technically precise."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"].get("content") or "")


def format_chat_prompt(tokenizer: Any, prompt: str) -> str:
    msgs = [
        {"role": "system", "content": "Be concise, direct, and technically precise."},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"User: {prompt}\nAssistant:\n"


def teacher_forward_with_taps(model: Any, input_ids: mx.array, tap_layers: tuple[int, ...] = TAP_LAYERS) -> tuple[mx.array, mx.array]:
    """Run one exact 40-layer forward pass capturing 4 hidden taps `[1, T, 4, D]` and logits `[1, T, V]`."""
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    inner = model.language_model.model
    h = inner.embed_tokens(input_ids)
    fa_mask = create_attention_mask(h, None) if inner.fa_idx is not None else None
    ssm_mask = create_ssm_mask(h, None) if inner.ssm_idx is not None else None
    tap_set = set(tap_layers)
    taps = []
    for li, layer in enumerate(inner.pipeline_layers):
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=mask, cache=None)
        if li in tap_set:
            taps.append(h)
    normed = inner.norm(h)
    logits = model.language_model.lm_head(normed)
    stacked_taps = mx.stack(taps, axis=2)  # [1, T, num_taps, D]
    return stacked_taps, logits


def generate_on_policy_greedy(model: Any, prompt_ids: list[int], *, max_new_tokens: int = 128, eos_ids: set[int]) -> list[int]:
    """Generate strict greedy on-policy tokens directly from the MLX teacher model with cache."""
    cache = model.make_cache()
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(x, cache=cache)
    next_tok = int(mx.argmax(logits[0, -1].astype(mx.float32)).item())
    out = [next_tok]
    for _ in range(max_new_tokens - 1):
        if next_tok in eos_ids:
            break
        logits = model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        next_tok = int(mx.argmax(logits[0, -1].astype(mx.float32)).item())
        out.append(next_tok)
    return out


# ---------------------------------------------------------------------------
# Stage 1 + Stage 2: Rollouts & Real Teacher Feature/Logit Extraction
# ---------------------------------------------------------------------------

def collect_and_extract_dataset(
    out_dir: Path,
    teacher_dir: Path,
    *,
    qwen4_url: str,
    qwen4_model: str,
    max_tokens_q4: int = 160,
    max_tokens_onpolicy: int = 128,
    top_k_logits: int = 16,
    reuse_cache: bool = False,
) -> Path:
    cache_dir = out_dir / "teacher_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "dataset_meta.json"
    head_path = out_dir / "teacher_head.safetensors"

    if reuse_cache and meta_path.exists() and head_path.exists():
        print(f"[Cache] Reusing existing teacher cache at {cache_dir}")
        return cache_dir

    # --- Stage 1: Collect live greedy rollouts from :18970 Qwen4-35B-A3B ---
    rollouts_path = out_dir / "rollouts_qwen4.json"
    if reuse_cache and rollouts_path.exists():
        qwen4_rollouts = json.loads(rollouts_path.read_text())
        print(f"[Stage 1] Loaded {len(qwen4_rollouts)} cached :18970 Qwen4 rollouts")
    else:
        print(f"[Stage 1] Collecting 64 live greedy rollouts from {qwen4_url} ({qwen4_model})...")
        t0 = time.perf_counter()
        qwen4_rollouts = []
        for domain, splits in PROMPTS.items():
            for split, plist in splits.items():
                for idx, prompt in enumerate(plist):
                    completion = query_qwen4_18970(
                        prompt, max_tokens=max_tokens_q4, url=qwen4_url, model=qwen4_model
                    )
                    qwen4_rollouts.append({
                        "id": f"q4_{domain}_{split}_{idx:02d}",
                        "source": "qwen4_18970",
                        "domain": domain,
                        "split": split,
                        "prompt": prompt,
                        "completion": completion,
                    })
        rollouts_path.write_text(json.dumps(qwen4_rollouts, indent=2))
        print(f"[Stage 1] Collected {len(qwen4_rollouts)} Qwen4 rollouts in {time.perf_counter()-t0:.1f}s")

    # --- Stage 2: Load qwen3.6-35b-a3b-4bit ONCE (strict RAM safety check!) ---
    ram = check_free_ram_gb()
    print(f"[Stage 2] Pre-load RAM check: {ram}")
    if ram["available_gb"] < 28.0:
        raise RuntimeError(f"Insufficient free+inactive RAM ({ram['available_gb']:.1f} GB < 28 GB) to load 19.5 GB teacher safely!")

    import mlx_lm
    from inkling_lab.moespec_nax import ensure_mlx_lm_gather_qmm_compat
    ensure_mlx_lm_gather_qmm_compat()

    t_load = time.perf_counter()
    model, tokenizer = mlx_lm.load(str(teacher_dir))
    mx.eval(model.parameters())
    active_gb = mx.get_active_memory() / (1024.0 ** 3)
    print(f"[Stage 2] Loaded teacher {teacher_dir.name} in {time.perf_counter()-t_load:.2f}s | active GPU={active_gb:.2f} GB")

    # Save frozen target embed_tokens (dequantized bf16) + 4-bit lm_head (only ~260MB + 1GB!)
    lm_head = model.language_model.lm_head
    embed = model.language_model.model.embed_tokens
    if hasattr(embed, "scales"):
        emb_bf16 = mx.dequantize(
            embed.weight, embed.scales, embed.biases,
            group_size=embed.group_size, bits=embed.bits, mode=embed.mode,
        ).astype(mx.bfloat16)
    else:
        emb_bf16 = embed.weight.astype(mx.bfloat16)

    head_tensors: dict[str, mx.array] = {
        "embed_tokens.weight": emb_bf16,
        "lm_head.weight": lm_head.weight,
    }
    head_meta = {
        "vocab_size": int(emb_bf16.shape[0]),
        "hidden_size": int(emb_bf16.shape[1]),
        "lm_head_quantized": hasattr(lm_head, "scales"),
        "lm_head_bits": int(getattr(lm_head, "bits", 16)),
        "lm_head_group_size": int(getattr(lm_head, "group_size", 64)),
        "lm_head_mode": str(getattr(lm_head, "mode", "affine")),
    }
    if hasattr(lm_head, "scales"):
        head_tensors["lm_head.scales"] = lm_head.scales
        if getattr(lm_head, "biases", None) is not None:
            head_tensors["lm_head.biases"] = lm_head.biases
    mx.eval(*head_tensors.values())
    mx.save_safetensors(str(head_path), head_tensors)
    (out_dir / "teacher_head_meta.json").write_text(json.dumps(head_meta, indent=2))
    del emb_bf16, head_tensors
    mx.clear_cache()

    eos_ids = set()
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids.update(int(x) for x in raw_eos)
    eos_ids.update({248044, 248046})

    # Generate pure on-policy greedy rollouts directly from teacher for BOTH train (24) & held-out eval (16)!
    print("[Stage 2] Generating pure on-policy teacher greedy rollouts (24 train + 16 held-out eval)...")
    t_gen = time.perf_counter()
    all_records: list[dict[str, Any]] = []

    for domain, splits in PROMPTS.items():
        # 6 train prompts per domain + all 4 eval prompts per domain
        selected = [("train", splits["train"][:6]), ("eval", splits["eval"])]
        for split, plist in selected:
            for idx, prompt in enumerate(plist):
                p_text = format_chat_prompt(tokenizer, prompt)
                p_ids = tokenizer.encode(p_text)
                comp_ids = generate_on_policy_greedy(
                    model, p_ids, max_new_tokens=max_tokens_onpolicy, eos_ids=eos_ids
                )
                all_records.append({
                    "id": f"onpol_{domain}_{split}_{idx:02d}",
                    "source": "teacher_onpolicy",
                    "domain": domain,
                    "split": split,
                    "prompt_ids": p_ids,
                    "comp_ids": comp_ids,
                })
    print(f"[Stage 2] Generated {len(all_records)} pure on-policy rollouts in {time.perf_counter()-t_gen:.1f}s")

    # Add all 64 :18970 Qwen4 rollouts
    for item in qwen4_rollouts:
        p_text = format_chat_prompt(tokenizer, item["prompt"])
        p_ids = tokenizer.encode(p_text)
        c_ids = tokenizer.encode(item["completion"], add_special_tokens=False)
        if len(c_ids) < 36:
            continue
        all_records.append({
            "id": item["id"],
            "source": "qwen4_18970",
            "domain": item["domain"],
            "split": item["split"],
            "prompt_ids": p_ids,
            "comp_ids": c_ids,
        })

    # Extract 4-layer hidden taps + top-K sparse teacher logits for every rollout!
    print(f"[Stage 2] Extracting real 40L teacher taps & top-{top_k_logits} logits for {len(all_records)} rollouts...")
    t_ext = time.perf_counter()
    saved_entries = []
    q4_teacher_agree_hits = 0
    q4_teacher_agree_total = 0

    for rec in all_records:
        full_ids = rec["prompt_ids"] + rec["comp_ids"]
        prompt_len = len(rec["prompt_ids"])
        if len(rec["comp_ids"]) < 36:
            continue
        inp = mx.array([full_ids], dtype=mx.int32)
        taps, logits = teacher_forward_with_taps(model, inp, TAP_LAYERS)
        # taps: [1, T, 4, D], logits: [1, T, V]
        lg = logits[0].astype(mx.float32)  # [T, V]
        # Top-K logits per position (exact sorted top-K via argpartition)
        k_idx = mx.argpartition(-lg, kth=top_k_logits - 1, axis=-1)[:, :top_k_logits]
        k_vals = mx.take_along_axis(lg, k_idx, axis=-1)
        order = mx.argsort(-k_vals, axis=-1)
        top_ids = mx.take_along_axis(k_idx, order, axis=-1).astype(mx.int32)
        top_vals = mx.take_along_axis(k_vals, order, axis=-1).astype(mx.float16)
        # Log-sum-exp for exact KL reconstruction
        lse = mx.logsumexp(lg, axis=-1).astype(mx.float32)
        # Convert top_vals to exact log_probs = top_vals - lse[:, None]
        top_logprobs = (top_vals.astype(mx.float32) - lse[:, None]).astype(mx.float16)
        taps_bf16 = taps[0].astype(mx.bfloat16)  # [T, 4, D]
        mx.eval(taps_bf16, top_ids, top_logprobs)

        if rec["source"] == "qwen4_18970":
            # Measure natural greedy agreement between :18970 Qwen4 and qwen3.6 teacher
            pred_next = top_ids[prompt_len - 1 : len(full_ids) - 1, 0].tolist()
            q4_teacher_agree_hits += sum(int(a == b) for a, b in zip(pred_next, rec["comp_ids"]))
            q4_teacher_agree_total += len(rec["comp_ids"])

        fpath = cache_dir / f"{rec['id']}.safetensors"
        mx.save_safetensors(
            str(fpath),
            {
                "tokens": mx.array(full_ids, dtype=mx.int32),
                "taps": taps_bf16,
                "top_ids": top_ids,
                "top_logprobs": top_logprobs,
            },
        )
        saved_entries.append({
            "id": rec["id"],
            "source": rec["source"],
            "domain": rec["domain"],
            "split": rec["split"],
            "prompt_len": prompt_len,
            "total_len": len(full_ids),
            "comp_len": len(rec["comp_ids"]),
            "file": fpath.name,
        })
        del taps, logits, lg, top_ids, top_vals, top_logprobs, taps_bf16
        mx.clear_cache()

    peak_stage2_gb = mx.get_peak_memory() / (1024.0 ** 3)
    del model, tokenizer
    mx.clear_cache()
    print(
        f"[Stage 2] Extracted {len(saved_entries)} trajectories in {time.perf_counter()-t_ext:.1f}s "
        f"| peak GPU={peak_stage2_gb:.2f} GB | Qwen4->Qwen3.6 natural greedy agree="
        f"{(q4_teacher_agree_hits / max(1, q4_teacher_agree_total)):.3f}"
    )

    meta = {
        "teacher_dir": str(teacher_dir),
        "tap_layers": list(TAP_LAYERS),
        "top_k_logits": top_k_logits,
        "peak_stage2_gpu_gb": round(peak_stage2_gb, 3),
        "qwen4_vs_teacher_natural_agree": round(q4_teacher_agree_hits / max(1, q4_teacher_agree_total), 4),
        "entries": saved_entries,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return cache_dir


# ---------------------------------------------------------------------------
# Stage 3 + Stage 4: Train Real 4L BF16 ShallowTSDBlockDrafter & Evaluate
# ---------------------------------------------------------------------------

def build_sparse_target_logits(
    top_ids: mx.array,
    top_logprobs: mx.array,
    vocab_size: int,
) -> mx.array:
    """Reconstruct `[B, L, V]` log-prob logits from top-K teacher distribution."""
    B, L, K = top_ids.shape
    base = mx.full((B, L, vocab_size), -20.0, dtype=mx.float32)
    b_idx = mx.broadcast_to(mx.arange(B, dtype=mx.int32)[:, None, None], (B, L, K))
    l_idx = mx.broadcast_to(mx.arange(L, dtype=mx.int32)[None, :, None], (B, L, K))
    return base.at[b_idx, l_idx, top_ids.astype(mx.int32)].add(top_logprobs.astype(mx.float32) + 20.0)


def load_cached_trajectories(cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    meta = json.loads((cache_dir / "dataset_meta.json").read_text())
    train_data, eval_data = [], []
    for entry in meta["entries"]:
        tensors = mx.load(str(cache_dir / entry["file"]))
        # Keep cached tensors in numpy/CPU-friendly slices, move batch slices to GPU on demand
        rec = {
            **entry,
            "tokens": np.array(tensors["tokens"], dtype=np.int32),
            "taps": tensors["taps"],  # bf16 MLX array
            "top_ids": np.array(tensors["top_ids"], dtype=np.int32),
            "top_logprobs": np.array(tensors["top_logprobs"], dtype=np.float16),
        }
        if entry["split"] == "train":
            train_data.append(rec)
        else:
            eval_data.append(rec)
    return train_data, eval_data, meta


def sample_batch(
    data: list[dict[str, Any]],
    rng: random.Random,
    *,
    batch_size: int,
    block_size: int,
    ctx_window: int = 64,
    use_teacher_targets_for_q4: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Sample `[B, ctx_window, 4, D]` context taps, `[B, L]` target tokens, and top-K teacher logprobs.

    Zero future leakage:
      - Context taps cover positions `[t + 1 - ctx_window .. t]` (ending AT anchor `t`).
      - Target block is `tokens[t : t + L]` (slot 0 = anchor, slots 1..L-1 = next L-1 tokens).
      - Teacher logits for slot `j in 1..L-1` come from position `t + j - 1` (`top_ids[t : t+L-1]`).
    """
    feats_list, toks_list, tids_list, tlps_list = [], [], [], []
    for _ in range(batch_size):
        rec = rng.choice(data)
        toks = rec["tokens"]
        T = len(toks)
        # Anchor within completion (starting at prompt_len - 1 so slot 1 is first completion token!)
        lo = max(1, rec["prompt_len"] - 1)
        hi = T - block_size
        if hi <= lo:
            lo = 0
            hi = max(0, T - block_size)
        t = rng.randint(lo, hi)

        # Left-pad context window to fixed `ctx_window` for uniform batching
        c_end = t + 1
        c_start = max(0, c_end - ctx_window)
        tap_slice = rec["taps"][c_start:c_end]  # [c_len, 4, D]
        pad_n = ctx_window - int(tap_slice.shape[0])
        if pad_n > 0:
            pad_arr = mx.zeros((pad_n, tap_slice.shape[1], tap_slice.shape[2]), dtype=tap_slice.dtype)
            tap_slice = mx.concatenate([pad_arr, tap_slice], axis=0)

        blk_toks = toks[t : t + block_size].copy()
        # Teacher distributions predicting slots 1..L-1 come from positions t..t+L-2
        k_ids = np.zeros((block_size, rec["top_ids"].shape[1]), dtype=np.int32)
        k_lps = np.zeros((block_size, rec["top_logprobs"].shape[1]), dtype=np.float16)
        k_ids[1:] = rec["top_ids"][t : t + block_size - 1]
        k_lps[1:] = rec["top_logprobs"][t : t + block_size - 1]
        k_ids[0] = rec["top_ids"][max(0, t - 1)]
        k_lps[0] = rec["top_logprobs"][max(0, t - 1)]

        if use_teacher_targets_for_q4 and rec["source"] == "qwen4_18970":
            blk_toks[1:] = k_ids[1:, 0]

        feats_list.append(tap_slice)
        toks_list.append(mx.array(blk_toks, dtype=mx.int32))
        tids_list.append(mx.array(k_ids, dtype=mx.int32))
        tlps_list.append(mx.array(k_lps, dtype=mx.float16))

    return (
        mx.stack(feats_list, axis=0),
        mx.stack(toks_list, axis=0),
        mx.stack(tids_list, axis=0),
        mx.stack(tlps_list, axis=0),
    )


def evaluate_drafter_heldout(
    drafter: ShallowTSDBlockDrafter,
    lm_head_fn: Any,
    eval_data: list[dict[str, Any]],
    *,
    block_size: int,
    ctx_window: int = 64,
    stride: int = 16,
    entropy_threshold: float = 0.80,
) -> dict[str, Any]:
    """Evaluate real held-out H0 sharpening, accuracy, and exact greedy TPF (1-pass & 2-pass)."""
    buckets: dict[str, list[dict[str, float]]] = {
        "all": [],
        "teacher_onpolicy": [],
        "qwen4_18970": [],
    }
    by_domain: dict[str, list[dict[str, float]]] = {}

    for rec in eval_data:
        toks = rec["tokens"]
        T = len(toks)
        lo = max(1, rec["prompt_len"] - 1)
        hi = T - block_size
        if hi < lo:
            continue
        positions = list(range(lo, hi + 1, stride))[:6]
        for t in positions:
            c_end = t + 1
            c_start = max(0, c_end - ctx_window)
            feats = rec["taps"][c_start:c_end][None, ...]  # [1, T_ctx, 4, D]
            anchor = mx.array([[int(toks[t])]], dtype=mx.int32)
            gt_next = toks[t + 1 : t + block_size].tolist()
            # Also compare against exact teacher greedy argmax on the trajectory
            teacher_next = rec["top_ids"][t : t + block_size - 1, 0].tolist()

            # 1-pass entropy-gated draft
            res1 = entropy_gated_block_draft(
                drafter, feats, anchor,
                block_size=block_size,
                entropy_threshold=entropy_threshold,
                strict_threshold=0.15,
                max_refinement_steps=1,
                lm_head_fn=lm_head_fn,
            )
            # 2-pass entropy-gated draft (step0 + conditional refinement pass)
            res2 = entropy_gated_block_draft(
                drafter, feats, anchor,
                block_size=block_size,
                entropy_threshold=entropy_threshold,
                strict_threshold=0.15,
                max_refinement_steps=2,
                lm_head_fn=lm_head_fn,
            )
            pred1 = res1.draft_tokens[0, 1:].tolist()
            pred2 = res2.draft_tokens[0, 1:].tolist()

            def _streak(pred: list[int], target: list[int]) -> float:
                m = 0
                for p, g in zip(pred, target):
                    if p == g:
                        m += 1
                    else:
                        break
                return float(1 + m)  # 1 bonus token from target verifier!

            def _acc(pred: list[int], target: list[int]) -> float:
                return sum(int(p == g) for p, g in zip(pred, target)) / max(1, len(target))

            row = {
                "h0_mean": res2.step0_mean_entropy,
                "hc_mean": res2.commit_mean_entropy,
                "low_ent_015": res2.step0_low_ent_015_frac,
                "low_ent_080": res2.step0_low_ent_080_frac,
                "tpf_1pass_gt": _streak(pred1, gt_next),
                "tpf_2pass_gt": _streak(pred2, gt_next),
                "tpf_1pass_teacher": _streak(pred1, teacher_next),
                "tpf_2pass_teacher": _streak(pred2, teacher_next),
                "acc_1pass_gt": _acc(pred1, gt_next),
                "acc_2pass_gt": _acc(pred2, gt_next),
                "acc_2pass_teacher": _acc(pred2, teacher_next),
                "pos1_exact_1pass": float(pred1[0] == gt_next[0]),
                "pos1_exact_2pass": float(pred2[0] == gt_next[0]),
            }
            buckets["all"].append(row)
            buckets[rec["source"]].append(row)
            by_domain.setdefault(rec["domain"], []).append(row)

    def _agg(rows: list[dict[str, float]]) -> dict[str, Any]:
        if not rows:
            return {"n_blocks": 0}
        keys = list(rows[0].keys())
        out = {"n_blocks": len(rows)}
        for k in keys:
            vals = [r[k] for r in rows]
            out[k] = round(sum(vals) / len(vals), 4)
        out["max_tpf_2pass_gt"] = round(max(r["tpf_2pass_gt"] for r in rows), 1)
        out["p75_tpf_2pass_gt"] = round(float(np.percentile([r["tpf_2pass_gt"] for r in rows], 75)), 2)
        return out

    return {
        "block_size": block_size,
        "overall": _agg(buckets["all"]),
        "teacher_onpolicy_heldout": _agg(buckets["teacher_onpolicy"]),
        "qwen4_18970_heldout": _agg(buckets["qwen4_18970"]),
        "by_domain": {dom: _agg(rows) for dom, rows in sorted(by_domain.items())},
    }


def benchmark_drafter_gpu_latency(
    drafter: ShallowTSDBlockDrafter,
    lm_head_fn: Any,
    *,
    ctx_window: int = 64,
    warmup: int = 8,
    iters: int = 30,
) -> dict[str, Any]:
    """Measure live Apple M5 Max GPU B=1 draft_ms at L in {16, 24, 32} (1-pass & 2-pass)."""
    feats = mx.random.normal((1, ctx_window, drafter.config.num_taps, drafter.config.target_hidden_size), dtype=mx.float16).astype(mx.bfloat16)
    anchor = mx.array([[42]], dtype=mx.int32)
    mx.eval(feats, anchor)

    out: dict[str, Any] = {}
    for L in (16, 24, 32):
        blk = drafter.build_masked_block(anchor, L)
        mx.eval(blk)

        # Pure 1-pass forward_block + argmax
        for _ in range(warmup):
            lg, _ = drafter.forward_block(blk, feats, lm_head_fn=lm_head_fn)
            toks = mx.argmax(lg, axis=-1)
            mx.eval(toks)
        mx.synchronize()
        t1 = []
        for _ in range(iters):
            s = time.perf_counter()
            lg, _ = drafter.forward_block(blk, feats, lm_head_fn=lm_head_fn)
            toks = mx.argmax(lg, axis=-1)
            mx.eval(toks)
            t1.append((time.perf_counter() - s) * 1000.0)
        t1.sort()

        # Full 2-pass entropy_gated_block_draft
        for _ in range(warmup):
            _ = entropy_gated_block_draft(drafter, feats, anchor, block_size=L, max_refinement_steps=2, lm_head_fn=lm_head_fn)
        mx.synchronize()
        t2 = []
        for _ in range(iters):
            s = time.perf_counter()
            _ = entropy_gated_block_draft(drafter, feats, anchor, block_size=L, max_refinement_steps=2, lm_head_fn=lm_head_fn)
            t2.append((time.perf_counter() - s) * 1000.0)
        t2.sort()

        out[f"L{L}"] = {
            "pass1_median_ms": round(t1[len(t1) // 2], 3),
            "pass1_min_ms": round(t1[0], 3),
            "pass2_entropy_gated_median_ms": round(t2[len(t2) // 2], 3),
            "pass2_entropy_gated_min_ms": round(t2[0], 3),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train real 4L BF16 ShallowTSDBlockDrafter on Qwen4/Qwen3.6-35B-A3B")
    parser.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--qwen4-url", type=str, default=DEFAULT_QWEN4_URL)
    parser.add_argument("--qwen4-model", type=str, default=DEFAULT_QWEN4_MODEL)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ctx-window", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(args.seed)
    rng = random.Random(args.seed)

    # Stage 1 + 2: Collect rollouts & extract teacher features/logits
    cache_dir = collect_and_extract_dataset(
        args.out_dir,
        args.teacher_dir,
        qwen4_url=args.qwen4_url,
        qwen4_model=args.qwen4_model,
        reuse_cache=args.reuse_cache,
    )

    # Stage 3: Load frozen target head + embed_tokens + cached trajectories (< 5 GB GPU RAM!)
    head_meta = json.loads((args.out_dir / "teacher_head_meta.json").read_text())
    head_w = mx.load(str(args.out_dir / "teacher_head.safetensors"))
    vocab_size = int(head_meta["vocab_size"])
    hidden_size = int(head_meta["hidden_size"])

    if head_meta["lm_head_quantized"]:
        lm_w = head_w["lm_head.weight"]
        lm_s = head_w["lm_head.scales"]
        lm_b = head_w.get("lm_head.biases")
        lm_bits = int(head_meta["lm_head_bits"])
        lm_gs = int(head_meta["lm_head_group_size"])
        lm_mode = str(head_meta["lm_head_mode"])
        mx.eval(lm_w, lm_s)
        if lm_b is not None:
            mx.eval(lm_b)

        def lm_head_fn(h: mx.array) -> mx.array:
            return mx.quantized_matmul(
                h.astype(mx.bfloat16), lm_w, lm_s, lm_b, transpose=True, group_size=lm_gs, bits=lm_bits, mode=lm_mode
            )
    else:
        lm_w = head_w["lm_head.weight"].astype(mx.bfloat16)
        mx.eval(lm_w)

        def lm_head_fn(h: mx.array) -> mx.array:
            return h @ lm_w.T

    cfg = TSDDrafterConfig(
        target_hidden_size=hidden_size,
        draft_hidden_size=hidden_size,
        intermediate_size=5632,
        vocab_size=vocab_size,
        num_layers=4,
        num_heads=16,
        num_kv_heads=4,
        head_dim=128,
        num_taps=len(TAP_LAYERS),
        supported_block_sizes=(16, 24, 32),
        max_block_size=32,
        default_block_size=24,
        mask_token_id=0,
        attention_mode="block_bidirectional",
        rms_norm_eps=1e-6,
        rope_theta=100000.0,
        use_qk_norm=True,
        tie_target_lm_head=True,
        dtype="bfloat16",
    )

    # Train with FP32 master weights (eliminating BF16 AdamW update underflow at lr=3e-4..6e-4),
    # then export & benchmark the deployed drafter in pure BF16!
    drafter = ShallowTSDBlockDrafter(cfg)
    drafter.update(tree_map(lambda p: p.astype(mx.float32), drafter.parameters()))

    # Warm-start tok_embed with real frozen target embeddings (RMS ~ 0.0123)
    emb_f32 = head_w["embed_tokens.weight"].astype(mx.float32)
    emb_rms = float(mx.sqrt(mx.mean(emb_f32 * emb_f32)).item())
    drafter.tok_embed.weight = emb_f32.astype(mx.bfloat16)
    drafter.tok_embed.freeze()

    # CRITICAL: Scale block_pos_embed to match embed_tokens RMS (~0.012 instead of 1.0!)
    # so revealed tokens in commit pass are NOT drowned out by 80x larger positional noise!
    drafter.block_pos_embed.weight = (drafter.block_pos_embed.weight * (emb_rms * 0.5)).astype(mx.float32)

    # Residual-aware initialization of tap_proj (bias last tap toward identity for immediate
    # alignment with frozen target lm_head) & gentle residual branch scaling
    tp_w = drafter.tap_proj.weight * 0.15
    eye = mx.eye(hidden_size, dtype=mx.float32) * 0.85
    last_start = (len(TAP_LAYERS) - 1) * hidden_size
    tp_w = tp_w.at[:, last_start : last_start + hidden_size].add(eye)
    drafter.tap_proj.weight = tp_w
    for lyr in drafter.layers:
        lyr.o_proj.weight = lyr.o_proj.weight * 0.35
        lyr.down_proj.weight = lyr.down_proj.weight * 0.35
    mx.eval(drafter.parameters())

    train_data, eval_data, ds_meta = load_cached_trajectories(cache_dir)
    print(
        f"[Stage 3] Loaded dataset: {len(train_data)} train rollouts, {len(eval_data)} held-out eval rollouts "
        f"| active GPU={mx.get_active_memory()/(1024**3):.2f} GB"
    )

    # Evaluate BEFORE training (Step 0 baseline)
    print("[Stage 3] Evaluating Step-0 (untrained) baseline on held-out rollouts...")
    eval_step0_l24 = evaluate_drafter_heldout(drafter, lm_head_fn, eval_data, block_size=24, ctx_window=args.ctx_window)
    eval_step0_l32 = evaluate_drafter_heldout(drafter, lm_head_fn, eval_data, block_size=32, ctx_window=args.ctx_window)
    print(
        f"  Step 0 L=24: H0={eval_step0_l24['overall']['h0_mean']:.3f}, "
        f"low080={eval_step0_l24['overall']['low_ent_080']:.3f}, "
        f"TPF(2p, onpol)={eval_step0_l24['teacher_onpolicy_heldout']['tpf_2pass_gt']:.2f}, "
        f"TPF(2p, q4)={eval_step0_l24['qwen4_18970_heldout']['tpf_2pass_gt']:.2f}"
    )

    # Setup AdamW + cosine schedule
    warmup_steps = min(40, max(10, args.steps // 12))
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return 0.08 * args.lr + 0.92 * args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))

    def loss_fn(model: ShallowTSDBlockDrafter, feats: mx.array, tgt_toks: mx.array, k_ids: mx.array, k_lps: mx.array, L: int):
        feats_f = feats.astype(mx.float32)
        s0_blk = model.build_masked_block(tgt_toks[:, :1], L)
        s0_logits, _ = model.forward_block(s0_blk, feats_f, lm_head_fn=lm_head_fn)
        cm_blk, _ = build_on_policy_commit_block(
            tgt_toks, s0_logits, mask_token_id=cfg.mask_token_id, entropy_threshold=0.80, reveal_prefix_frac=0.50
        )
        cm_logits, _ = model.forward_block(cm_blk, feats_f, lm_head_fn=lm_head_fn)
        tgt_logits = build_sparse_target_logits(k_ids, k_lps, vocab_size)
        loss, metrics = compute_tsd_loss(
            s0_logits,
            cm_logits,
            tgt_toks,
            target_logits=tgt_logits,
            tsd_weight=0.50,
            target_kl_weight=0.50,
            ce_weight=1.0,
            step0_ce_weight=0.85,
            pos_decay=0.96,
            tsd_direction="reverse",
        )
        return loss, metrics

    vg = nn.value_and_grad(drafter, loss_fn)

    train_log: list[dict[str, Any]] = []
    t_train = time.perf_counter()
    mx.reset_peak_memory()
    print(f"[Stage 3] Training 4L BF16 ShallowTSDBlockDrafter for {args.steps} steps (mixed L=24 & L=32)...")

    for step in range(1, args.steps + 1):
        L_step = 24 if (step % 3 != 0) else 32
        feats, tgt_toks, k_ids, k_lps = sample_batch(
            train_data, rng, batch_size=args.batch_size, block_size=L_step, ctx_window=args.ctx_window
        )
        lr_now = _lr_for_step(step - 1)
        optimizer.learning_rate = lr_now

        (loss, metrics), grads = vg(drafter, feats, tgt_toks, k_ids, k_lps, L_step)
        grads, grad_norm = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(drafter, grads)
        mx.eval(drafter.parameters(), optimizer.state, loss, grad_norm, *metrics.values())

        if step == 1 or step % 50 == 0 or step == args.steps:
            rec = {
                "step": step,
                "L": L_step,
                "lr": round(lr_now, 6),
                "total_loss": round(float(loss.item()), 4),
                "ce_commit": round(float(metrics["loss_ce_commit"].item()), 4),
                "ce_step0": round(float(metrics["loss_ce_step0"].item()), 4),
                "target_kl": round(float(metrics["loss_target_kl"].item()), 4),
                "tsd_kl": round(float(metrics["loss_tsd"].item()), 4),
                "h0_mean": round(float(metrics["step0_mean_entropy"].item()), 4),
                "low_ent_015": round(float(metrics["step0_low_ent_015_frac"].item()), 4),
                "low_ent_080": round(float(metrics["step0_low_ent_080_frac"].item()), 4),
                "step0_acc": round(float(metrics["step0_top1_acc"].item()), 4),
                "commit_acc": round(float(metrics["commit_top1_acc"].item()), 4),
                "grad_norm": round(float(grad_norm.item()), 3),
                "elapsed_s": round(time.perf_counter() - t_train, 2),
            }
            train_log.append(rec)
            print(
                f"  step {step:4d}/{args.steps} (L={L_step}) | loss={rec['total_loss']:.3f} "
                f"(ce0={rec['ce_step0']:.2f} kl={rec['target_kl']:.2f} tsd={rec['tsd_kl']:.2f}) | "
                f"H0={rec['h0_mean']:.2f} low015={rec['low_ent_015']:.2f} low080={rec['low_ent_080']:.2f} | "
                f"acc0={rec['step0_acc']:.3f} accC={rec['commit_acc']:.3f} | {rec['elapsed_s']:.1f}s"
            )

    train_elapsed_s = round(time.perf_counter() - t_train, 2)
    peak_train_gb = round(mx.get_peak_memory() / (1024.0 ** 3), 3)

    # Save trained BF16 checkpoint (excluding frozen tok_embed to keep checkpoint compact ~376 MB!)
    flat_params = {
        k: v.astype(mx.bfloat16)
        for k, v in tree_flatten(drafter.trainable_parameters())
    }
    ckpt_path = args.out_dir / "drafter.safetensors"
    mx.save_safetensors(str(ckpt_path), flat_params)
    (args.out_dir / "config.json").write_text(json.dumps({
        **asdict(cfg),
        "supported_block_sizes": list(cfg.supported_block_sizes),
        "tap_layers": list(TAP_LAYERS),
        "weights_exclude_frozen_tok_embed": True,
        "checkpoint_file": ckpt_path.name,
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024.0 ** 2), 2),
    }, indent=2))
    (args.out_dir / "train_log.json").write_text(json.dumps(train_log, indent=2))
    print(f"[Stage 3] Saved trained 4L BF16 checkpoint to {ckpt_path} ({ckpt_path.stat().st_size/(1024**2):.1f} MB) | peak train GPU={peak_train_gb:.2f} GB")

    # Cast deployed drafter to pure BF16 & free optimizer state before Stage 4 eval & GPU timing!
    del optimizer
    drafter.update(tree_map(lambda p: p.astype(mx.bfloat16), drafter.parameters()))
    mx.eval(drafter.parameters())
    mx.clear_cache()

    # Stage 4: Held-out Evaluation (L=16, L=24, L=32) + Live GPU Latency!
    print("[Stage 4] Evaluating deployed 4L BF16 TSD drafter on held-out rollouts (L=16, L=24, L=32)...")
    eval_final_l16 = evaluate_drafter_heldout(drafter, lm_head_fn, eval_data, block_size=16, ctx_window=args.ctx_window)
    eval_final_l24 = evaluate_drafter_heldout(drafter, lm_head_fn, eval_data, block_size=24, ctx_window=args.ctx_window)
    eval_final_l32 = evaluate_drafter_heldout(drafter, lm_head_fn, eval_data, block_size=32, ctx_window=args.ctx_window)
    gpu_lat = benchmark_drafter_gpu_latency(drafter, lm_head_fn, ctx_window=args.ctx_window)

    eval_summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {**asdict(cfg), "supported_block_sizes": list(cfg.supported_block_sizes)},
        "dataset": {
            "train_rollouts": len(train_data),
            "eval_rollouts": len(eval_data),
            "qwen4_vs_teacher_natural_agree": ds_meta.get("qwen4_vs_teacher_natural_agree"),
            "peak_stage2_gpu_gb": ds_meta.get("peak_stage2_gpu_gb"),
        },
        "training": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "elapsed_seconds": train_elapsed_s,
            "peak_train_gpu_gb": peak_train_gb,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024.0 ** 2), 2),
        },
        "gpu_draft_latency_ms": gpu_lat,
        "step0_baseline": {
            "L24": eval_step0_l24,
            "L32": eval_step0_l32,
        },
        "trained_final": {
            "L16": eval_final_l16,
            "L24": eval_final_l24,
            "L32": eval_final_l32,
        },
    }
    (args.out_dir / "eval_results.json").write_text(json.dumps(eval_summary, indent=2))

    print("\n=== STAGE 4 HELD-OUT SUMMARY (BEFORE vs AFTER TSD TRAINING) ===")
    for tag, b0, bf in [("L=24", eval_step0_l24, eval_final_l24), ("L=32", eval_step0_l32, eval_final_l32)]:
        o0, of = b0["overall"], bf["overall"]
        op0, opf = b0["teacher_onpolicy_heldout"], bf["teacher_onpolicy_heldout"]
        q0, qf = b0["qwen4_18970_heldout"], bf["qwen4_18970_heldout"]
        print(
            f"  {tag}: H0 {o0['h0_mean']:.3f} -> {of['h0_mean']:.3f} | "
            f"low015 {o0['low_ent_015']:.3f} -> {of['low_ent_015']:.3f} | "
            f"low080 {o0['low_ent_080']:.3f} -> {of['low_ent_080']:.3f}"
        )
        print(
            f"        OnPolicy TPF(1p/2p): {op0['tpf_1pass_gt']:.2f}/{op0['tpf_2pass_gt']:.2f} -> "
            f"{opf['tpf_1pass_gt']:.2f}/{opf['tpf_2pass_gt']:.2f} (max={opf['max_tpf_2pass_gt']:.0f}, p75={opf['p75_tpf_2pass_gt']:.2f})"
        )
        print(
            f"        Qwen4:18970 TPF(1p/2p): {q0['tpf_1pass_gt']:.2f}/{q0['tpf_2pass_gt']:.2f} -> "
            f"{qf['tpf_1pass_gt']:.2f}/{qf['tpf_2pass_gt']:.2f} | acc2p={qf['acc_2pass_gt']:.3f}"
        )
    print("  Live M5 Max GPU draft_ms:", json.dumps(gpu_lat))
    mx.clear_cache()


if __name__ == "__main__":
    main()
