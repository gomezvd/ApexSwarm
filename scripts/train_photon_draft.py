#!/usr/bin/env python3
"""Distill and benchmark PHOTON-Draft v2 (D = G o U + O(1) KV Ring + Adaptive-K) on MLX.

Pipeline:
  1. Build a rich, leak-free ApexSwarm multi-domain corpus (Python, Swift, HTML/JS,
     and realistic JSON/tool-call payloads synthesized strictly from train-split ASTs)
     with zero file overlap between train / val / test.
  2. Collect target multi-layer taps, on-policy greedy rollouts, and top-16 teacher
     distributions from the frozen target model (`Qwen2.5-Coder-1.5B-Instruct-4bit`
     by default, or `3B` via `--model-path`).
  3. Train `PHOTONDrafter` v2 (`W=64` bounded O(1) sliding-window KV ring buffer,
     identity-preserving Context Converter `U`, warm-started `L=3` native-width local
     decoder `G` with LoRA-64 MLP regularization, and early-exit `conf_head`) using
     `L = L_token + alpha_rec * L_rec + norm + conf_bce` over mixed `K in {4, 8}`.
  4. Merge LoRA weights into clean deployable `bfloat16` safetensors
     (`output/photon_draft/{drafter.safetensors, config.json, train_log.json}`).
  5. Benchmark Mode A (`K=4`), Mode B (`K=8`), and Mode C (`adaptive_k` over
     `K in {0, 2, 4, 8}`) interleaved against Baseline AR across all held-out
     prompts, verifying 100.0% exact greedy token-for-token equivalence and saving
     `output/photon_draft/bench_results.json`.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
from mlx import nn, optimizers as optim
import mlx_lm
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab.photon_draft import (
    PHOTONDraftConfig,
    PHOTONDrafter,
    PhotonGenStats,
    compute_photon_draft_loss,
    photon_speculative_generate,
    target_forward_with_hidden,
    vanilla_autoregressive_generate,
)


DEFAULT_MODEL_HUB_DIR = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--mlx-community--Qwen2.5-Coder-1.5B-Instruct-4bit"
    / "snapshots"
)

EXCLUDE_DIR_PARTS = {
    ".git",
    "output",
    "__pycache__",
    ".venv",
    "node_modules",
    "benchmarks",
    ".pytest_cache",
    "build",
    ".build",
    "dist",
    "egg-info",
}


def resolve_default_model_path() -> Path:
    if not DEFAULT_MODEL_HUB_DIR.exists():
        raise FileNotFoundError(f"Default model cache not found: {DEFAULT_MODEL_HUB_DIR}")
    snaps = sorted(
        [p for p in DEFAULT_MODEL_HUB_DIR.iterdir() if p.is_dir() and (p / "config.json").exists()]
    )
    if not snaps:
        raise FileNotFoundError(f"No snapshots found in {DEFAULT_MODEL_HUB_DIR}")
    return snaps[-1]


def discover_and_split_files(
    repo_root: Path, seed: int = 42
) -> tuple[list[Path], list[Path], list[Path]]:
    """Discover real ApexSwarm source files and create a strict disjoint file split."""
    repo_root = Path(repo_root).resolve()
    rng = random.Random(seed)
    by_ext: dict[str, list[Path]] = {".py": [], ".swift": [], ".html": [], ".json": []}

    for p in sorted(repo_root.rglob("*")):
        if any(
            part in EXCLUDE_DIR_PARTS
            or part.endswith(".app")
            or part.endswith(".noindex")
            or part.endswith(".egg-info")
            for part in p.parts
        ):
            continue
        if not p.is_file() or p.suffix not in by_ext:
            continue
        if p.name in {"photon_draft.py", "train_photon_draft.py", "test_photon_draft.py"}:
            continue
        sz = p.stat().st_size
        if 800 <= sz <= 250_000:
            by_ext[p.suffix].append(p)

    train_files: list[Path] = []
    val_files: list[Path] = []
    test_files: list[Path] = []

    for ext, files in by_ext.items():
        files = list(files)
        rng.shuffle(files)
        n = len(files)
        if n == 0:
            continue
        if n <= 3:
            test_files.extend(files[:1])
            train_files.extend(files[1:])
            continue
        n_test = max(1, int(round(0.15 * n)))
        n_val = max(1, int(round(0.10 * n)))
        if n_test + n_val >= n:
            n_val = 1
            n_test = 1
        test_files.extend(files[:n_test])
        val_files.extend(files[n_test : n_test + n_val])
        train_files.extend(files[n_test + n_val :])

    assert set(train_files).isdisjoint(set(val_files))
    assert set(train_files).isdisjoint(set(test_files))
    assert set(val_files).isdisjoint(set(test_files))
    return train_files, val_files, test_files


def _read_text_safe(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def _synthesize_tool_call_docs(py_files: list[Path], rng: random.Random, count: int) -> list[str]:
    """Generate realistic ApexSwarm tool-call JSON payloads from real AST defs in given files."""
    sigs: list[tuple[str, str, list[str]]] = []
    for p in py_files:
        txt = _read_text_safe(p)
        try:
            tree = ast.parse(txt)
        except SyntaxError:
            continue
        try:
            rel = str(p.resolve().relative_to(REPO_ROOT.resolve()))
        except ValueError:
            rel = p.name
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                args = [a.arg for a in node.args.args if a.arg != "self"][:5]
                sigs.append((rel, node.name, args))
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef) and not sub.name.startswith("_"):
                        args = [a.arg for a in sub.args.args if a.arg != "self"][:4]
                        sigs.append((rel, f"{node.name}.{sub.name}", args))
    if not sigs:
        return []
    rng.shuffle(sigs)
    docs: list[str] = []
    for idx in range(count):
        style = idx % 3
        chunk_items = []
        n_calls = 3 if style != 2 else 4
        for j in range(n_calls):
            rel, fn_name, args = sigs[(idx * 3 + j) % len(sigs)]
            arg_obj = {}
            for a in args:
                if "use" in a or "is" in a or "enable" in a or "flag" in a:
                    arg_obj[a] = (j % 2 == 0)
                elif any(k in a for k in ("size", "max", "num", "count", "limit", "len", "steps", "port")):
                    arg_obj[a] = 8 * (j + 1)
                elif any(k in a for k in ("rate", "alpha", "temp", "lr", "ratio", "thresh")):
                    arg_obj[a] = round(0.15 * (j + 1), 2)
                else:
                    arg_obj[a] = f"val_{a}_{j}"
            if style == 0:
                chunk_items.append(
                    {
                        "id": f"call_{idx}_{j}",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "source_file": rel,
                            "arguments": arg_obj,
                        },
                    }
                )
            elif style == 1:
                chunk_items.append(
                    {
                        "tool_call_id": f"tc_{idx:03d}_{j}",
                        "tool": "edit_code" if j % 2 == 0 else "run_check",
                        "target": rel,
                        "symbol": fn_name,
                        "params": arg_obj,
                        "dry_run": False,
                    }
                )
            else:
                chunk_items.append(
                    {
                        "id": f"call_{idx}_{j}",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(arg_obj),
                        },
                    }
                )
        payload = (
            {"tool_calls": chunk_items, "status": "ok"}
            if style != 1
            else {"plan_step": idx, "actions": chunk_items, "verified": True}
        )
        docs.append(json.dumps(payload, indent=2) + "\n")
    return docs


def sample_token_chunks(
    files: list[Path],
    tokenizer: Any,
    *,
    seq_len: int,
    n_chunks: int,
    rng: random.Random,
    include_tool_calls: int = 0,
    boundary_bias: float = 0.0,
) -> list[list[int]]:
    """Sample fixed-length token chunks balanced across Python, Swift, HTML, and Tool-Call JSON."""
    by_ext: dict[str, list[Path]] = {".py": [], ".swift": [], ".html": [], ".json": []}
    for f in files:
        if f.suffix in by_ext:
            by_ext[f.suffix].append(f)

    token_pools: dict[str, list[tuple[list[int], list[int]]]] = {}
    for ext, flist in by_ext.items():
        pool: list[tuple[list[int], list[int]]] = []
        for f in flist:
            txt = _read_text_safe(f)
            if len(txt) < 300:
                continue
            ids = tokenizer.encode(txt)
            if len(ids) < seq_len + 8:
                continue
            # Also locate natural boundary token offsets for realistic prefix sampling
            b_starts: list[int] = [0]
            if boundary_bias > 0.0:
                lines = txt.splitlines(keepends=True)
                char_pos = 0
                cand_chars: list[int] = []
                for ln in lines:
                    st = ln.lstrip()
                    if st.startswith(
                        ("def ", "class ", "async def ", "struct ", "func ", "extension ", "<!DOCTYPE", "<html", "<div", "<script", "{")
                    ):
                        cand_chars.append(char_pos)
                    char_pos += len(ln)
                if cand_chars and len(txt) > 0:
                    max_s = len(ids) - seq_len
                    for cp in cand_chars[:24]:
                        est = int((cp / len(txt)) * len(ids))
                        if 0 <= est <= max_s:
                            b_starts.append(est)
            pool.append((ids, b_starts))
        if pool:
            token_pools[ext] = pool

    if include_tool_calls > 0 and by_ext[".py"]:
        tc_docs = _synthesize_tool_call_docs(by_ext[".py"], rng, count=include_tool_calls)
        tc_pool = []
        for d in tc_docs:
            ids = tokenizer.encode(d)
            if len(ids) >= seq_len:
                tc_pool.append((ids, [0]))
            elif len(ids) >= 64:
                rep = ids * ((seq_len // len(ids)) + 2)
                tc_pool.append((rep, [0]))
        if tc_pool:
            token_pools["tool_json"] = tc_pool

    desired_weights = {
        ".py": 0.44,
        "tool_json": 0.18,
        ".swift": 0.19,
        ".html": 0.14,
        ".json": 0.05,
    }
    active = {k: desired_weights.get(k, 0.1) for k in token_pools}
    w_sum = sum(active.values())
    keys = list(active.keys())
    probs = [active[k] / w_sum for k in keys]

    chunks: list[list[int]] = []
    for _ in range(n_chunks):
        mod = rng.choices(keys, weights=probs, k=1)[0]
        doc_ids, b_starts = rng.choice(token_pools[mod])
        max_start = max(0, len(doc_ids) - seq_len)
        if boundary_bias > 0.0 and b_starts and rng.random() < boundary_bias:
            start = min(max_start, rng.choice(b_starts))
        else:
            start = rng.randint(0, max_start)
        chunks.append(doc_ids[start : start + seq_len])
    return chunks


def generate_on_policy_rollouts(
    target_model: Any,
    prefixes: list[list[int]],
    *,
    gen_len: int = 128,
    batch_size: int = 32,
) -> list[list[int]]:
    """Fast batched greedy autoregressive rollouts from the frozen target model."""
    from mlx_lm.models.cache import make_prompt_cache

    rollouts: list[list[int]] = []
    for b0 in range(0, len(prefixes), batch_size):
        batch = prefixes[b0 : b0 + batch_size]
        x = mx.array(batch, dtype=mx.int32)
        cache = make_prompt_cache(target_model)
        logits, _, _ = target_forward_with_hidden(
            target_model, x, cache=cache, tap_layers=(), last_token_only=True
        )
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(nxt)
        seqs = [list(row) + [int(t)] for row, t in zip(batch, nxt.tolist())]
        for _ in range(gen_len - 1):
            lg, _, _ = target_forward_with_hidden(
                target_model,
                nxt[:, None],
                cache=cache,
                tap_layers=(),
                last_token_only=True,
            )
            nxt = mx.argmax(lg[:, -1, :], axis=-1)
            mx.eval(nxt)
            for s, t in zip(seqs, nxt.tolist()):
                s.append(int(t))
        rollouts.extend(seqs)
    return rollouts


def extract_teacher_dataset(
    target_model: Any,
    sequences: list[list[int]],
    *,
    tap_layers: tuple[int, ...],
    anchor_start: int,
    anchor_stride: int,
    block_size: int,
    top_m: int = 16,
    batch_size: int = 8,
) -> dict[str, np.ndarray]:
    """Run frozen target model once per sequence to extract taps (bf16 u16) + top-M teacher probs."""
    n_seq = len(sequences)
    seq_len = len(sequences[0])
    num_taps = len(tap_layers) + 1
    d_target = int(target_model.args.hidden_size)

    taps_u16 = np.empty((n_seq, seq_len, num_taps, d_target), dtype=np.uint16)
    tokens_i32 = np.asarray(sequences, dtype=np.int32)
    top_ids_i32 = np.empty((n_seq, seq_len, top_m), dtype=np.int32)
    top_probs_f16 = np.empty((n_seq, seq_len, top_m), dtype=np.float16)

    for b0 in range(0, n_seq, batch_size):
        b1 = min(n_seq, b0 + batch_size)
        xb = mx.array(tokens_i32[b0:b1], dtype=mx.int32)
        logits, h_final, taps_stack = target_forward_with_hidden(
            target_model, xb, cache=None, tap_layers=tap_layers, last_token_only=False
        )
        taps_bf16_u16 = (
            taps_stack if taps_stack is not None else h_final[:, :, None, :]
        ).astype(mx.bfloat16).view(mx.uint16)

        logits_f32 = logits.astype(mx.float32)
        top_idx = mx.argpartition(-logits_f32, kth=top_m - 1, axis=-1)[..., :top_m]
        top_z = mx.take_along_axis(logits_f32, top_idx, axis=-1)
        order = mx.argsort(-top_z, axis=-1)
        sorted_ids = mx.take_along_axis(top_idx, order, axis=-1).astype(mx.int32)
        sorted_z = mx.take_along_axis(top_z, order, axis=-1)
        lse = mx.logsumexp(logits_f32, axis=-1, keepdims=True)
        sorted_probs = mx.exp(sorted_z - lse).astype(mx.float16)

        mx.eval(taps_bf16_u16, sorted_ids, sorted_probs)
        taps_u16[b0:b1] = np.array(taps_bf16_u16)
        top_ids_i32[b0:b1] = np.array(sorted_ids)
        top_probs_f16[b0:b1] = np.array(sorted_probs)

    anchors = []
    max_s = seq_len - block_size - 1
    for si in range(n_seq):
        for s in range(max(1, anchor_start), max_s + 1, anchor_stride):
            anchors.append((si, s))
    return {
        "taps_u16": taps_u16,
        "tokens_i32": tokens_i32,
        "top_ids_i32": top_ids_i32,
        "top_probs_f16": top_probs_f16,
        "anchors": np.asarray(anchors, dtype=np.int32),
    }


def make_window_batch_from_pools(
    pools: list[dict[str, np.ndarray]],
    pool_weights: list[float],
    batch_size: int,
    context_window: int,
    block_size: int,
    rng: np.random.Generator,
    *,
    short_ctx_prob: float = 0.15,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array | None]:
    """Sample a mixed sliding-window batch across on-policy and teacher-forced pools."""
    probs = np.asarray(pool_weights, dtype=np.float64)
    probs /= probs.sum()
    counts = rng.multinomial(batch_size, probs)

    taps_w_l, tok_in_l = [], []
    tgt_ids_l, tgt_h_l, top_ids_l, top_probs_l = [], [], [], []
    w_ar = np.arange(-context_window, 0, dtype=np.int32)[None, :]
    k_ar = np.arange(block_size, dtype=np.int32)[None, :]

    for pool, cnt in zip(pools, counts):
        if cnt <= 0:
            continue
        anchors = pool["anchors"]
        pick = rng.integers(0, len(anchors), size=cnt)
        si = anchors[pick, 0]
        s = anchors[pick, 1]
        si_col = si[:, None]

        # Exact causal alignment: taps at [s-W .. s-1], anchor token at s
        taps_win = pool["taps_u16"][si_col, s[:, None] + w_ar]  # [cnt, W, n_taps, D]
        anchor_tok = pool["tokens_i32"][si, s]  # [cnt]

        pos_idx = s[:, None] + k_ar  # [cnt, K]
        tgt_h = pool["taps_u16"][si_col, pos_idx, -1, :]  # [cnt, K, D]
        top_ids = pool["top_ids_i32"][si_col, pos_idx]  # [cnt, K, M]
        top_probs = pool["top_probs_f16"][si_col, pos_idx]  # [cnt, K, M]
        tgt_ids = top_ids[:, :, 0]

        taps_w_l.append(taps_win)
        tok_in_l.append(anchor_tok)
        tgt_ids_l.append(tgt_ids)
        tgt_h_l.append(tgt_h)
        top_ids_l.append(top_ids)
        top_probs_l.append(top_probs)

    taps_w = mx.array(np.concatenate(taps_w_l, axis=0)).view(mx.bfloat16)
    tok_in = mx.array(np.concatenate(tok_in_l, axis=0), dtype=mx.int32)
    tgt_ids = mx.array(np.concatenate(tgt_ids_l, axis=0), dtype=mx.int32)
    tgt_h = mx.array(np.concatenate(tgt_h_l, axis=0)).view(mx.bfloat16)
    top_ids = mx.array(np.concatenate(top_ids_l, axis=0), dtype=mx.int32)
    top_probs = mx.array(np.concatenate(top_probs_l, axis=0), dtype=mx.float16)

    # Randomly simulate short prompts (< W) so ctx_valid_mask path is 100% calibrated
    ctx_mask = None
    if short_ctx_prob > 0.0 and context_window > 16 and rng.random() < short_ctx_prob:
        valid_len = int(rng.integers(12, context_window))
        m_np = np.zeros((1, 1, 1, context_window), dtype=np.float32)
        m_np[:, :, :, : context_window - valid_len] = -1e9
        ctx_mask = mx.array(m_np, dtype=mx.float32)

    return taps_w, tok_in, tgt_ids, tgt_h, top_ids, top_probs, ctx_mask


def evaluate_pool(
    drafter: PHOTONDrafter,
    target_model: Any,
    pool: dict[str, np.ndarray],
    *,
    context_window: int,
    block_size: int,
    alpha_rec: float,
    kl_weight: float,
    batch_size: int = 64,
    max_samples: int = 512,
) -> dict[str, Any]:
    """Evaluate v2 drafter on validation pool with full W-window context."""
    drafter.eval()
    anchors = pool["anchors"]
    step = max(1, len(anchors) // max_samples)
    chosen = anchors[::step][:max_samples]
    w_ar = np.arange(-context_window, 0, dtype=np.int32)[None, :]
    k_ar = np.arange(block_size, dtype=np.int32)[None, :]

    loss_tot_sum, loss_tok_sum, loss_rec_sum, cos_sum = 0.0, 0.0, 0.0, 0.0
    conf_correct = 0
    pos_correct = np.zeros(block_size, dtype=np.int64)
    pos_prefix = np.zeros(block_size, dtype=np.int64)
    n_total = 0

    for b0 in range(0, len(chosen), batch_size):
        sub = chosen[b0 : b0 + batch_size]
        si = sub[:, 0]
        s = sub[:, 1]
        si_col = si[:, None]
        pos_idx = s[:, None] + k_ar

        taps_w = mx.array(pool["taps_u16"][si_col, s[:, None] + w_ar]).view(mx.bfloat16)
        tok_in = mx.array(pool["tokens_i32"][si, s], dtype=mx.int32)
        anchor_emb = target_model.model.embed_tokens(tok_in)
        tgt_h = mx.array(pool["taps_u16"][si_col, pos_idx, -1, :]).view(mx.bfloat16)
        top_ids = mx.array(pool["top_ids_i32"][si_col, pos_idx], dtype=mx.int32)
        top_probs = mx.array(pool["top_probs_f16"][si_col, pos_idx], dtype=mx.float16)
        tgt_ids = top_ids[:, :, 0]

        logits, h_hat, conf_logit = drafter.forward_window_logits(
            taps_w, anchor_emb, target_model=target_model, block_size=block_size
        )
        loss, metrics = compute_photon_draft_loss(
            logits,
            h_hat,
            tgt_ids,
            tgt_h,
            teacher_top_ids=top_ids,
            teacher_top_probs=top_probs,
            conf_logit=conf_logit,
            alpha_rec=alpha_rec,
            kl_weight=kl_weight,
            pos_decay=0.82,
        )
        preds = mx.argmax(logits, axis=-1)
        if conf_logit is not None:
            conf_prob = mx.sigmoid(conf_logit.squeeze(-1).astype(mx.float32))
            mx.eval(loss, metrics["loss_token"], metrics["loss_rec"], metrics["cos_sim"], preds, conf_prob)
        else:
            conf_prob = None
            mx.eval(loss, metrics["loss_token"], metrics["loss_rec"], metrics["cos_sim"], preds)

        nb = len(sub)
        n_total += nb
        loss_tot_sum += float(loss.item()) * nb
        loss_tok_sum += float(metrics["loss_token"].item()) * nb
        loss_rec_sum += float(metrics["loss_rec"].item()) * nb
        cos_sum += float(metrics["cos_sim"].item()) * nb

        matches = np.array(preds) == np.array(tgt_ids)
        pos_correct += matches.sum(axis=0)
        cum_match = np.cumprod(matches, axis=1)
        pos_prefix += cum_match.sum(axis=0)
        if conf_prob is not None:
            pred_hit0 = np.array(conf_prob) >= 0.5
            conf_correct += int((pred_hit0 == matches[:, 0]).sum())

    pos_acc = [round(float(c / max(1, n_total)), 4) for c in pos_correct]
    pos_surv = [round(float(c / max(1, n_total)), 4) for c in pos_prefix]
    expected_tau = round(1.0 + float(sum(pos_surv)), 4)
    expected_tau_k4 = round(1.0 + float(sum(pos_surv[:4])), 4)
    return {
        "n_samples": n_total,
        "loss_total": round(loss_tot_sum / max(1, n_total), 4),
        "loss_token": round(loss_tok_sum / max(1, n_total), 4),
        "loss_rec": round(loss_rec_sum / max(1, n_total), 4),
        "cos_sim": round(cos_sum / max(1, n_total), 4),
        "conf_acc": round(conf_correct / max(1, n_total), 4),
        "pos_acc": pos_acc,
        "pos_survival": pos_surv,
        "expected_tau_k4": expected_tau_k4,
        "expected_tau": expected_tau,
    }


def build_heldout_benchmark_prompts(
    test_files: list[Path], tokenizer: Any, max_prompts: int = 12, seed: int = 42
) -> list[dict[str, Any]]:
    """Build exact v1-identical held-out benchmark prompts strictly from held-out test files."""
    rng = random.Random(seed + 101)
    by_ext: dict[str, list[Path]] = {".py": [], ".json": [], ".html": [], ".swift": []}
    for f in test_files:
        if f.suffix in by_ext:
            by_ext[f.suffix].append(f)

    prompts: list[dict[str, Any]] = []

    def _add_from_files(files: list[Path], domain: str, limit: int, prompt_tokens: int = 112):
        added = 0
        for f in files:
            if added >= limit:
                break
            txt = _read_text_safe(f)
            ids = tokenizer.encode(txt)
            if len(ids) < prompt_tokens + 16:
                continue
            lines = txt.splitlines(keepends=True)
            start_line = 0
            for li, ln in enumerate(lines[: min(80, len(lines))]):
                st = ln.lstrip()
                if st.startswith(("def ", "class ", "struct ", "func ", "<!DOCTYPE", "<html", "<div", "{")):
                    start_line = li
                    break
            sub_txt = "".join(lines[start_line:])
            sub_ids = tokenizer.encode(sub_txt)
            if len(sub_ids) < prompt_tokens + 16:
                sub_ids = ids
            chunk = sub_ids[:prompt_tokens]
            try:
                rel = str(f.resolve().relative_to(REPO_ROOT.resolve()))
            except ValueError:
                rel = f.name
            prompts.append(
                {
                    "id": f"{domain}_{added}",
                    "domain": domain,
                    "source_file": rel,
                    "prompt_ids": chunk,
                }
            )
            added += 1

    _add_from_files(by_ext[".py"], "python", 4)
    _add_from_files(by_ext[".json"], "json", 2, prompt_tokens=64)
    _add_from_files(by_ext[".html"], "html", 2, prompt_tokens=64)
    _add_from_files(by_ext[".swift"], "swift", 2)

    if by_ext[".py"]:
        tc_docs = _synthesize_tool_call_docs(by_ext[".py"], rng, count=4)
        for i, doc in enumerate(tc_docs[:2]):
            ids = tokenizer.encode(doc)
            cut = max(32, min(96, len(ids) // 2))
            prompts.append(
                {
                    "id": f"tool_call_{i}",
                    "domain": "tool_call",
                    "source_file": f"heldout_ast_tool_call_{i}",
                    "prompt_ids": ids[:cut],
                }
            )

    return prompts[:max_prompts]


def run_real_benchmark(
    target_model: Any,
    tokenizer: Any,
    checkpoint_dir: Path,
    test_files: list[Path],
    *,
    split_info: dict[str, Any],
    max_prompts: int = 12,
    max_tokens: int = 128,
    block_sizes: tuple[int, ...] = (4, 8),
    fuse_bits: int = 4,
    adaptive_params: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run real lossless speculative decoding benchmark across Mode A (K=4), Mode B (K=8), Mode C (adaptive_k)."""
    drafter = PHOTONDrafter.from_pretrained(checkpoint_dir, fuse_bits=fuse_bits)
    eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())
    prompts = build_heldout_benchmark_prompts(test_files, tokenizer, max_prompts=max_prompts, seed=seed)

    adp = dict(
        adaptive_pre_thresh=0.58,
        adaptive_pos0_min=0.22,
        adaptive_verify_per_tok_ratio=0.098,
        adaptive_draft_cost_ratio=0.30,
        adaptive_prob_calibration=0.96,
    )
    if adaptive_params:
        adp.update(adaptive_params)

    # Warmup shaders & compiled Metal graphs across all modes
    warm_ids = prompts[0]["prompt_ids"][:64]
    for _ in range(2):
        vanilla_autoregressive_generate(target_model, warm_ids, max_tokens=24, eos_token_ids=eos_ids)
        for k in block_sizes:
            photon_speculative_generate(
                target_model, drafter, warm_ids, max_tokens=24, block_size=k, eos_token_ids=eos_ids
            )
        photon_speculative_generate(
            target_model,
            drafter,
            warm_ids,
            max_tokens=24,
            block_size=max(block_sizes),
            adaptive_k=True,
            eos_token_ids=eos_ids,
            **adp,
        )

    mx.reset_peak_memory()
    per_prompt: list[dict[str, Any]] = []

    def _new_agg(max_k: int) -> dict[str, Any]:
        return {
            "decode_sec": 0.0,
            "decode_tokens": 0,
            "steps": 0,
            "draft_ms": 0.0,
            "verify_ms": 0.0,
            "total_drafted": 0,
            "total_accepted": 0,
            "per_pos_trials": [0] * max_k,
            "per_pos_accepted": [0] * max_k,
            "per_pos_direct_match": [0] * max_k,
            "exact_tokens": 0,
            "compared_tokens": 0,
            "exact_prompts": 0,
            "early_exit_skips": 0,
            "k_histogram": {},
            "ttft_ms": [],
        }

    modes: list[tuple[str, int, bool]] = [(f"photon_k{k}", k, False) for k in block_sizes]
    modes.append(("photon_adaptive", max(block_sizes), True))

    agg: dict[str, dict[str, Any]] = {
        "baseline_ar": {"decode_sec": 0.0, "decode_tokens": 0, "steps": 0, "ttft_ms": []},
    }
    for m_name, k, _ in modes:
        agg[m_name] = _new_agg(k)

    for item in prompts:
        pids = item["prompt_ids"]
        ar_toks, ar_st = vanilla_autoregressive_generate(
            target_model, pids, max_tokens=max_tokens, temperature=0.0, eos_token_ids=eos_ids
        )
        agg["baseline_ar"]["decode_sec"] += ar_st.decode_sec
        agg["baseline_ar"]["decode_tokens"] += max(0, ar_st.generated_tokens - 1)
        agg["baseline_ar"]["steps"] += ar_st.verify_steps
        agg["baseline_ar"]["ttft_ms"].append(ar_st.ttft_ms)

        rec: dict[str, Any] = {
            "id": item["id"],
            "domain": item["domain"],
            "source_file": item["source_file"],
            "prompt_tokens": len(pids),
            "generated_tokens": len(ar_toks),
            "baseline_ar": {
                "decode_tok_s": round(ar_st.decode_tok_s, 2),
                "decode_sec": round(ar_st.decode_sec, 4),
                "ttft_ms": round(ar_st.ttft_ms, 2),
            },
        }

        mode_strs = []
        for m_name, k, is_adp in modes:
            sp_toks, sp_st = photon_speculative_generate(
                target_model,
                drafter,
                pids,
                max_tokens=max_tokens,
                block_size=k,
                adaptive_k=is_adp,
                temperature=0.0,
                eos_token_ids=eos_ids,
                **(adp if is_adp else {}),
            )
            n_cmp = max(len(ar_toks), len(sp_toks))
            n_eq = sum(1 for a, b in zip(ar_toks, sp_toks) if a == b)
            is_exact = ar_toks == sp_toks
            speedup = sp_st.decode_tok_s / ar_st.decode_tok_s if ar_st.decode_tok_s > 0 else 0.0

            ak = agg[m_name]
            ak["decode_sec"] += sp_st.decode_sec
            ak["decode_tokens"] += max(0, sp_st.generated_tokens - 1)
            ak["steps"] += sp_st.verify_steps
            ak["draft_ms"] += sp_st.draft_ms_total
            ak["verify_ms"] += sp_st.verify_ms_total
            ak["total_drafted"] += sp_st.total_drafted
            ak["total_accepted"] += sp_st.total_accepted
            ak["exact_tokens"] += n_eq
            ak["compared_tokens"] += n_cmp
            ak["exact_prompts"] += int(is_exact)
            ak["early_exit_skips"] += sp_st.early_exit_skips
            ak["ttft_ms"].append(sp_st.ttft_ms)
            for kv_k, kv_v in sp_st.k_histogram.items():
                ak["k_histogram"][str(kv_k)] = ak["k_histogram"].get(str(kv_k), 0) + kv_v
            for j in range(k):
                ak["per_pos_trials"][j] += sp_st.per_pos_trials[j]
                ak["per_pos_accepted"][j] += sp_st.per_pos_accepted[j]
                ak["per_pos_direct_match"][j] += sp_st.per_pos_direct_match[j]

            m_rec: dict[str, Any] = {
                "exact_match": is_exact,
                "exact_tokens": n_eq,
                "compared_tokens": n_cmp,
                "tau": round(sp_st.mean_tokens_per_step, 3),
                "acceptance_rate": round(sp_st.acceptance_rate, 4),
                "per_pos_acceptance": [round(x, 4) for x in sp_st.per_position_acceptance_rates()],
                "mean_draft_ms": round(sp_st.mean_draft_ms, 3),
                "mean_verify_ms": round(sp_st.mean_verify_ms, 3),
                "drafter_kv_bytes": sp_st.drafter_kv_bytes,
                "decode_tok_s": round(sp_st.decode_tok_s, 2),
                "speedup_vs_ar": round(speedup, 3),
            }
            if is_adp:
                m_rec["early_exit_skips"] = sp_st.early_exit_skips
                m_rec["k_histogram"] = {str(kk): vv for kk, vv in sorted(sp_st.k_histogram.items())}
            rec[m_name] = m_rec
            label = "Adp" if is_adp else f"K={k}"
            mode_strs.append(
                f"{label}: {m_rec['decode_tok_s']:6.1f} tok/s "
                f"({m_rec['speedup_vs_ar']:.2f}x, tau={m_rec['tau']:.2f}, exact={is_exact})"
            )

        per_prompt.append(rec)
        print(
            f"  [{item['id']:>11s}] AR={ar_st.decode_tok_s:6.1f} tok/s | " + " | ".join(mode_strs),
            flush=True,
        )

    ar_tok_s = (
        agg["baseline_ar"]["decode_tokens"] / agg["baseline_ar"]["decode_sec"]
        if agg["baseline_ar"]["decode_sec"] > 0
        else 0.0
    )

    summary: dict[str, Any] = {
        "baseline_ar": {
            "total_decode_tokens": agg["baseline_ar"]["decode_tokens"],
            "total_decode_sec": round(agg["baseline_ar"]["decode_sec"], 4),
            "decode_tok_s": round(ar_tok_s, 2),
            "mean_step_ms": round(
                1000.0 * agg["baseline_ar"]["decode_sec"] / max(1, agg["baseline_ar"]["steps"]), 3
            ),
            "mean_ttft_ms": round(float(np.mean(agg["baseline_ar"]["ttft_ms"])), 2),
        }
    }

    for m_name, k, is_adp in modes:
        ak = agg[m_name]
        k_tok_s = ak["decode_tokens"] / ak["decode_sec"] if ak["decode_sec"] > 0 else 0.0
        tau = ak["decode_tokens"] / max(1, ak["steps"])
        pos_acc = [
            round(a / max(1, t), 4) for a, t in zip(ak["per_pos_accepted"], ak["per_pos_trials"])
        ]
        pos_direct = [
            round(m / max(1, t), 4) for m, t in zip(ak["per_pos_direct_match"], ak["per_pos_trials"])
        ]
        s_entry: dict[str, Any] = {
            "block_size": k,
            "adaptive_k": is_adp,
            "exact_match_prompts": ak["exact_prompts"],
            "total_prompts": len(prompts),
            "exact_match_all_prompts": ak["exact_prompts"] == len(prompts),
            "exact_match_tokens": ak["exact_tokens"],
            "compared_tokens": ak["compared_tokens"],
            "exact_match_token_rate": round(ak["exact_tokens"] / max(1, ak["compared_tokens"]), 6),
            "mean_tau": round(tau, 3),
            "acceptance_rate": round(ak["total_accepted"] / max(1, ak["total_drafted"]), 4),
            "per_pos_acceptance_rate": pos_acc,
            "per_pos_direct_match_rate": pos_direct,
            "mean_draft_ms": round(ak["draft_ms"] / max(1, ak["steps"]), 3),
            "mean_verify_ms": round(ak["verify_ms"] / max(1, ak["steps"]), 3),
            "drafter_persistent_kv_bytes": drafter.persistent_kv_bytes,
            "total_decode_tokens": ak["decode_tokens"],
            "total_decode_sec": round(ak["decode_sec"], 4),
            "decode_tok_s": round(k_tok_s, 2),
            "speedup_vs_ar": round(k_tok_s / ar_tok_s if ar_tok_s > 0 else 0.0, 3),
            "mean_ttft_ms": round(float(np.mean(ak["ttft_ms"])), 2),
        }
        if is_adp:
            s_entry["early_exit_skips"] = ak["early_exit_skips"]
            s_entry["k_histogram"] = ak["k_histogram"]
            s_entry["adaptive_params"] = adp
        summary[m_name] = s_entry

    git_commit = ""
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "version": "v2",
        "git_commit": git_commit,
        "hardware": {
            "machine": platform.machine(),
            "platform": platform.platform(),
            "mlx_version": mx.__version__,
            "mlx_lm_version": mlx_lm.__version__,
            "device": str(mx.default_device()),
            "bench_peak_mlx_mem_mb": round(mx.get_peak_memory() / 1e6, 2),
        },
        "target_model": drafter.config.target_model_id,
        "drafter": {
            "checkpoint_dir": str(checkpoint_dir),
            "config": drafter.config.to_dict(),
            "param_count": drafter.count_parameters(),
            "weight_mb": round(drafter.weight_bytes() / 1e6, 2),
            "fuse_bits": int(fuse_bits),
            "persistent_kv_bytes": drafter.persistent_kv_bytes,
        },
        "corpus_split": split_info,
        "benchmark_settings": {
            "num_prompts": len(prompts),
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "block_sizes": list(block_sizes),
            "adaptive_k_candidates": [0, 2, 4, 8],
        },
        "summary": summary,
        "per_prompt": per_prompt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark PHOTON-Draft v2 in MLX")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--target-model-id", type=str, default="mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit")
    parser.add_argument("--output-dir", type=str, default="output/photon_draft")
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--context-window", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3.2e-4)
    parser.add_argument("--alpha-rec", type=float, default=0.3)
    parser.add_argument("--kl-weight", type=float, default=0.60)
    parser.add_argument("--n-tf-chunks", type=int, default=544)
    parser.add_argument("--n-onpolicy", type=int, default=448)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--max-bench-prompts", type=int, default=12)
    parser.add_argument("--bench-max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-fuse-q8", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    mx.random.seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    model_path = Path(args.model_path) if args.model_path else resolve_default_model_path()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[PHOTON-Draft v2] Loading target model from {model_path} ...", flush=True)
    t_load = time.perf_counter()
    target_model, tokenizer = mlx_lm.load(str(model_path))
    target_model.eval()
    target_model.freeze()
    t_args = target_model.args
    n_tgt_layers = int(t_args.num_hidden_layers)
    d_tgt = int(t_args.hidden_size)
    n_heads = int(t_args.num_attention_heads)
    n_kv_heads = int(t_args.num_key_value_heads)
    head_dim = d_tgt // n_heads
    inter_dim = int(t_args.intermediate_size)
    rope_theta = float(getattr(t_args, "rope_theta", 1000000.0))
    print(
        f"[PHOTON-Draft v2] Loaded target in {time.perf_counter() - t_load:.2f}s | "
        f"D={d_tgt}, V={t_args.vocab_size}, L={n_tgt_layers}, H={n_heads}/{n_kv_heads}, "
        f"inter={inter_dim}, active={mx.get_active_memory()/1e6:.1f} MB",
        flush=True,
    )

    train_files, val_files, test_files = discover_and_split_files(REPO_ROOT, seed=args.seed)
    split_info = {
        "train_files_count": len(train_files),
        "val_files_count": len(val_files),
        "test_files_count": len(test_files),
        "train_test_overlap": len(set(train_files) & set(test_files)),
        "val_test_overlap": len(set(val_files) & set(test_files)),
        "test_files_sample": [str(p.resolve().relative_to(REPO_ROOT.resolve())) for p in test_files[:10]],
    }
    print(
        f"[PHOTON-Draft v2] Strict file split: train={len(train_files)}, val={len(val_files)}, "
        f"test={len(test_files)} (overlap=0)",
        flush=True,
    )

    # Select early, mid, late, and pre-tail target tap layers (+ automatic final h_final)
    pre_tail = max(1, n_tgt_layers - args.num_layers - 1)
    tap_layers = tuple(
        sorted(
            {
                max(1, n_tgt_layers // 12),
                max(2, n_tgt_layers // 3),
                max(3, (2 * n_tgt_layers) // 3),
                pre_tail,
            }
        )
    )
    W = int(args.context_window)

    cfg = PHOTONDraftConfig(
        target_hidden_size=d_tgt,
        vocab_size=int(t_args.vocab_size),
        draft_hidden_size=d_tgt,
        intermediate_size=inter_dim,
        num_layers=int(args.num_layers),
        num_heads=n_heads,
        num_kv_heads=n_kv_heads,
        head_dim=head_dim,
        prefix_len=4,
        context_window=W,
        max_block_size=16,
        default_block_size=args.block_size,
        tap_layers=tap_layers,
        u_bottleneck_dim=384,
        rms_norm_eps=float(getattr(t_args, "rms_norm_eps", 1e-6)),
        rope_theta=rope_theta,
        qkv_bias=True,
        use_qk_norm=False,
        use_out_proj=False,
        tie_target_lm_head=True,
        bidirectional_block=True,
        use_early_exit_gate=True,
        warm_start_mode="tail",
        dropout=0.05,
        architecture_version=2,
        target_model_id=args.target_model_id,
        dtype="bfloat16",
    )

    if not args.skip_train:
        rng = random.Random(args.seed)
        np_rng = np.random.default_rng(args.seed)

        print(
            f"[PHOTON-Draft v2] Sampling train/val chunks (tf={args.n_tf_chunks}, on_policy={args.n_onpolicy}, W={W}) ...",
            flush=True,
        )
        t_data0 = time.perf_counter()
        tf_train_seqs = sample_token_chunks(
            train_files,
            tokenizer,
            seq_len=256,
            n_chunks=args.n_tf_chunks,
            rng=rng,
            include_tool_calls=96,
            boundary_bias=0.35,
        )
        tf_val_seqs = sample_token_chunks(
            val_files,
            tokenizer,
            seq_len=256,
            n_chunks=24,
            rng=rng,
            include_tool_calls=6,
            boundary_bias=0.5,
        )
        op_train_prefixes = sample_token_chunks(
            train_files,
            tokenizer,
            seq_len=96,
            n_chunks=args.n_onpolicy,
            rng=rng,
            include_tool_calls=96,
            boundary_bias=0.5,
        )
        op_val_prefixes = sample_token_chunks(
            val_files,
            tokenizer,
            seq_len=96,
            n_chunks=24,
            rng=rng,
            include_tool_calls=6,
            boundary_bias=0.5,
        )

        op_train_seqs = generate_on_policy_rollouts(
            target_model, op_train_prefixes, gen_len=args.gen_len, batch_size=32
        )
        op_val_seqs = generate_on_policy_rollouts(
            target_model, op_val_prefixes, gen_len=args.gen_len, batch_size=24
        )
        print(
            f"[PHOTON-Draft v2] Generated {len(op_train_seqs)} train + {len(op_val_seqs)} val on-policy rollouts "
            f"(gen_len={args.gen_len}) in {time.perf_counter() - t_data0:.1f}s",
            flush=True,
        )

        t_ext0 = time.perf_counter()
        pool_tf_train = extract_teacher_dataset(
            target_model,
            tf_train_seqs,
            tap_layers=tap_layers,
            anchor_start=W,
            anchor_stride=1,
            block_size=args.block_size,
            top_m=16,
            batch_size=8,
        )
        pool_op_train = extract_teacher_dataset(
            target_model,
            op_train_seqs,
            tap_layers=tap_layers,
            anchor_start=95,
            anchor_stride=1,
            block_size=args.block_size,
            top_m=16,
            batch_size=8,
        )
        pool_op_val = extract_teacher_dataset(
            target_model,
            op_val_seqs,
            tap_layers=tap_layers,
            anchor_start=95,
            anchor_stride=2,
            block_size=args.block_size,
            top_m=16,
            batch_size=8,
        )
        pool_tf_val = extract_teacher_dataset(
            target_model,
            tf_val_seqs,
            tap_layers=tap_layers,
            anchor_start=W,
            anchor_stride=4,
            block_size=args.block_size,
            top_m=16,
            batch_size=8,
        )
        mx.clear_cache()
        print(
            f"[PHOTON-Draft v2] Extracted features in {time.perf_counter() - t_ext0:.1f}s | "
            f"taps={tap_layers} | train anchors: op={len(pool_op_train['anchors'])}, tf={len(pool_tf_train['anchors'])} | "
            f"val anchors: op={len(pool_op_val['anchors'])}, tf={len(pool_tf_val['anchors'])} | "
            f"MLX active={mx.get_active_memory()/1e6:.1f} MB",
            flush=True,
        )

        drafter = PHOTONDrafter(cfg)
        drafter.set_dtype(mx.float32)
        n_copied = drafter.init_from_target_tail(target_model)
        n_lora = 0
        if args.lora_rank > 0:
            n_lora = drafter.enable_lora(
                rank=args.lora_rank,
                alpha=float(args.lora_rank),
                target_modules=("gate_proj", "up_proj", "down_proj"),
            )
        drafter.train()
        mx.eval(drafter.parameters())
        from mlx.utils import tree_flatten

        n_train_params = sum(
            v.size for k, v in tree_flatten(drafter.trainable_parameters()) if "base_" not in k
        )
        print(
            f"[PHOTON-Draft v2] Warm-started {n_copied} tail layers + out_norm | LoRA-wrapped {n_lora} MLP projs "
            f"(r={args.lora_rank}) | trainable={n_train_params/1e6:.2f}M / total={drafter.count_parameters()/1e6:.2f}M | "
            f"O(1) KV ring={cfg.ring_kv_bytes/1024:.1f} KB",
            flush=True,
        )

        warmup_steps = min(150, max(30, args.steps // 15))

        def lr_for_step(step: int) -> float:
            if step < warmup_steps:
                return args.lr * float(step + 1) / float(warmup_steps)
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            min_lr = args.lr * 0.06
            return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))

        optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.03)

        def loss_fn(model, taps_w, tok_in, tgt_ids, tgt_h, top_ids, top_probs, ctx_mask, k_step):
            anchor_emb = target_model.model.embed_tokens(tok_in)
            logits, h_hat, conf_logit = model.forward_window_logits(
                taps_w,
                anchor_emb,
                target_model=target_model,
                block_size=k_step,
                ctx_valid_mask=ctx_mask,
            )
            return compute_photon_draft_loss(
                logits,
                h_hat,
                tgt_ids,
                tgt_h,
                teacher_top_ids=top_ids,
                teacher_top_probs=top_probs,
                conf_logit=conf_logit,
                alpha_rec=args.alpha_rec,
                kl_weight=args.kl_weight,
                norm_weight=0.05,
                conf_weight=0.15,
                pos_decay=0.82,
            )

        value_and_grad_fn = nn.value_and_grad(drafter, loss_fn)

        def train_step(taps_w, tok_in, tgt_ids, tgt_h, top_ids, top_probs, ctx_mask, k_step):
            (loss, metrics), grads = value_and_grad_fn(
                drafter, taps_w, tok_in, tgt_ids, tgt_h, top_ids, top_probs, ctx_mask, k_step
            )
            grads, grad_norm = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(drafter, grads)
            return (
                loss,
                metrics["loss_token"],
                metrics["loss_rec"],
                metrics["cos_sim"],
                metrics["acc_pos0"],
                grad_norm,
            )

        train_pools = [pool_op_train, pool_tf_train]
        train_weights = [0.68, 0.32]

        init_val_op = evaluate_pool(
            drafter,
            target_model,
            pool_op_val,
            context_window=W,
            block_size=args.block_size,
            alpha_rec=args.alpha_rec,
            kl_weight=args.kl_weight,
        )
        print(
            f"  [step    0] val_op: loss={init_val_op['loss_total']:.3f} "
            f"tok={init_val_op['loss_token']:.3f} rec={init_val_op['loss_rec']:.3f} "
            f"cos={init_val_op['cos_sim']:.3f} p0={init_val_op['pos_acc'][0]:.3f} "
            f"tau4={init_val_op['expected_tau_k4']:.2f} tau8={init_val_op['expected_tau']:.2f}",
            flush=True,
        )

        history: list[dict[str, Any]] = [{"step": 0, "val_on_policy": init_val_op}]
        best_val_loss = init_val_op["loss_total"]
        best_val_tau = init_val_op["expected_tau"]
        t_train0 = time.perf_counter()
        mx.reset_peak_memory()

        run_loss = run_tok = run_rec = run_cos = run_p0 = 0.0
        log_every = 150

        for step in range(1, args.steps + 1):
            drafter.train()
            cur_lr = lr_for_step(step - 1)
            optimizer.learning_rate = cur_lr

            # Multi-horizon training: 45% K=4, 55% K=8 so one checkpoint excels at K=4, K=8, and adaptive_k
            k_step = 4 if (args.block_size >= 8 and (step % 20) < 9) else args.block_size
            taps_w, tok_in, tgt_ids, tgt_h, top_ids, top_probs, ctx_mask = (
                make_window_batch_from_pools(
                    train_pools, train_weights, args.batch_size, W, k_step, np_rng
                )
            )
            loss, l_tok, l_rec, cos_s, p0, _ = train_step(
                taps_w, tok_in, tgt_ids, tgt_h, top_ids, top_probs, ctx_mask, k_step
            )
            mx.eval(drafter.parameters(), optimizer.state, loss, l_tok, l_rec, cos_s, p0)

            run_loss += float(loss.item())
            run_tok += float(l_tok.item())
            run_rec += float(l_rec.item())
            run_cos += float(cos_s.item())
            run_p0 += float(p0.item())

            if step % log_every == 0 or step == args.steps:
                denom = log_every if step % log_every == 0 else (step % log_every)
                val_op = evaluate_pool(
                    drafter,
                    target_model,
                    pool_op_val,
                    context_window=W,
                    block_size=args.block_size,
                    alpha_rec=args.alpha_rec,
                    kl_weight=args.kl_weight,
                )
                val_op_k4 = evaluate_pool(
                    drafter,
                    target_model,
                    pool_op_val,
                    context_window=W,
                    block_size=4,
                    alpha_rec=args.alpha_rec,
                    kl_weight=args.kl_weight,
                )
                val_tf = evaluate_pool(
                    drafter,
                    target_model,
                    pool_tf_val,
                    context_window=W,
                    block_size=args.block_size,
                    alpha_rec=args.alpha_rec,
                    kl_weight=args.kl_weight,
                )
                elapsed = time.perf_counter() - t_train0
                peak_mb = mx.get_peak_memory() / 1e6
                entry = {
                    "step": step,
                    "lr": round(cur_lr, 6),
                    "elapsed_sec": round(elapsed, 2),
                    "peak_mlx_mem_mb": round(peak_mb, 1),
                    "train_loss": round(run_loss / denom, 4),
                    "train_loss_token": round(run_tok / denom, 4),
                    "train_loss_rec": round(run_rec / denom, 4),
                    "train_cos_sim": round(run_cos / denom, 4),
                    "train_acc_pos0": round(run_p0 / denom, 4),
                    "val_on_policy": val_op,
                    "val_on_policy_k4": val_op_k4,
                    "val_teacher_forced": val_tf,
                }
                history.append(entry)
                print(
                    f"  [step {step:4d}/{args.steps}] lr={cur_lr:.2e} "
                    f"tr={entry['train_loss']:.3f} (p0={entry['train_acc_pos0']:.3f}) | "
                    f"val_op={val_op['loss_total']:.3f} (cos={val_op['cos_sim']:.3f}, "
                    f"p0={val_op['pos_acc'][0]:.3f}, p1={val_op['pos_acc'][1]:.3f}, "
                    f"conf={val_op['conf_acc']:.3f}, tau4={val_op_k4['expected_tau']:.2f}, tau8={val_op['expected_tau']:.2f}) | "
                    f"{elapsed:.1f}s peak={peak_mb:.0f}MB",
                    flush=True,
                )
                run_loss = run_tok = run_rec = run_cos = run_p0 = 0.0

                # Save best checkpoint by expected_tau (tie-break by val_loss) while preventing severe loss drift
                improved = (
                    val_op["loss_total"] < best_val_loss
                    or (
                        val_op["expected_tau"] > best_val_tau + 0.015
                        and val_op["loss_total"] <= best_val_loss + 0.12
                    )
                )
                if improved:
                    best_val_loss = min(best_val_loss, val_op["loss_total"])
                    best_val_tau = max(best_val_tau, val_op["expected_tau"])
                    merged_bf16 = drafter.export_merged_bf16()
                    merged_bf16.save_pretrained(output_dir)
                    del merged_bf16
                    mx.clear_cache()

        train_sec = time.perf_counter() - t_train0
        train_log = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "version": "v2",
            "config": cfg.to_dict(),
            "hyperparams": {
                "steps": args.steps,
                "batch_size": args.batch_size,
                "block_size": args.block_size,
                "context_window": W,
                "lora_rank": args.lora_rank,
                "lr": args.lr,
                "alpha_rec": args.alpha_rec,
                "kl_weight": args.kl_weight,
                "seed": args.seed,
            },
            "corpus_split": split_info,
            "train_anchors": {
                "on_policy": int(len(pool_op_train["anchors"])),
                "teacher_forced": int(len(pool_tf_train["anchors"])),
            },
            "train_sec": round(train_sec, 2),
            "peak_mlx_mem_mb": round(mx.get_peak_memory() / 1e6, 2),
            "best_val_loss": round(best_val_loss, 4),
            "best_val_tau": round(best_val_tau, 4),
            "history": history,
        }
        (output_dir / "train_log.json").write_text(
            json.dumps(train_log, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[PHOTON-Draft v2] Training complete in {train_sec:.1f}s | best_val_loss={best_val_loss:.4f} | "
            f"best_val_tau={best_val_tau:.4f} | saved {output_dir / 'drafter.safetensors'}",
            flush=True,
        )
        del pool_tf_train, pool_op_train, pool_op_val, pool_tf_val, drafter, optimizer
        mx.clear_cache()

    print(
        "[PHOTON-Draft v2] Running REAL lossless speculative decoding benchmark (K=4, K=8, adaptive_k) ...",
        flush=True,
    )
    bench = run_real_benchmark(
        target_model,
        tokenizer,
        output_dir,
        test_files,
        split_info=split_info,
        max_prompts=args.max_bench_prompts,
        max_tokens=args.bench_max_tokens,
        block_sizes=(4, 8),
        fuse_bits=(0 if args.no_fuse_q8 else 4),
        seed=args.seed,
    )
    bench_path = output_dir / "bench_results.json"
    bench_path.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
    print(f"[PHOTON-Draft v2] Saved benchmark results to {bench_path}", flush=True)
    print(json.dumps(bench["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
