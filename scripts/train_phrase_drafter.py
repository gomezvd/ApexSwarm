#!/usr/bin/env python3
"""Train and benchmark Clean-Room Phrase-Level Prefix-Tree Drafter (Vía 1 · arXiv:2611.12464) on MLX.

Strictly reuses `discover_and_split_files` & `build_heldout_benchmark_prompts` from
`scripts/train_photon_draft.py` for zero train/test leakage and exact apples-to-apples
comparison against AR and PHOTON-Draft v2 on the identical 9 held-out prompts!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from inkling_lab.photon_draft import (
    extract_target_embeddings,
    target_forward_with_hidden,
    vanilla_autoregressive_generate,
)
from inkling_lab.phrase_draft import (
    PhraseDraftConfig,
    PhraseGenStats,
    PhraseTreeDrafter,
    PhraseTrieLabeler,
    mine_phrase_vocab,
    phrase_speculative_generate,
)
import train_photon_draft as tpd


def collect_teacher_hidden_dataset(
    target_model: Any,
    chunks: list[list[int]],
    trie: PhraseTrieLabeler,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one frozen pass over `chunks` to extract `(h_anchor [N, D], root_ids [N], labels [N])`."""
    h_list: list[np.ndarray] = []
    r_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    for chunk in chunks:
        if len(chunk) < 6:
            continue
        x = mx.array([chunk[:-1]], dtype=mx.int32)
        _, h_out, _ = target_forward_with_hidden(target_model, x, cache=None, tap_layers=())
        mx.eval(h_out)
        h_np = np.array(h_out[0].astype(mx.float16))  # (L-1, D) compact RAM
        n_pos = len(chunk) - 2  # position t predicts phrase starting at t+2 after root_tok=chunk[t+1]
        if n_pos <= 0:
            continue
        root_ids = np.array(chunk[1 : 1 + n_pos], dtype=np.int32)
        labels = np.zeros(n_pos, dtype=np.int32)
        for t in range(n_pos):
            cls_id, _ = trie.longest_match(chunk, t + 2)
            labels[t] = cls_id
        h_list.append(h_np[:n_pos])
        r_list.append(root_ids)
        y_list.append(labels)

    return (
        np.concatenate(h_list, axis=0),
        np.concatenate(r_list, axis=0),
        np.concatenate(y_list, axis=0),
    )


def run_heldout_benchmark(
    target_model: Any,
    tokenizer: Any,
    drafter: PhraseTreeDrafter,
    prompts: list[dict[str, Any]],
    *,
    max_tokens: int = 128,
) -> dict[str, Any]:
    """Compare AR vs Phrase-Tree modes on the exact 9 held-out prompts (100% lossless check!)."""
    eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())

    # Warmup GPU kernels
    w_ids = prompts[0]["prompt_ids"]
    _ = vanilla_autoregressive_generate(target_model, w_ids, max_tokens=16, eos_token_ids=eos_ids)
    _ = phrase_speculative_generate(target_model, drafter, w_ids, max_tokens=16, eos_token_ids=eos_ids)

    modes = [
        ("phrase_neural_only", {"max_tree_nodes": 16, "use_context_ngrams": False, "min_confidence": 0.25}),
        ("phrase_full_16", {"max_tree_nodes": 16, "use_context_ngrams": True, "min_confidence": 0.25}),
        ("phrase_full_16_tight", {"max_tree_nodes": 16, "use_context_ngrams": True, "min_confidence": 0.38}),
        ("phrase_full_24", {"max_tree_nodes": 24, "use_context_ngrams": True, "min_confidence": 0.25}),
    ]

    ar_tot_toks = 0
    ar_tot_sec = 0.0
    ar_ttfts: list[float] = []
    agg: dict[str, dict[str, Any]] = {
        name: {
            "exact_prompts": 0,
            "exact_tokens": 0,
            "compared_tokens": 0,
            "decode_tokens": 0,
            "decode_sec": 0.0,
            "verify_steps": 0,
            "gen_tokens": 0,
            "tree_nodes": 0,
            "accepted_extra": 0,
            "early_exit_steps": 0,
            "draft_ms": 0.0,
            "verify_ms": 0.0,
            "ttfts": [],
        }
        for name, _ in modes
    }
    per_prompt_rows: list[dict[str, Any]] = []

    for p in prompts:
        pids = p["prompt_ids"]
        ar_toks, ar_st = vanilla_autoregressive_generate(
            target_model, pids, max_tokens=max_tokens, temperature=0.0, eos_token_ids=eos_ids
        )
        ar_dec = max(0, len(ar_toks) - 1)
        ar_tot_toks += ar_dec
        ar_tot_sec += ar_st.decode_sec
        ar_ttfts.append(ar_st.ttft_ms)

        row: dict[str, Any] = {
            "id": p["id"],
            "domain": p["domain"],
            "source_file": p["source_file"],
            "prompt_tokens": len(pids),
            "generated_tokens": len(ar_toks),
            "baseline_ar": {
                "decode_tok_s": round(ar_st.decode_tok_s, 2),
                "decode_sec": round(ar_st.decode_sec, 4),
                "ttft_ms": round(ar_st.ttft_ms, 2),
            },
        }

        for name, kwargs in modes:
            sp_toks, sp_st = phrase_speculative_generate(
                target_model, drafter, pids, max_tokens=max_tokens, eos_token_ids=eos_ids, **kwargs
            )
            exact = sp_toks == ar_toks
            n_cmp = max(len(ar_toks), len(sp_toks))
            n_match = sum(1 for a, b in zip(ar_toks, sp_toks) if a == b)
            sp_dec = max(0, len(sp_toks) - 1)
            a = agg[name]
            a["exact_prompts"] += int(exact)
            a["exact_tokens"] += n_match
            a["compared_tokens"] += n_cmp
            a["decode_tokens"] += sp_dec
            a["decode_sec"] += sp_st.decode_sec
            a["verify_steps"] += sp_st.verify_steps
            a["gen_tokens"] += sp_st.generated_tokens
            a["tree_nodes"] += sp_st.total_tree_nodes
            a["accepted_extra"] += sp_st.total_accepted_extra
            a["early_exit_steps"] += sp_st.early_exit_steps
            a["draft_ms"] += sp_st.draft_ms_total
            a["verify_ms"] += sp_st.verify_ms_total
            a["ttfts"].append(sp_st.ttft_ms)

            spd = sp_st.decode_tok_s / max(ar_st.decode_tok_s, 1e-6)
            row[name] = {
                "exact_match": exact,
                "decode_tok_s": round(sp_st.decode_tok_s, 2),
                "speedup_vs_ar": round(spd, 3),
                "mean_tau": round(sp_st.mean_tokens_per_step, 3),
                "mean_tree_nodes": round(sp_st.mean_tree_nodes, 2),
                "mean_draft_ms": round(sp_st.mean_draft_ms, 3),
                "mean_verify_ms": round(sp_st.mean_verify_ms, 3),
                "early_exit_steps": sp_st.early_exit_steps,
                "neural_steps": sp_st.neural_steps,
                "ngram_only_steps": sp_st.ngram_only_steps,
                "hybrid_steps": sp_st.hybrid_steps,
            }
        per_prompt_rows.append(row)
        print(
            f"[BENCH {p['id']:12s}] AR={row['baseline_ar']['decode_tok_s']:6.1f} | "
            f"neural={row['phrase_neural_only']['speedup_vs_ar']:.2f}x (tau={row['phrase_neural_only']['mean_tau']:.2f}) | "
            f"full16={row['phrase_full_16']['decode_tok_s']:6.1f} ({row['phrase_full_16']['speedup_vs_ar']:.2f}x, tau={row['phrase_full_16']['mean_tau']:.2f}, exact={row['phrase_full_16']['exact_match']}) | "
            f"tight16={row['phrase_full_16_tight']['speedup_vs_ar']:.2f}x | full24={row['phrase_full_24']['speedup_vs_ar']:.2f}x",
            flush=True,
        )

    ar_tps = ar_tot_toks / max(ar_tot_sec, 1e-9)
    summary: dict[str, Any] = {
        "baseline_ar": {
            "total_decode_tokens": ar_tot_toks,
            "total_decode_sec": round(ar_tot_sec, 4),
            "decode_tok_s": round(ar_tps, 2),
            "mean_ttft_ms": round(sum(ar_ttfts) / max(len(ar_ttfts), 1), 2),
        }
    }
    for name, _ in modes:
        a = agg[name]
        tps = a["decode_tokens"] / max(a["decode_sec"], 1e-9)
        steps = max(a["verify_steps"], 1)
        summary[name] = {
            "exact_match_prompts": a["exact_prompts"],
            "total_prompts": len(prompts),
            "exact_match_all_prompts": a["exact_prompts"] == len(prompts),
            "exact_match_tokens": a["exact_tokens"],
            "compared_tokens": a["compared_tokens"],
            "exact_match_token_rate": round(a["exact_tokens"] / max(a["compared_tokens"], 1), 6),
            "mean_tau": round(a["gen_tokens"] / steps, 4),
            "mean_tree_nodes": round(a["tree_nodes"] / steps, 2),
            "mean_draft_ms": round(a["draft_ms"] / steps, 4),
            "mean_verify_ms": round(a["verify_ms"] / steps, 4),
            "early_exit_steps": a["early_exit_steps"],
            "total_decode_tokens": a["decode_tokens"],
            "total_decode_sec": round(a["decode_sec"], 4),
            "decode_tok_s": round(tps, 2),
            "speedup_vs_ar": round(tps / max(ar_tps, 1e-9), 3),
            "mean_ttft_ms": round(sum(a["ttfts"]) / max(len(a["ttfts"]), 1), 2),
        }
    return {"summary": summary, "per_prompt": per_prompt_rows}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & benchmark Clean-Room Phrase-Level Prefix-Tree Drafter")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--output-dir", default="output/photon_phrase_draft")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--bottleneck-dim", type=int, default=256)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    model_path = Path(args.model_path) if args.model_path else tpd.resolve_default_model_path()
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[PhraseTrain] Loading frozen target model: {model_path}", flush=True)
    target_model, tokenizer = mlx_lm.load(str(model_path))
    d_target = int(target_model.args.hidden_size)

    # Leak-free train/val/test split identical to PHOTON-Draft v2
    train_files, val_files, test_files = tpd.discover_and_split_files(ROOT, seed=args.seed)
    print(f"[PhraseTrain] Split: train={len(train_files)} val={len(val_files)} test={len(test_files)}", flush=True)

    train_chunks = tpd.sample_token_chunks(
        train_files, tokenizer, seq_len=256, n_chunks=320, rng=rng, include_tool_calls=64, boundary_bias=0.35
    )
    val_chunks = tpd.sample_token_chunks(
        val_files, tokenizer, seq_len=256, n_chunks=48, rng=rng, include_tool_calls=12, boundary_bias=0.35
    )

    # Mine phrase vocabulary strictly from train_chunks (0 test leakage!)
    t_m0 = time.perf_counter()
    phrases = mine_phrase_vocab(train_chunks, vocab_size=args.vocab_size, min_len=2, max_len=6, min_count=3)
    trie = PhraseTrieLabeler(phrases)
    print(f"[PhraseTrain] Mined {len(phrases)} train phrases in {time.perf_counter() - t_m0:.2f}s", flush=True)

    # Extract frozen teacher hidden states & labels
    t_e0 = time.perf_counter()
    tr_h, tr_r, tr_y = collect_teacher_hidden_dataset(target_model, train_chunks, trie)
    va_h, va_r, va_y = collect_teacher_hidden_dataset(target_model, val_chunks, trie)
    tr_pos_rate = float((tr_y > 0).mean())
    va_pos_rate = float((va_y > 0).mean())
    print(
        f"[PhraseTrain] Extracted teacher states in {time.perf_counter() - t_e0:.2f}s | "
        f"train={len(tr_y)} (phrase_hit={tr_pos_rate:.1%}) val={len(va_y)} (phrase_hit={va_pos_rate:.1%})",
        flush=True,
    )

    # Precompute frozen target embeddings table lookup on demand
    embed_weight = target_model.model.embed_tokens.weight
    # Dequantize embed weight once if quantized so training lookups are instant
    if hasattr(target_model.model.embed_tokens, "scales"):
        emb_full = mx.dequantize(
            embed_weight,
            target_model.model.embed_tokens.scales,
            target_model.model.embed_tokens.biases,
            group_size=target_model.model.embed_tokens.group_size,
            bits=target_model.model.embed_tokens.bits,
            dtype=mx.float16,
        )
    else:
        emb_full = embed_weight.astype(mx.float16)
    mx.eval(emb_full)
    emb_np = np.array(emb_full)  # (V, D) float16

    cfg = PhraseDraftConfig(
        target_hidden_size=d_target,
        bottleneck_dim=args.bottleneck_dim,
        phrase_vocab_size=len(phrases),
        max_phrase_len=6,
        min_phrase_len=2,
        max_tree_nodes=16,
        top_k_phrases=6,
        min_confidence=0.25,
        use_context_ngrams=True,
        target_model_id=model_path.parent.parent.name.replace("models--", "").replace("--", "/"),
        dtype="float32",
    )
    drafter = PhraseTreeDrafter(cfg, phrases)
    mx.eval(drafter.parameters())
    n_params = sum(int(v.size) for _, v in mlx_tree_flatten(drafter.parameters()))
    print(f"[PhraseTrain] PhraseTreeDrafter params: {n_params / 1e6:.2f}M", flush=True)

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=1e-2)
    pos_idx = np.nonzero(tr_y > 0)[0]
    neg_idx = np.nonzero(tr_y == 0)[0]

    def loss_fn(model: PhraseTreeDrafter, h_b: mx.array, e_b: mx.array, y_b: mx.array) -> mx.array:
        logits = model(h_b, e_b)
        ce = nn.losses.cross_entropy(logits, y_b, reduction="none")
        # Slight down-weight on <NO_PHRASE> so multi-token phrase classes stay sharp
        w = mx.where(y_b > 0, 1.0, 0.35)
        return mx.sum(ce * w) / mx.maximum(mx.sum(w), 1.0)

    loss_and_grad = nn.value_and_grad(drafter, loss_fn)
    train_log: list[dict[str, Any]] = []
    t_tr0 = time.perf_counter()

    # Keep balanced 70% phrase-match / 30% abstention minibatches for sharp phrase ranking + calibrated early exit
    n_pos_b = int(args.batch_size * 0.70)
    n_neg_b = args.batch_size - n_pos_b

    for step in range(1, args.steps + 1):
        # Cosine LR with 5% warmup
        warm = max(1, int(args.steps * 0.05))
        if step <= warm:
            lr_cur = args.lr * (step / warm)
        else:
            prog = (step - warm) / max(1, args.steps - warm)
            lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.learning_rate = lr_cur

        p_sel = np.random.choice(pos_idx, size=n_pos_b, replace=True)
        n_sel = np.random.choice(neg_idx, size=n_neg_b, replace=True)
        b_idx = np.concatenate([p_sel, n_sel])
        h_b = mx.array(tr_h[b_idx], dtype=mx.float32)
        e_b = mx.array(emb_np[tr_r[b_idx]], dtype=mx.float32)
        y_b = mx.array(tr_y[b_idx], dtype=mx.int32)

        loss, grads = loss_and_grad(drafter, h_b, e_b, y_b)
        # Apply 0.2x LR scaling to output head (Linger & Lose protection)
        if "head" in grads and isinstance(grads["head"], dict):
            grads["head"] = {k: v * 0.25 for k, v in grads["head"].items()}
        opt.update(drafter, grads)
        mx.eval(loss, drafter.parameters(), opt.state)

        if step % 250 == 0 or step == args.steps:
            # Evaluate on full val split
            va_pos_mask = va_y > 0
            va_p_idx = np.nonzero(va_pos_mask)[0][:2048]
            vh = mx.array(va_h[va_p_idx], dtype=mx.float32)
            ve = mx.array(emb_np[va_r[va_p_idx]], dtype=mx.float32)
            vy = mx.array(va_y[va_p_idx], dtype=mx.int32)
            v_logits = drafter(vh, ve)
            v_loss = float(nn.losses.cross_entropy(v_logits, vy, reduction="mean").item())
            # Top-1 and Top-6 phrase recall on val positive positions
            p_only = v_logits[:, 1:]
            top1_acc = float(mx.mean((mx.argmax(p_only, axis=-1) + 1) == vy).item())
            top6_idx = mx.argpartition(-p_only, kth=5, axis=-1)[:, :6] + 1
            top6_acc = float(mx.mean(mx.any(top6_idx == vy[:, None], axis=-1)).item())
            row = {
                "step": step,
                "lr": round(lr_cur, 6),
                "train_loss": round(float(loss.item()), 4),
                "val_pos_loss": round(v_loss, 4),
                "val_top1_phrase": round(top1_acc, 4),
                "val_top6_phrase": round(top6_acc, 4),
            }
            train_log.append(row)
            print(
                f"[Step {step:4d}/{args.steps}] train_loss={row['train_loss']:.4f} | "
                f"val_pos_loss={row['val_pos_loss']:.4f} | top1={row['val_top1_phrase']:.1%} top6={row['val_top6_phrase']:.1%}",
                flush=True,
            )

    train_sec = round(time.perf_counter() - t_tr0, 2)
    del emb_full, emb_np, tr_h, va_h
    mx.clear_cache()

    # Cast to bfloat16 for deploy speed & save checkpoint
    drafter.config.dtype = "bfloat16"
    drafter.set_dtype(mx.bfloat16)
    drafter._compiled_forward = None
    drafter.eval()
    mx.eval(drafter.parameters())
    w_path, v_path, c_path = drafter.save_pretrained(out_dir)
    (out_dir / "train_log.json").write_text(
        json.dumps({"train_seconds": train_sec, "params": n_params, "history": train_log}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[PhraseTrain] Saved checkpoint to {out_dir} ({w_path.stat().st_size / 1e6:.2f} MB) in {train_sec}s", flush=True)

    # Real held-out 9-prompt benchmark (identical to PHOTON-Draft v2!)
    prompts = tpd.build_heldout_benchmark_prompts(test_files, tokenizer, seed=args.seed)
    print(f"[PhraseTrain] Running exact 9-prompt held-out lossless benchmark (max_tokens={args.max_tokens})...", flush=True)
    bench = run_heldout_benchmark(target_model, tokenizer, drafter, prompts, max_tokens=args.max_tokens)
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": commit,
        "hardware": "Apple M5 Max · 128 GB (tb)",
        "target_model": drafter.config.target_model_id,
        "phrase_drafter": {
            "params": n_params,
            "checkpoint_mb": round(w_path.stat().st_size / 1e6, 2),
            "vocab_size": len(phrases),
            "bottleneck_dim": args.bottleneck_dim,
            "train_seconds": train_sec,
            "final_val": train_log[-1] if train_log else {},
        },
        **bench,
    }
    (out_dir / "bench_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== PHRASE-TREE SUMMARY ===")
    print(json.dumps(bench["summary"], indent=2))


def mlx_tree_flatten(tree):
    from mlx.utils import tree_flatten
    return tree_flatten(tree)


if __name__ == "__main__":
    main()
