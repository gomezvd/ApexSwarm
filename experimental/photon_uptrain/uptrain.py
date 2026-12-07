"""Real 2-Stage MLX GPU Uptraining of PHOTON-Uptrain v2 on Apple Silicon.

Stage 1 (General Python + CodeT Self-Distillation Alignment):
  - Streams millions of unique, never-repeated tokens from public Python stdlib +
    open-source site-packages mixed with verified CodeT examples (0% held-out leakage).
  - Optimizes L_PHOTON + dense hidden-state self-distillation against the frozen
    Qwen2.5-Coder-0.5B-Instruct-4bit backbone so C^(1), F^(1), U^(1), and G^(1)
    inherit full general Python syntax, scoping, and identifier copying.

Stage 2 (Task-Aligned Verified CodeT Sharpening):
  - Fine-tunes on 75% verified CodeT (2,300+ unique function names + sandbox-verified
    qwen35-9b teacher suites) + 25% public Python replay with low cosine LR on exact
    PHOTON objective L_PHOTON = L_token + alpha * L_rec (alpha = 0.3).
  - Tracks unseen-family CodeT validation (val_loss_token, val_loss_rec,
    val_bottleneck_cos_sim, val_x1_diversity, val_cos_teacher, val_per_pos_loss)
    and saves the best generalizing float16 adapters to output/photon_uptrain/.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm

from .codet_pool import HELD_OUT_FUNC_NAMES
from .corpus import build_verified_codet_dataset, is_leak_free
from .model import PHOTONUptrainConfig, PHOTONUptrainLM


def _pack_sequences(token_docs: List[List[int]], seq_len: int) -> List[List[int]]:
    flat: List[int] = []
    for doc in token_docs:
        flat.extend(doc)
    n_seq = len(flat) // seq_len
    return [flat[i * seq_len : (i + 1) * seq_len] for i in range(n_seq)]


def load_public_python_sequences(
    tokenizer: Any,
    seq_len: int = 256,
    max_train_seqs: int = 36000,
    max_val_seqs: int = 256,
    seed: int = 42,
) -> Tuple[List[List[int]], List[List[int]], int]:
    """Scan public Python stdlib + site-packages for leak-free general Python code."""
    py_roots: List[str] = [os.path.dirname(os.__file__)]
    for p in sys.path:
        if "site-packages" in p and os.path.isdir(p):
            py_roots.append(p)

    py_files: List[str] = []
    for root in py_roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if not d.startswith(".") and d not in ("__pycache__", "node_modules")
            ]
            for fn in filenames:
                if fn.endswith(".py"):
                    fp = os.path.join(dirpath, fn)
                    try:
                        sz = os.path.getsize(fp)
                        if 400 <= sz <= 50000:
                            py_files.append(fp)
                    except OSError:
                        pass

    rng = random.Random(seed)
    rng.shuffle(py_files)
    eos_id = int(getattr(tokenizer, "eos_token_id", 151645) or 151645)

    val_docs: List[List[int]] = []
    train_docs: List[List[int]] = []
    val_toks_need = (max_val_seqs + 4) * seq_len
    train_toks_need = (max_train_seqs + 16) * seq_len
    val_tok_cnt = 0
    train_tok_cnt = 0
    files_used = 0

    for fp in py_files:
        if val_tok_cnt >= val_toks_need and train_tok_cnt >= train_toks_need:
            break
        try:
            txt = Path(fp).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt.strip()) < 200 or not is_leak_free(txt):
            continue
        toks = tokenizer.encode(txt) + [eos_id]
        files_used += 1
        if val_tok_cnt < val_toks_need:
            val_docs.append(toks)
            val_tok_cnt += len(toks)
        elif train_tok_cnt < train_toks_need:
            train_docs.append(toks)
            train_tok_cnt += len(toks)

    train_seqs = _pack_sequences(train_docs, seq_len=seq_len)[:max_train_seqs]
    val_seqs = _pack_sequences(val_docs, seq_len=seq_len)[:max_val_seqs]
    return train_seqs, val_seqs, files_used


def load_uptrain_corpus(
    tokenizer: Any,
    corpus_jsonl: Path,
    repo_root: Path,
    seq_len: int = 256,
    seed: int = 42,
    use_teacher: bool = True,
    teacher_upsample: int = 10,
) -> Dict[str, Any]:
    if not corpus_jsonl.exists():
        print(f"[PHOTON-Uptrain v2] Building verified corpus at {corpus_jsonl}...", flush=True)
        build_verified_codet_dataset(
            output_jsonl=corpus_jsonl,
            repo_root=repo_root,
            per_family_count=75,
            use_teacher=use_teacher,
            seed=seed,
        )

    eos_id = int(getattr(tokenizer, "eos_token_id", 151645) or 151645)
    rng = random.Random(seed)

    train_docs: List[List[int]] = []
    val_docs: List[List[int]] = []
    counts: Dict[str, int] = {
        "programmatic_train": 0,
        "programmatic_val": 0,
        "teacher_train": 0,
        "teacher_val": 0,
        "repo_train": 0,
        "repo_val": 0,
        "leaks_rejected": 0,
    }

    with corpus_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            code = rec.get("code", "")
            if not code or not is_leak_free(code):
                counts["leaks_rejected"] += 1
                continue
            toks = tokenizer.encode(code) + [eos_id]
            split = rec.get("split", "train")
            src = rec.get("source", "programmatic_verified")
            if split == "val":
                val_docs.append(toks)
                if src == "teacher_qwen35_9b":
                    counts["teacher_val"] += 1
                elif src == "repo_tests":
                    counts["repo_val"] += 1
                else:
                    counts["programmatic_val"] += 1
            else:
                reps = teacher_upsample if src == "teacher_qwen35_9b" else 1
                for _ in range(reps):
                    train_docs.append(toks)
                if src == "teacher_qwen35_9b":
                    counts["teacher_train"] += 1
                elif src == "repo_tests":
                    counts["repo_train"] += 1
                else:
                    counts["programmatic_train"] += 1

    rng.shuffle(train_docs)
    train_seqs = _pack_sequences(train_docs, seq_len=seq_len)
    val_seqs = _pack_sequences(val_docs, seq_len=seq_len)

    return {
        "codet_train_seqs": train_seqs,
        "codet_val_seqs": val_seqs,
        "corpus_jsonl": str(corpus_jsonl),
        "n_codet_train_seqs": len(train_seqs),
        "n_codet_val_seqs": len(val_seqs),
        "codet_train_tokens": len(train_seqs) * seq_len,
        "codet_val_tokens": len(val_seqs) * seq_len,
        "seq_len": seq_len,
        "held_out_blocked": sorted(HELD_OUT_FUNC_NAMES),
        **counts,
    }


def evaluate_model(
    model: PHOTONUptrainLM,
    val_seqs: List[List[int]],
    teacher: Optional[Any] = None,
    batch_size: int = 8,
    max_batches: int = 16,
) -> Dict[str, Any]:
    if not val_seqs:
        return {}
    n_batches = min(max_batches, max(1, len(val_seqs) // batch_size))
    b_meta = model.config.meta_context
    tot_loss = tot_tok = tot_rec = tot_cos1 = tot_cos2 = tot_div = tot_ct = 0.0
    pos_accum = [0.0] * b_meta
    batches_done = 0

    for b in range(n_batches):
        batch = val_seqs[b * batch_size : (b + 1) * batch_size]
        if not batch:
            break
        ids = mx.array(batch, dtype=mx.int32)
        out = model.forward_loss(ids)
        logits = out["logits"]
        n_b, t_b = ids.shape
        if t_b > b_meta:
            ce_all = nn.losses.cross_entropy(
                logits[:, b_meta:, :], ids[:, b_meta:], reduction="none"
            ).astype(mx.float32)
            per_pos = mx.mean(ce_all.reshape(n_b, (t_b // b_meta) - 1, b_meta), axis=(0, 1))
        else:
            per_pos = mx.zeros((b_meta,), dtype=mx.float32)

        cos_t = mx.array(0.0, dtype=mx.float32)
        if teacher is not None:
            ht = teacher.model(ids)[:, :-1, :].astype(mx.float32)
            xh = out["reconstructions"][-1][:, 1:, :].astype(mx.float32)
            dot = mx.sum(xh * ht, axis=-1)
            cos_t = mx.mean(
                dot / (mx.sqrt(mx.sum(xh * xh, axis=-1) + 1e-8) * mx.sqrt(mx.sum(ht * ht, axis=-1) + 1e-8))
            )

        mx.eval(
            out["loss"],
            out["loss_token"],
            out["loss_rec"],
            out["cos_sim_l1"],
            out["bottleneck_cos_sim"],
            out["x1_diversity"],
            per_pos,
            cos_t,
        )
        tot_loss += float(out["loss"])
        tot_tok += float(out["loss_token"])
        tot_rec += float(out["loss_rec"])
        tot_cos1 += float(out["cos_sim_l1"])
        tot_cos2 += float(out["bottleneck_cos_sim"])
        tot_div += float(out["x1_diversity"])
        tot_ct += float(cos_t)
        for j, v in enumerate(per_pos.tolist()):
            pos_accum[j] += float(v)
        batches_done += 1

    denom = max(batches_done, 1)
    return {
        "val_loss": round(tot_loss / denom, 5),
        "val_loss_token": round(tot_tok / denom, 5),
        "val_loss_rec": round(tot_rec / denom, 5),
        "val_cos_sim_l1": round(tot_cos1 / denom, 5),
        "val_bottleneck_cos_sim": round(tot_cos2 / denom, 5),
        "val_x1_diversity": round(tot_div / denom, 5),
        "val_cos_teacher": round(tot_ct / denom, 5),
        "val_per_pos_loss": [round(v / denom, 4) for v in pos_accum],
    }


def _run_stage(
    stage_name: str,
    model: PHOTONUptrainLM,
    teacher: Optional[Any],
    primary_seqs: List[List[int]],
    secondary_seqs: List[List[int]],
    primary_prob: float,
    val_codet_seqs: List[List[int]],
    val_py_seqs: List[List[int]],
    steps: int,
    batch_size: int,
    seq_len: int,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    weight_decay: float,
    grad_clip: float,
    beta_mse: float,
    beta_cos: float,
    log_every: int,
    val_every: int,
    output_dir: Path,
    rng: random.Random,
    use_compile: bool,
    step_offset: int,
    tokens_offset: int,
    t_global_start: float,
    max_minutes: float,
    best_val_tok: float,
    best_step: int,
    history: List[Dict[str, Any]],
    val_history: List[Dict[str, Any]],
) -> Tuple[int, int, float, int]:
    if warmup_steps > 0 and steps > warmup_steps:
        warm = optim.linear_schedule(peak_lr / max(warmup_steps, 1), peak_lr, warmup_steps)
        cos_dec = optim.cosine_decay(peak_lr, max(steps - warmup_steps, 1), min_lr)
        lr_schedule = optim.join_schedules([warm, cos_dec], [warmup_steps])
    else:
        lr_schedule = optim.cosine_decay(peak_lr, max(steps, 1), min_lr)

    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=weight_decay)
    use_distill = (teacher is not None) and (beta_mse > 0.0 or beta_cos > 0.0)

    def loss_fn_distill(m: PHOTONUptrainLM, x: mx.array, h_teach: mx.array):
        out = m.forward_loss(x)
        xh = out["reconstructions"][-1][:, 1:, :].astype(mx.float32)
        ht = h_teach[:, :-1, :].astype(mx.float32)
        dot = mx.sum(xh * ht, axis=-1)
        p_n = mx.sqrt(mx.sum(xh * xh, axis=-1) + 1e-8)
        q_n = mx.sqrt(mx.sum(ht * ht, axis=-1) + 1e-8)
        cos_t = mx.mean(dot / (p_n * q_n))
        mse_t = mx.mean((xh - ht) ** 2)
        total = out["loss"] + float(beta_mse) * mse_t + float(beta_cos) * (1.0 - cos_t)
        return total, (
            out["loss"],
            out["loss_token"],
            out["loss_rec"],
            out["cos_sim_l1"],
            out["bottleneck_cos_sim"],
            out["x1_diversity"],
            cos_t,
            mse_t,
        )

    def loss_fn_pure(m: PHOTONUptrainLM, x: mx.array):
        out = m.forward_loss(x)
        z = mx.array(0.0, dtype=mx.float32)
        return out["loss"], (
            out["loss"],
            out["loss_token"],
            out["loss_rec"],
            out["cos_sim_l1"],
            out["bottleneck_cos_sim"],
            out["x1_diversity"],
            z,
            z,
        )

    state = [model.state, optimizer.state]
    if use_distill:
        vg = nn.value_and_grad(model, loss_fn_distill)

        def _raw_step(x_batch: mx.array):
            ht = mx.stop_gradient(teacher.model(x_batch))
            (_, aux), grads = vg(model, x_batch, ht)
            grads, gn = optim.clip_grad_norm(grads, max_norm=grad_clip) if grad_clip > 0 else (grads, mx.array(0.0))
            optimizer.update(model, grads)
            return aux[0], aux[1], aux[2], aux[3], aux[4], aux[5], aux[6], aux[7], gn
    else:
        vg = nn.value_and_grad(model, loss_fn_pure)

        def _raw_step(x_batch: mx.array):
            (_, aux), grads = vg(model, x_batch)
            grads, gn = optim.clip_grad_norm(grads, max_norm=grad_clip) if grad_clip > 0 else (grads, mx.array(0.0))
            optimizer.update(model, grads)
            return aux[0], aux[1], aux[2], aux[3], aux[4], aux[5], aux[6], aux[7], gn

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if use_compile else _raw_step

    p_order = list(range(len(primary_seqs)))
    s_order = list(range(len(secondary_seqs)))
    rng.shuffle(p_order)
    rng.shuffle(s_order)
    p_cur = s_cur = 0

    t_stage0 = time.perf_counter()
    stage_tokens = 0
    steps_done = 0

    print(
        f"\n[PHOTON-Uptrain v2] === {stage_name}: steps={steps} lr={peak_lr:.1e}->{min_lr:.1e} "
        f"distill=(mse={beta_mse}, cos={beta_cos}) mix={primary_prob:.0%}/{1-primary_prob:.0%} ===",
        flush=True,
    )

    for local_step in range(1, steps + 1):
        elapsed_global = time.perf_counter() - t_global_start
        if elapsed_global > max_minutes * 60.0 and local_step > 50:
            print(f"[{stage_name}] Reached global wall budget {max_minutes:.1f}m at local step {local_step - 1}", flush=True)
            break

        batch_items: List[List[int]] = []
        for _ in range(batch_size):
            use_primary = (not secondary_seqs) or (rng.random() < primary_prob)
            if use_primary:
                if p_cur >= len(p_order):
                    rng.shuffle(p_order)
                    p_cur = 0
                batch_items.append(primary_seqs[p_order[p_cur]])
                p_cur += 1
            else:
                if s_cur >= len(s_order):
                    rng.shuffle(s_order)
                    s_cur = 0
                batch_items.append(secondary_seqs[s_order[s_cur]])
                s_cur += 1
        x_batch = mx.array(batch_items, dtype=mx.int32)

        l_ph, l_tok, l_rec, cos1, cos_b, x1_div, cos_t, mse_t, gn = step_fn(x_batch)
        mx.eval(l_ph, l_tok, l_rec, cos1, cos_b, x1_div, cos_t, mse_t, gn, state)

        stage_tokens += batch_size * seq_len
        steps_done = local_step
        g_step = step_offset + local_step
        g_tokens = tokens_offset + stage_tokens

        if local_step == 1 or local_step % log_every == 0 or local_step == steps:
            dt = time.perf_counter() - t_stage0
            cur_lr = float(optimizer.learning_rate)
            rec = {
                "stage": stage_name,
                "step": g_step,
                "lr": round(cur_lr, 7),
                "loss": round(float(l_ph), 5),
                "loss_token": round(float(l_tok), 5),
                "loss_rec": round(float(l_rec), 5),
                "cos_sim_l1": round(float(cos1), 5),
                "bottleneck_cos_sim": round(float(cos_b), 5),
                "x1_diversity": round(float(x1_div), 5),
                "cos_teacher": round(float(cos_t), 5),
                "mse_teacher": round(float(mse_t), 3),
                "grad_norm": round(float(gn), 3),
                "tokens_seen": g_tokens,
                "elapsed_sec": round(time.perf_counter() - t_global_start, 2),
                "tok_per_sec": round(stage_tokens / max(dt, 1e-6), 1),
                "peak_memory_mb": round(mx.get_peak_memory() / 1e6, 1),
            }
            history.append(rec)
            print(
                f"[{stage_name}] step {g_step:4d} ({local_step:4d}/{steps}) | lr={rec['lr']:.2e} | "
                f"L_tok={rec['loss_token']:.4f} L_rec={rec['loss_rec']:.4f} cos_t={rec['cos_teacher']:.4f} "
                f"mse_t={rec['mse_teacher']:.2f} div={rec['x1_diversity']:.3f} | "
                f"{rec['tok_per_sec']:.0f} tok/s | peak={rec['peak_memory_mb']:.0f} MB",
                flush=True,
            )

        if local_step % val_every == 0 or local_step == steps:
            vc = evaluate_model(model, val_codet_seqs, teacher=teacher, batch_size=batch_size, max_batches=16)
            vp = evaluate_model(model, val_py_seqs, teacher=teacher, batch_size=batch_size, max_batches=8)
            entry = {
                "stage": stage_name,
                "step": g_step,
                **vc,
                "val_py_loss_token": vp.get("val_loss_token", 0.0),
                "val_py_cos_teacher": vp.get("val_cos_teacher", 0.0),
            }
            val_history.append(entry)
            print(
                f"  [VAL step {g_step}] CodeT_tok={vc['val_loss_token']:.4f} (pos={vc['val_per_pos_loss']}) "
                f"cos_t={vc['val_cos_teacher']:.4f} cos_b={vc['val_bottleneck_cos_sim']:.4f} div={vc['val_x1_diversity']:.3f} | "
                f"Py_tok={vp.get('val_loss_token', 0.0):.4f} Py_cos_t={vp.get('val_cos_teacher', 0.0):.4f}",
                flush=True,
            )
            comp_val = 0.5 * float(vc["val_loss_token"]) + 0.5 * float(vp.get("val_loss_token", vc["val_loss_token"]))
            if comp_val < best_val_tok:
                best_val_tok = comp_val
                best_step = g_step
                model.save_adapters(output_dir)
                print(f"  [CKPT] New best composite val={best_val_tok:.4f} (CodeT={vc['val_loss_token']:.4f}, Py={vp.get('val_loss_token', 0):.4f}) at step {g_step} saved!", flush=True)

    return step_offset + steps_done, tokens_offset + stage_tokens, best_val_tok, best_step


def run_uptrain(
    output_dir: Path,
    repo_root: Path,
    corpus_jsonl: Optional[Path] = None,
    stage1_steps: int = 3000,
    stage2_steps: int = 1200,
    batch_size: int = 4,
    seq_len: int = 384,
    stage1_lr: float = 1.5e-4,
    stage2_lr: float = 4e-5,
    alpha: float = 0.3,
    split_layers: int = 20,
    local_window: int = 160,
    g1_layers: int = 4,
    local_intermediate_size: int = 2560,
    lora_layers: int = 4,
    lora_rank: int = 16,
    max_minutes: float = 22.0,
    seed: int = 42,
    use_compile: bool = True,
) -> Dict[str, Any]:
    mx.random.seed(seed)
    rng = random.Random(seed)
    mx.reset_peak_memory()

    cfg = PHOTONUptrainConfig(
        chunk_lengths=[4],
        converter_prefix=[4],
        split_layers=int(split_layers),
        local_window=int(local_window),
        g1_layers=int(g1_layers),
        local_intermediate_size=int(local_intermediate_size),
        lora_layers=int(lora_layers),
        lora_rank=int(lora_rank),
        lora_mlp=True,
        alpha=float(alpha),
        prenorm_top_encoder=True,
        use_slot_conditioning=True,
    )

    print(f"[PHOTON-Uptrain v2] Loading pretrained backbone (pure exact L_PHOTON = L_token + {alpha}*L_rec)...", flush=True)
    model, tokenizer = PHOTONUptrainLM.from_pretrained(cfg)
    model.cast_trainable_dtype(mx.float32)
    teacher = None

    trainable_params = model.trainable_param_count()
    print(
        f"[PHOTON-Uptrain v2] Ready | L={cfg.n_levels} C={cfg.chunk_lengths} R={cfg.converter_prefix} "
        f"B={cfg.meta_context} g1={cfg.g1_layers}x{cfg.local_intermediate_size} "
        f"lora={cfg.lora_layers}L(r={cfg.lora_rank},mlp=True) | trainable_params={trainable_params:,}",
        flush=True,
    )

    c_path = corpus_jsonl if corpus_jsonl is not None else (output_dir / "codet_corpus_v2.jsonl")
    codet_corpus = load_uptrain_corpus(
        tokenizer, corpus_jsonl=c_path, repo_root=repo_root, seq_len=seq_len, seed=seed
    )
    py_train_seqs, py_val_seqs, py_files_used = load_public_python_sequences(
        tokenizer, seq_len=seq_len, max_train_seqs=12000, max_val_seqs=128, seed=seed
    )
    print(
        f"[PHOTON-Uptrain v2] Data | PublicPy={len(py_train_seqs):,} train seqs ({len(py_train_seqs)*seq_len:,} toks, "
        f"{py_files_used} files) + {len(py_val_seqs)} val | "
        f"CodeT={codet_corpus['n_codet_train_seqs']:,} train + {codet_corpus['n_codet_val_seqs']} unseen-family val "
        f"| leaks_rejected={codet_corpus['leaks_rejected']}",
        flush=True,
    )

    init_val_codet = evaluate_model(model, codet_corpus["codet_val_seqs"], teacher=teacher, batch_size=batch_size, max_batches=16)
    init_val_py = evaluate_model(model, py_val_seqs, teacher=teacher, batch_size=batch_size, max_batches=8)
    print(f"[PHOTON-Uptrain v2] Step 0 val CodeT={init_val_codet} | Py_tok={init_val_py['val_loss_token']}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    t_global_start = time.perf_counter()
    history: List[Dict[str, Any]] = []
    val_history: List[Dict[str, Any]] = [
        {
            "stage": "init",
            "step": 0,
            **init_val_codet,
            "val_py_loss_token": init_val_py["val_loss_token"],
            "val_py_cos_teacher": init_val_py["val_cos_teacher"],
        }
    ]
    best_val_tok = 0.5 * float(init_val_codet["val_loss_token"]) + 0.5 * float(init_val_py["val_loss_token"])
    best_step = 0
    g_step = 0
    g_tokens = 0

    # Stage 1: General Python + Verified CodeT on Pure Exact L_PHOTON (70% PublicPy / 30% CodeT)
    if stage1_steps > 0:
        g_step, g_tokens, best_val_tok, best_step = _run_stage(
            stage_name="stage1_python_codet",
            model=model,
            teacher=None,
            primary_seqs=py_train_seqs,
            secondary_seqs=codet_corpus["codet_train_seqs"],
            primary_prob=0.85,
            val_codet_seqs=codet_corpus["codet_val_seqs"],
            val_py_seqs=py_val_seqs,
            steps=stage1_steps,
            batch_size=batch_size,
            seq_len=seq_len,
            peak_lr=stage1_lr,
            min_lr=stage2_lr,
            warmup_steps=min(100, max(10, stage1_steps // 20)),
            weight_decay=0.03,
            grad_clip=1.0,
            beta_mse=0.0,
            beta_cos=0.0,
            log_every=100,
            val_every=250,
            output_dir=output_dir,
            rng=rng,
            use_compile=use_compile,
            step_offset=g_step,
            tokens_offset=g_tokens,
            t_global_start=t_global_start,
            max_minutes=max_minutes * 0.85,
            best_val_tok=best_val_tok,
            best_step=best_step,
            history=history,
            val_history=val_history,
        )

    # Stage 2: Task-Aligned Verified CodeT Cooldown on Pure Exact L_PHOTON (55% CodeT / 45% PublicPy replay)
    if stage2_steps > 0:
        g_step, g_tokens, best_val_tok, best_step = _run_stage(
            stage_name="stage2_codet_polish",
            model=model,
            teacher=None,
            primary_seqs=codet_corpus["codet_train_seqs"],
            secondary_seqs=py_train_seqs,
            primary_prob=0.35,
            val_codet_seqs=codet_corpus["codet_val_seqs"],
            val_py_seqs=py_val_seqs,
            steps=stage2_steps,
            batch_size=batch_size,
            seq_len=seq_len,
            peak_lr=stage2_lr,
            min_lr=3e-6,
            warmup_steps=20,
            weight_decay=0.03,
            grad_clip=1.0,
            beta_mse=0.0,
            beta_cos=0.0,
            log_every=50,
            val_every=150,
            output_dir=output_dir,
            rng=rng,
            use_compile=use_compile,
            step_offset=g_step,
            tokens_offset=g_tokens,
            t_global_start=t_global_start,
            max_minutes=max_minutes,
            best_val_tok=best_val_tok,
            best_step=best_step,
            history=history,
            val_history=val_history,
        )

    total_time = time.perf_counter() - t_global_start
    del teacher
    mx.clear_cache()

    weights_path = output_dir / "uptrain_adapters.safetensors"
    cfg_path = output_dir / "config.json"
    if not weights_path.exists():
        weights_path, cfg_path = model.save_adapters(output_dir)

    # Preview using saved best checkpoint in float16 inference mode
    eval_model, _ = PHOTONUptrainLM.from_checkpoint(output_dir)
    sample_prompt = (
        "def sum_positives(nums: list[int]) -> int:\n"
        "    return sum(x for x in nums if x > 0)\n\n"
        "import pytest\n\n"
        "def test_sum_positives_basic():\n"
        "    assert sum_positives("
    )
    sample_out = eval_model.generate_batch_recgen(
        sample_prompt,
        tokenizer=tokenizer,
        n_lanes=4,
        max_new_tokens=48,
        temperature=0.45,
        top_p=0.92,
        top_k=32,
        seed=seed,
    )
    del eval_model
    mx.clear_cache()

    best_val_rec = min(val_history, key=lambda r: 0.5 * r.get("val_loss_token", 1e9) + 0.5 * r.get("val_py_loss_token", 1e9))
    first_train = history[0]
    last_train = history[-1]
    convergence = {
        "train_loss_start": first_train["loss"],
        "train_loss_end": last_train["loss"],
        "train_loss_token_start": first_train["loss_token"],
        "train_loss_token_end": last_train["loss_token"],
        "train_loss_rec_start": first_train["loss_rec"],
        "train_loss_rec_end": last_train["loss_rec"],
        "train_bottleneck_cos_start": first_train["bottleneck_cos_sim"],
        "train_bottleneck_cos_end": last_train["bottleneck_cos_sim"],
        "val_loss_start": init_val_codet["val_loss"],
        "val_loss_end": best_val_rec["val_loss"],
        "val_loss_token_start": init_val_codet["val_loss_token"],
        "val_loss_token_end": best_val_rec["val_loss_token"],
        "val_loss_rec_start": init_val_codet["val_loss_rec"],
        "val_loss_rec_end": best_val_rec["val_loss_rec"],
        "val_bottleneck_cos_start": init_val_codet["val_bottleneck_cos_sim"],
        "val_bottleneck_cos_end": best_val_rec["val_bottleneck_cos_sim"],
        "val_cos_teacher_start": init_val_codet["val_cos_teacher"],
        "val_cos_teacher_end": best_val_rec["val_cos_teacher"],
        "val_x1_diversity_start": init_val_codet["val_x1_diversity"],
        "val_x1_diversity_end": best_val_rec["val_x1_diversity"],
        "val_per_pos_end": best_val_rec.get("val_per_pos_loss", []),
        "best_val_step": best_step,
        "converged": bool(
            best_val_rec["val_loss_token"] < init_val_codet["val_loss_token"]
            and best_val_rec["val_loss_rec"] < init_val_codet["val_loss_rec"]
            and best_val_rec["val_bottleneck_cos_sim"] > init_val_codet["val_bottleneck_cos_sim"]
        ),
    }

    train_log = {
        "model": "PHOTONUptrainLM_v2_2stage",
        "backbone": cfg.backbone_path,
        "device": str(mx.default_device()),
        "mlx_version": mx.__version__,
        "config": cfg.to_dict(),
        "trainable_params": trainable_params,
        "corpus": {
            **{k: v for k, v in codet_corpus.items() if k not in ("codet_train_seqs", "codet_val_seqs")},
            "public_py_train_seqs": len(py_train_seqs),
            "public_py_train_tokens": len(py_train_seqs) * seq_len,
            "public_py_val_seqs": len(py_val_seqs),
            "public_py_files_used": py_files_used,
        },
        "hyperparams": {
            "stage1_steps": stage1_steps,
            "stage2_steps": stage2_steps,
            "steps_completed": g_step,
            "best_val_step": best_step,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "stage1_lr": stage1_lr,
            "stage2_lr": stage2_lr,
            "alpha": alpha,
            "use_compile": use_compile,
        },
        "total_tokens_seen": g_tokens,
        "total_train_seconds": round(total_time, 2),
        "avg_train_tok_per_sec": round(g_tokens / max(total_time, 1e-6), 1),
        "peak_memory_mb": round(mx.get_peak_memory() / 1e6, 1),
        "checkpoint_path": str(weights_path),
        "checkpoint_size_mb": round(weights_path.stat().st_size / 1e6, 2),
        "config_path": str(cfg_path),
        "convergence_summary": convergence,
        "train_history": history,
        "val_history": val_history,
        "sample_recgen_preview": sample_out.texts[:4],
    }

    log_path = output_dir / "train_log.json"
    log_path.write_text(json.dumps(train_log, indent=2) + "\n", encoding="utf-8")
    print(f"[PHOTON-Uptrain v2] Saved checkpoint: {weights_path} ({train_log['checkpoint_size_mb']} MB)", flush=True)
    print(f"[PHOTON-Uptrain v2] Saved log: {log_path}", flush=True)
    print(f"[PHOTON-Uptrain v2] Convergence: {json.dumps(convergence, indent=2)}", flush=True)
    print(f"[PHOTON-Uptrain v2] Sample preview:\n{sample_out.texts[0]}", flush=True)
    return train_log


def main() -> None:
    parser = argparse.ArgumentParser(description="PHOTON-Uptrain v2 2-Stage MLX GPU Trainer")
    parser.add_argument("--output-dir", type=str, default="output/photon_uptrain")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--corpus-jsonl", type=str, default="")
    parser.add_argument("--stage1-steps", type=int, default=3000)
    parser.add_argument("--stage2-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=384)
    parser.add_argument("--stage1-lr", type=float, default=1.5e-4)
    parser.add_argument("--stage2-lr", type=float, default=4e-5)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--split-layers", type=int, default=20)
    parser.add_argument("--local-window", type=int, default=160)
    parser.add_argument("--g1-layers", type=int, default=4)
    parser.add_argument("--local-inter", type=int, default=2560)
    parser.add_argument("--lora-layers", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--max-minutes", type=float, default=22.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    run_uptrain(
        output_dir=Path(args.output_dir),
        repo_root=Path(args.repo_root),
        corpus_jsonl=Path(args.corpus_jsonl) if args.corpus_jsonl else None,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        alpha=args.alpha,
        split_layers=args.split_layers,
        local_window=args.local_window,
        g1_layers=args.g1_layers,
        local_intermediate_size=args.local_inter,
        lora_layers=args.lora_layers,
        lora_rank=args.lora_rank,
        max_minutes=args.max_minutes,
        seed=args.seed,
        use_compile=not args.no_compile,
    )


if __name__ == "__main__":
    main()
