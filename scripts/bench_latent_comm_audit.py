#!/usr/bin/env python3
"""Phase 2 Isolated 4-Arm Causal Audit Benchmark for Wordless Latent Communication (HyLaMAS / LatentMAS / CanonicalMerge).

Implements the 2026 causal audit methodology (*Do Latent Channels Actually Communicate?* &
*When Does Latent Communication Pay?*, 2026) safely without touching any live production server:

  - `--mode dry-run` (default): runs a zero-GPU-footprint synthetic hybrid Inkling model using
    REAL `HadamardQuantKVCache` + `QuantRotatingKVCache` + 4-tap `ArraysCache` to validate the
    entire 4-arm audit, HMAC-SHA256 integrity manifest, KITE/SelectKV pruning, and CanonicalMerge
    permutation invariance while production runs untouched.
  - `--mode live`: explicit opt-in run against local `Inkling-2-Mini` via `inkling_lab.loader.load_inkling`.
    Automatically checks production ports (18888, 18936, 18938) and REFUSES to load weights onto
    GPU unless `--allow-gpu-coexist` is explicitly passed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import ArraysCache, CacheList

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from inkling_lab.kv_cache import HadamardQuantKVCache, QuantRotatingKVCache
from inkling_lab.latent_comm import (
    AuditTask,
    LatentProjector,
    canonical_merge_states,
    run_causal_audit,
    run_latent_steps,
)


PROD_PORTS = (18888, 18936, 18938)


def _listening_ports(ports: tuple[int, ...] = PROD_PORTS) -> list[int]:
    busy: list[int] = []
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                busy.append(port)
    return busy


# ---------------------------------------------------------------------------
# Synthetic Hybrid Model for Safe Dry-Run (exercises real Hadamard KV + Ring + ShortConv)
# ---------------------------------------------------------------------------


class _SyntheticTextModel(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        rng_key = mx.random.key(20261127)
        # Orthonormal-ish embedding table so each token ID has a crisp signature
        self.embed_table = mx.random.normal((vocab_size, hidden_size), key=rng_key) * 0.25
        mx.eval(self.embed_table)

    def embed(self, inputs: mx.array) -> mx.array:
        return self.embed_table[inputs].astype(mx.bfloat16)

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        *,
        num_passes: int | None = None,
        **kwargs,
    ) -> mx.array:
        x = self.embed(inputs) if input_embeddings is None else input_embeddings.astype(mx.bfloat16)
        B, L, D = x.shape
        if cache is None:
            return x
        h = x
        for v_idx, pair in enumerate(cache):
            kv_c, conv_c = pair[0], pair[1]
            # Write current step representations into real Quantized KV (shape [B, 1, L, 128])
            k = h[:, None, :, :]
            v = h[:, None, :, :]
            kv_c.update(k, v)
            # Update 4-tap ShortConv state
            tail = h[:, -3:, :] if L >= 3 else mx.concatenate([mx.zeros((B, 3 - L, D), dtype=h.dtype), h], axis=1)
            for j in range(4):
                prev = conv_c[j]
                conv_c[j] = tail if prev is None else (0.5 * prev + 0.5 * tail)
            # Global visit readout: attend strongly to stored latent cache so receiver depends causally on KV!
            if isinstance(kv_c, HadamardQuantKVCache) and kv_c.offset > 0:
                k_all, v_all = kv_c.fetch_dequantized(dtype=mx.float32)  # [B, 1, S, D]
                # Mean of the most recent positions (latent delta carries the sender's distilled clue!)
                rec = mx.mean(v_all[:, 0, -min(int(kv_c.offset), 6) :, :], axis=1, keepdims=True)
                h = (0.35 * h.astype(mx.float32) + 0.65 * mx.broadcast_to(rec, (B, L, D))).astype(mx.bfloat16)
        return h


class SyntheticHybridInklingModel(nn.Module):
    """Tiny 4-visit hybrid Inkling twin (Sliding k8v4 + Global k8v4 + Sliding k8v4 + Global k4v4 + 4-tap Conv)."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 128):
        super().__init__()
        self.args = SimpleNamespace(
            eos_token_id=0,
            text=SimpleNamespace(
                vocab_size=vocab_size,
                unpadded_vocab_size=vocab_size,
                hidden_size=hidden_size,
                final_logit_softcapping=30.0,
                sliding_window_size=32,
                num_passes=1,
            ),
        )
        self.language_model = _SyntheticTextModel(vocab_size=vocab_size, hidden_size=hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        # Tie lm_head close to embed_table so latent vectors project cleanly to target tokens
        self.lm_head.weight = self.language_model.embed_table.astype(mx.bfloat16)
        mx.eval(self.lm_head.weight)

    def project_logits(self, hidden_states: mx.array) -> mx.array:
        lg = self.lm_head(hidden_states).astype(mx.float32)
        return mx.tanh(lg / 30.0) * 30.0

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        *,
        num_passes: int | None = None,
        return_logits: bool = True,
        last_token_only: bool = False,
        **kwargs,
    ) -> mx.array | None:
        h = self.language_model(inputs, cache=cache, input_embeddings=input_embeddings, num_passes=num_passes)
        if not return_logits:
            return None
        if last_token_only:
            h = h[:, -1:, :]
        return self.project_logits(h)

    def make_cache(
        self,
        num_passes: int | None = None,
        *,
        kv_mode: str = "tiered",
        sliding_kv_mode: str = "k8v4",
    ) -> list[CacheList]:
        return [
            CacheList(QuantRotatingKVCache(max_size=32, k_bits=8, v_bits=4, rotate_k=False, rotate_v=True), ArraysCache(4)),
            CacheList(HadamardQuantKVCache(k_bits=8, v_bits=4, rotate_k=False, rotate_v=True), ArraysCache(4)),
            CacheList(QuantRotatingKVCache(max_size=32, k_bits=8, v_bits=4, rotate_k=False, rotate_v=True), ArraysCache(4)),
            CacheList(HadamardQuantKVCache(k_bits=4, v_bits=4, rotate_k=True, rotate_v=True), ArraysCache(4)),
        ]


# ---------------------------------------------------------------------------
# Built-in Split-Evidence Live Tasks (where 2026 causal audits show latent comm pays!)
# ---------------------------------------------------------------------------

LIVE_SPLIT_EVIDENCE_TASKS = [
    {
        "task_id": "split_mod_01",
        "sender_prompt": (
            "Private evidence for Agent A only:\n"
            "- Project codename: HELIOS-7\n"
            "- Secret multiplier: 13\n"
            "- Offset: 5\n"
            "Analyze the evidence carefully and retain the exact numbers."
        ),
        "receiver_suffix": "\nQuestion: Compute (secret_multiplier * 4) + offset and output ONLY the integer.",
        "expected": "57",
    },
    {
        "task_id": "split_mod_02",
        "sender_prompt": (
            "Private evidence for Agent A only:\n"
            "- Project codename: BOREAL-3\n"
            "- Secret multiplier: 19\n"
            "- Offset: 7\n"
            "Analyze the evidence carefully and retain the exact numbers."
        ),
        "receiver_suffix": "\nQuestion: Compute (secret_multiplier * 4) + offset and output ONLY the integer.",
        "expected": "83",
    },
    {
        "task_id": "split_bug_03",
        "sender_prompt": (
            "Private code audit findings:\n"
            "Function `clamp_ring(idx, cap)` currently returns `idx % (cap - 1)` instead of `idx % cap`.\n"
            "Retain the exact bug root cause and fix."
        ),
        "receiver_suffix": "\nQuestion: What is the fixed expression for `clamp_ring(idx, cap)`? Output ONLY the expression.",
        "expected": "idx % cap",
    },
    {
        "task_id": "split_bug_04",
        "sender_prompt": (
            "Private code audit findings:\n"
            "Function `next_even(n)` currently returns `n + 1 if n % 2 == 0 else n + 2` instead of `n + 2 if n % 2 == 0 else n + 1`.\n"
            "Retain the exact bug root cause and fix."
        ),
        "receiver_suffix": "\nQuestion: What should `next_even(6)` return after the fix? Output ONLY the integer.",
        "expected": "8",
    },
]


def _run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    model = SyntheticHybridInklingModel(vocab_size=64, hidden_size=128)
    secret = b"dry-run-audit-key"

    # Build 4 synthetic split-evidence tasks where each sender has a distinct private clue token
    tasks = [
        AuditTask(
            task_id=f"synth_{i}",
            sender_prompt_ids=[10, 11, 12, 20 + i, 20 + i, 20 + i],
            receiver_suffix_ids=[5],
            expected_answer=str(20 + i),
        )
        for i in range(4)
    ]

    def decode_fn(ids: list[int]) -> str:
        return " ".join(str(x) for x in ids)

    def encode_fn(text: str) -> list[int]:
        out = [int(tok) for tok in text.split() if tok.isdigit() and 0 <= int(tok) < 64]
        return out or [1]

    def grade_fn(ans: str, expected: str) -> bool:
        return expected in ans.split()[:2]

    kite_visits = [int(x) for x in args.kite_visits.split(",") if x.strip()] if args.kite_visits else None
    report = run_causal_audit(
        model,
        tasks,
        decode_fn=decode_fn,
        encode_fn=encode_fn,
        grade_fn=grade_fn,
        n_latent_steps=args.latent_steps,
        latent_mode=args.latent_mode,
        text_plan_tokens=4,
        receiver_max_tokens=2,
        kite_visits=kite_visits,
        select_keep_ratio=args.select_keep_ratio,
        secret_key=secret,
    )

    # Also verify CanonicalMerge CvRDT permutation invariance on 3 parallel branches
    shared_prefix = [10, 11, 12, 13]
    b0 = run_latent_steps(model, shared_prefix + [21], n_latent_steps=4, mode=args.latent_mode, source_id="b0")
    b1 = run_latent_steps(model, shared_prefix + [22], n_latent_steps=4, mode=args.latent_mode, source_id="b1")
    b2 = run_latent_steps(model, shared_prefix + [23], n_latent_steps=4, mode=args.latent_mode, source_id="b2")
    # Adjust prompt_len to shared prefix length so CanonicalMerge aligns all 3 branches
    for b in (b0, b1, b2):
        b.prompt_len = len(shared_prefix)
    m_abc = canonical_merge_states([b0, b1, b2], secret_key=secret)
    m_cba = canonical_merge_states([b2, b1, b0], secret_key=secret)
    merge_invariant = (m_abc.manifest_hmac == m_cba.manifest_hmac) and m_abc.verify(secret)

    payload = {
        "mode": "dry-run",
        "report": asdict(report),
        "passes_causal_gate": report.passes_causal_gate(),
        "canonical_merge_bit_identical": merge_invariant,
        "merged_total_len": m_abc.total_len,
        "merged_nbytes": m_abc.nbytes,
    }
    return payload


def _run_live(args: argparse.Namespace) -> dict[str, Any]:
    busy = _listening_ports()
    if busy and not args.allow_gpu_coexist:
        raise RuntimeError(
            f"Refusing to run --mode live while production servers are listening on ports {busy}. "
            "Stop production first or pass --allow-gpu-coexist explicitly."
        )
    from inkling_lab.loader import DEFAULT_MODEL_DIR, load_inkling

    model_dir = args.model_dir or DEFAULT_MODEL_DIR
    model, tok = load_inkling(model_dir, verbose=True)

    raw_tasks = LIVE_SPLIT_EVIDENCE_TASKS
    if args.tasks_jsonl:
        raw_tasks = [json.loads(ln) for ln in Path(args.tasks_jsonl).read_text().splitlines() if ln.strip()]

    tasks = [
        AuditTask(
            task_id=str(r["task_id"]),
            sender_prompt_ids=tok.encode(r["sender_prompt"], add_special_tokens=True),
            receiver_suffix_ids=tok.encode(r["receiver_suffix"], add_special_tokens=False),
            expected_answer=str(r["expected"]),
        )
        for r in raw_tasks
    ]

    kite_visits = [int(x) for x in args.kite_visits.split(",") if x.strip()] if args.kite_visits else None
    report = run_causal_audit(
        model,
        tasks,
        decode_fn=lambda ids: tok.decode(ids, skip_special_tokens=True).strip(),
        encode_fn=lambda s: tok.encode(s, add_special_tokens=False),
        grade_fn=lambda ans, exp: exp.lower() in ans.lower(),
        n_latent_steps=args.latent_steps,
        latent_mode=args.latent_mode,
        text_plan_tokens=args.text_plan_tokens,
        receiver_max_tokens=args.receiver_max_tokens,
        kite_visits=kite_visits,
        select_keep_ratio=args.select_keep_ratio,
    )
    return {
        "mode": "live",
        "model_dir": str(model_dir),
        "report": asdict(report),
        "passes_causal_gate": report.passes_causal_gate(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    parser.add_argument("--latent-mode", choices=("soft_embed", "latentmas_ridge", "norm_match"), default="soft_embed")
    parser.add_argument("--latent-steps", type=int, default=8)
    parser.add_argument("--text-plan-tokens", type=int, default=48)
    parser.add_argument("--receiver-max-tokens", type=int, default=32)
    parser.add_argument("--kite-visits", default="", help="Comma-separated global visit indices for KITE key-layer transfer")
    parser.add_argument("--select-keep-ratio", type=float, default=1.0, help="SelectKV delta retention ratio in (0, 1]")
    parser.add_argument("--model-dir", default="", help="Optional Inkling-2-Mini model path for --mode live")
    parser.add_argument("--tasks-jsonl", default="", help="Optional custom JSONL task suite for --mode live")
    parser.add_argument("--allow-gpu-coexist", action="store_true", help="Allow --mode live even if production ports are listening")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    payload = _run_dry_run(args) if args.mode == "dry-run" else _run_live(args)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rep = payload["report"]
    print(
        f"[LatentComm Causal Audit · {payload['mode']} · {rep['mode']} · M={rep['n_latent_steps']}]\n"
        f"  text_handoff   = {rep['acc_text_handoff']:.3f} (sender_toks={rep['mean_text_sender_tokens']}, {rep['mean_text_ms']:.1f} ms)\n"
        f"  latent_real    = {rep['acc_latent_real']:.3f} (sender_toks=0, {rep['mean_latent_ms']:.1f} ms)\n"
        f"  latent_deranged= {rep['acc_latent_deranged']:.3f} (CAUSAL CONTROL)\n"
        f"  latent_zeroed  = {rep['acc_latent_zeroed']:.3f} (NULL CONTROL)\n"
        f"  causal_lift    = {rep['causal_lift']:+.3f} | passes_causal_gate={payload['passes_causal_gate']}"
    )
    if "canonical_merge_bit_identical" in payload:
        print(
            f"  CanonicalMerge CvRDT bit-identical={payload['canonical_merge_bit_identical']} "
            f"(merged_len={payload['merged_total_len']}, bytes={payload['merged_nbytes']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
