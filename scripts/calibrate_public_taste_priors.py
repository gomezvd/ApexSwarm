#!/usr/bin/env python3
"""Distill empirical public taste priors from HuggingFace human-preference datasets.

Fetches evenly spaced stratified human-preference pairs via HuggingFace Datasets
Server HTTP JSON (pure stdlib urllib.request, zero multi-GB downloads), extracts
16-D perceptual feature vectors via ``inkling_lab.aesthetic_oracle``, tunes L2
regularization with 5-fold CV strictly on the 80% train split, evaluates on the
untouched 20% held-out split (including length-controlled, hand-crafted prior,
and length-only baselines), and writes a compact JSON artifact to:

    ApexSwarm/assets/taste_priors/public_taste_priors.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from inkling_lab.aesthetic_oracle import (  # noqa: E402
    DEFAULT_EMPIRICAL_PRIORS_PATH,
    FEATURE_NAMES,
    PUBLIC_TASTE_PRIORS,
    ArtifactKind,
    PersonalTasteOracle,
    extract_feature_vector,
)

HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
LITBENCH_DATASET = "SAA-Lab/LitBench-Train"
WEBDEV_DATASET = "lmarena-ai/webdev-arena-preference-10k"
L2_GRID: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
TARGET_PRIOR_NORM: float = 1.2

_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_-]*)\s*\n(.*?)```", re.S)
_WEB_MARKUP_RE = re.compile(
    r"(?:<!doctype\s+html|<html\b|<div\b|<section\b|<header\b|<main\b|<style\b|<svg\b|\bclassName\s*=)",
    re.I,
)


def _load_hf_token() -> str | None:
    env_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    try:
        if tok_path.is_file():
            tok = tok_path.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    except OSError:
        pass
    return None


def _http_get_json(
    url: str,
    *,
    hf_token: str | None = None,
    timeout: float = 30.0,
    max_retries: int = 6,
) -> dict[str, Any]:
    headers = {"User-Agent": "ApexSwarm-TasteCalibrator/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    backoff = 1.5
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = backoff
                if retry_after:
                    try:
                        wait_s = max(wait_s, float(retry_after))
                    except ValueError:
                        pass
                time.sleep(min(wait_s, 30.0))
                backoff = min(backoff * 2.0, 30.0)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(backoff, 20.0))
                backoff = min(backoff * 2.0, 20.0)
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_stratified_rows(
    dataset: str,
    config: str,
    split: str,
    *,
    num_pages: int = 14,
    page_size: int = 100,
    hf_token: str | None = None,
    cache_dir: Path | None = None,
    pause_sec: float = 0.25,
) -> tuple[list[dict[str, Any]], int]:
    """Fetch evenly spaced stratified pages across the full dataset to eliminate ordering bias."""
    safe_slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"{dataset}__{config}__{split}__p{num_pages}x{page_size}")
    cache_path = (cache_dir / f"{safe_slug}.json") if cache_dir is not None else None
    if cache_path is not None and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached["rows"], int(cached["num_rows_total"])

    def _page_url(offset: int, length: int) -> str:
        qs = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": length,
            }
        )
        return f"{HF_ROWS_ENDPOINT}?{qs}"

    first = _http_get_json(_page_url(0, page_size), hf_token=hf_token)
    num_rows_total = int(first.get("num_rows_total", 0))
    all_rows: list[dict[str, Any]] = [
        r["row"] for r in first.get("rows", []) if isinstance(r, dict) and "row" in r
    ]

    max_offset = max(0, num_rows_total - page_size)
    if num_pages > 1 and max_offset > 0:
        offsets: list[int] = []
        for i in range(1, num_pages):
            off = int(round(i * max_offset / (num_pages - 1)))
            if off > 0 and off not in offsets:
                offsets.append(off)
        for off in offsets:
            if pause_sec > 0:
                time.sleep(pause_sec)
            page = _http_get_json(_page_url(off, page_size), hf_token=hf_token)
            all_rows.extend(
                r["row"] for r in page.get("rows", []) if isinstance(r, dict) and "row" in r
            )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"num_rows_total": num_rows_total, "rows": all_rows}),
            encoding="utf-8",
        )
    return all_rows, num_rows_total


def _uniform_cap(pairs: list[tuple[str, str]], max_pairs: int, seed: int) -> list[tuple[str, str]]:
    """Deterministically subsample across all strata without dropping tail pages."""
    if max_pairs <= 0 or len(pairs) <= max_pairs:
        return pairs
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(pairs)), max_pairs))
    return [pairs[i] for i in idx]


def extract_litbench_pairs(
    rows: list[dict[str, Any]],
    *,
    min_chars: int = 200,
    min_upvote_gap: int = 5,
    max_pairs: int = 0,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Filter high-signal prose preference pairs from SAA-Lab/LitBench-Train."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        chosen = str(row.get("chosen_story") or "").strip()
        rejected = str(row.get("rejected_story") or "").strip()
        if len(chosen) < min_chars or len(rejected) < min_chars:
            continue
        try:
            cu = int(row.get("chosen_upvotes") or 0)
            ru = int(row.get("rejected_upvotes") or 0)
        except (TypeError, ValueError):
            continue
        if cu <= ru or (cu - ru) < min_upvote_gap:
            continue
        sig = (chosen[:160], rejected[:160])
        if sig in seen:
            continue
        seen.add(sig)
        pairs.append((chosen, rejected))
    return _uniform_cap(pairs, max_pairs, seed)


def _extract_assistant_web_code(conversation: Any) -> str:
    """Extract rendered HTML/JSX/CSS code from a WebDev Arena conversation."""
    if not isinstance(conversation, list):
        return ""
    for msg in reversed(conversation):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        obj = msg.get("object")
        if isinstance(obj, dict):
            code = obj.get("code")
            if isinstance(code, str) and len(code.strip()) >= 80 and _WEB_MARKUP_RE.search(code):
                return code.strip()
        content = msg.get("content")
        text_parts: list[str] = []
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    text_parts.append(item["text"])
                elif isinstance(item, str):
                    text_parts.append(item)
        full_text = "\n".join(text_parts).strip()
        if not full_text:
            continue
        best_block = ""
        for _lang, body in _CODE_FENCE_RE.findall(full_text):
            cand = body.strip()
            if _WEB_MARKUP_RE.search(cand) and len(cand) > len(best_block):
                best_block = cand
        if len(best_block) >= 80:
            return best_block
        if len(full_text) >= 80 and _WEB_MARKUP_RE.search(full_text):
            return full_text
    return ""


def extract_webdev_pairs(
    rows: list[dict[str, Any]],
    *,
    min_chars: int = 80,
    max_pairs: int = 0,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Filter clear-winner HTML/JSX/CSS preference pairs from WebDev Arena."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        winner = str(row.get("winner") or "").strip()
        if winner not in ("model_a", "model_b"):
            continue
        code_a = _extract_assistant_web_code(row.get("conversation_a"))
        code_b = _extract_assistant_web_code(row.get("conversation_b"))
        if len(code_a) < min_chars or len(code_b) < min_chars:
            continue
        win_code, lose_code = (code_a, code_b) if winner == "model_a" else (code_b, code_a)
        if win_code == lose_code:
            continue
        sig = (win_code[:160], lose_code[:160])
        if sig in seen:
            continue
        seen.add(sig)
        pairs.append((win_code, lose_code))
    return _uniform_cap(pairs, max_pairs, seed)


def _normalize_weights(weights: dict[str, float], target_norm: float = TARGET_PRIOR_NORM) -> dict[str, float]:
    vec = {k: float(weights.get(k, 0.0)) for k in FEATURE_NAMES}
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm <= 1e-12:
        return {k: 0.0 for k in FEATURE_NAMES}
    scale = target_norm / norm
    return {k: round(v * scale, 5) for k, v in vec.items()}


def _eval_weights(
    weights: dict[str, float],
    records: list[dict[str, Any]],
) -> tuple[float, float]:
    """Return (pairwise_accuracy, mean_bt_logloss) on a list of pre-extracted pair records."""
    if not records:
        return (0.0, 0.0)
    oracle = PersonalTasteOracle(prior_name="eval", prior_weights=weights)
    correct = 0
    total_loss = 0.0
    for rec in records:
        p = oracle.predict_win_prob(rec["phi_w"], rec["phi_l"])
        if p > 0.5:
            correct += 1
        p_clip = min(max(p, 1e-9), 1.0 - 1e-9)
        total_loss -= math.log(p_clip)
    return (correct / len(records), total_loss / len(records))


def _eval_length_baseline(records: list[dict[str, Any]]) -> float:
    if not records:
        return 0.0
    return sum(1 for r in records if r["len_w"] > r["len_l"]) / len(records)


def _fit_from_records(
    records: list[dict[str, Any]],
    *,
    prior_name: str,
    prior_weights: dict[str, float],
    l2_reg: float,
) -> PersonalTasteOracle:
    oracle = PersonalTasteOracle(
        prior_name=prior_name,
        prior_weights=prior_weights,
        l2_reg=l2_reg,
    )
    for idx, rec in enumerate(records):
        oracle.record_preference(rec["phi_w"], rec["phi_l"], kind=rec["kind"], note=f"p{idx}")
    oracle.fit(l2_reg=l2_reg, steps=250, lr=0.25)
    return oracle


def calibrate_domain_corpus(
    *,
    corpus_name: str,
    dataset_id: str,
    config: str,
    split: str,
    num_rows_total: int,
    rows_fetched: int,
    raw_pairs: list[tuple[str, str]],
    kind: ArtifactKind,
    regularization_prior_name: str,
    handcrafted_prior_name: str,
    seed: int = 42,
    l2_grid: tuple[float, ...] = L2_GRID,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Run strict 80/20 split, 5-fold CV on train only, fit_from_corpus, and held-out eval."""
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    for win_text, lose_text in raw_pairs:
        phi_w = extract_feature_vector(win_text, kind=kind)
        phi_l = extract_feature_vector(lose_text, kind=kind)
        records.append(
            {
                "win_text": win_text,
                "lose_text": lose_text,
                "phi_w": phi_w,
                "phi_l": phi_l,
                "len_w": len(win_text),
                "len_l": len(lose_text),
                "kind": kind.value,
            }
        )

    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    shuffled = [records[i] for i in indices]

    n_total = len(shuffled)
    n_train = int(round(0.8 * n_total))
    train_recs = shuffled[:n_train]
    test_recs = shuffled[n_train:]
    test_lc_recs = [
        r for r in test_recs if 0.8 <= (r["len_w"] / max(1, r["len_l"])) <= 1.25
    ]

    # Identify active features STRICTLY from the 80% train split (zero test leakage)
    active_features: set[str] = set()
    for feat in FEATURE_NAMES:
        deltas = [r["phi_w"][feat] - r["phi_l"][feat] for r in train_recs]
        mean_d = sum(deltas) / max(1, len(deltas))
        var_d = sum((d - mean_d) ** 2 for d in deltas) / max(1, len(deltas))
        if var_d > 1e-10:
            active_features.add(feat)

    # Domain-masked Bayesian prior: regularize active domain features toward the
    # Bayesian prior while holding inactive cross-domain dimensions strictly at 0.0.
    base_prior = PUBLIC_TASTE_PRIORS[regularization_prior_name]
    domain_prior = _normalize_weights(
        {k: (base_prior[k] if k in active_features else 0.0) for k in FEATURE_NAMES},
        target_norm=TARGET_PRIOR_NORM,
    )

    # 5-fold cross-validation strictly on the 80% train split
    n_folds = 5
    folds = [train_recs[i::n_folds] for i in range(n_folds)]
    best_l2 = l2_grid[0]
    best_key = (-1.0, float("-inf"))
    best_cv_acc = 0.0
    best_cv_loss = 0.0

    for l2 in l2_grid:
        fold_accs: list[float] = []
        fold_losses: list[float] = []
        for f_idx in range(n_folds):
            val_fold = folds[f_idx]
            tr_fold = [item for j, fl in enumerate(folds) if j != f_idx for item in fl]
            fold_oracle = _fit_from_records(
                tr_fold,
                prior_name=regularization_prior_name,
                prior_weights=domain_prior,
                l2_reg=l2,
            )
            acc_f, loss_f = _eval_weights(fold_oracle.weights, val_fold)
            fold_accs.append(acc_f)
            fold_losses.append(loss_f)
        mean_acc = sum(fold_accs) / len(fold_accs)
        mean_loss = sum(fold_losses) / len(fold_losses)
        cand_key = (round(mean_acc, 6), -mean_loss)
        if cand_key > best_key:
            best_key = cand_key
            best_l2 = float(l2)
            best_cv_acc = mean_acc
            best_cv_loss = mean_loss

    # Final fit on full 80% train split via PersonalTasteOracle.fit_from_corpus(...)
    train_text_pairs = [(r["win_text"], r["lose_text"]) for r in train_recs]
    fitted_oracle = PersonalTasteOracle.fit_from_corpus(
        train_text_pairs,
        kind=kind,
        prior_name=regularization_prior_name,
        prior_weights=domain_prior,
        l2_reg=best_l2,
        steps=250,
        lr=0.25,
    )

    raw_weights = dict(fitted_oracle.weights)
    norm_weights = _normalize_weights(raw_weights, target_norm=TARGET_PRIOR_NORM)

    # Strict held-out 20% evaluations
    heldout_acc, heldout_logloss = _eval_weights(raw_weights, test_recs)
    lc_acc, _ = _eval_weights(raw_weights, test_lc_recs)

    hc_weights = PUBLIC_TASTE_PRIORS[handcrafted_prior_name]
    hc_acc, _ = _eval_weights(hc_weights, test_recs)
    hc_lc_acc, _ = _eval_weights(hc_weights, test_lc_recs)
    bal_acc, _ = _eval_weights(PUBLIC_TASTE_PRIORS["balanced_craft"], test_recs)

    len_base_acc = _eval_length_baseline(test_recs)
    len_base_lc_acc = _eval_length_baseline(test_lc_recs)

    top_pos = [
        [k, round(v, 4)]
        for k, v in sorted(norm_weights.items(), key=lambda kv: kv[1], reverse=True)
        if v > 1e-4
    ][:5]
    top_neg = [
        [k, round(v, 4)]
        for k, v in sorted(norm_weights.items(), key=lambda kv: kv[1])
        if v < -1e-4
    ][:5]

    elapsed_s = round(time.perf_counter() - t0, 2)

    dataset_prov = {
        "dataset": dataset_id,
        "config": config,
        "split": split,
        "num_rows_total": num_rows_total,
        "rows_fetched": rows_fetched,
        "n_pairs": n_total,
        "n_train": len(train_recs),
        "n_test": len(test_recs),
        "n_test_length_controlled": len(test_lc_recs),
        "split_seed": seed,
        "best_l2_reg": best_l2,
        "regularization_prior": regularization_prior_name,
    }

    prior_entry = {
        "domain": kind.value,
        "dataset": dataset_id,
        "n_train": len(train_recs),
        "n_test": len(test_recs),
        "n_test_length_controlled": len(test_lc_recs),
        "best_l2_reg": best_l2,
        "cv_acc": round(best_cv_acc, 4),
        "cv_logloss": round(best_cv_loss, 4),
        "heldout_acc": round(heldout_acc, 4),
        "heldout_logloss": round(heldout_logloss, 4),
        "length_controlled_acc": round(lc_acc, 4),
        "handcrafted_prior_name": handcrafted_prior_name,
        "handcrafted_prior_acc": round(hc_acc, 4),
        "handcrafted_length_controlled_acc": round(hc_lc_acc, 4),
        "balanced_craft_acc": round(bal_acc, 4),
        "length_baseline_acc": round(len_base_acc, 4),
        "length_baseline_length_controlled_acc": round(len_base_lc_acc, 4),
        "top_positive_features": top_pos,
        "top_negative_features": top_neg,
        "feature_names": list(FEATURE_NAMES),
        "weights": norm_weights,
    }

    print(
        f"[{corpus_name}] pairs={n_total} (train={len(train_recs)}, test={len(test_recs)}, "
        f"len_ctrl={len(test_lc_recs)}) | best_l2={best_l2} (5f-CV={best_cv_acc:.2%}) | "
        f"heldout={heldout_acc:.2%} vs {handcrafted_prior_name}={hc_acc:.2%} vs "
        f"balanced_craft={bal_acc:.2%} vs len_base={len_base_acc:.2%} | "
        f"len_ctrl: emp={lc_acc:.2%} vs hc={hc_lc_acc:.2%} vs len={len_base_lc_acc:.2%} ({elapsed_s}s)"
    )
    print(f"  top_positive: {top_pos}")
    print(f"  top_negative: {top_neg}")
    return dataset_prov, prior_entry, test_recs


def build_blended_prior(
    prose_entry: dict[str, Any],
    ui_entry: dict[str, Any],
    prose_test_recs: list[dict[str, Any]],
    ui_test_recs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Blend normalized prose and UI empirical vectors across all 16 perceptual features."""
    wp = prose_entry["weights"]
    wu = ui_entry["weights"]
    raw_blend: dict[str, float] = {}
    for feat in FEATURE_NAMES:
        vp = float(wp.get(feat, 0.0))
        vu = float(wu.get(feat, 0.0))
        if abs(vp) > 1e-6 and abs(vu) > 1e-6:
            raw_blend[feat] = 0.5 * (vp + vu)
        elif abs(vp) > 1e-6:
            raw_blend[feat] = vp
        else:
            raw_blend[feat] = vu

    norm_blend = _normalize_weights(raw_blend, target_norm=TARGET_PRIOR_NORM)
    prose_acc, _ = _eval_weights(norm_blend, prose_test_recs)
    ui_acc, _ = _eval_weights(norm_blend, ui_test_recs)
    prose_lc = [r for r in prose_test_recs if 0.8 <= (r["len_w"] / max(1, r["len_l"])) <= 1.25]
    ui_lc = [r for r in ui_test_recs if 0.8 <= (r["len_w"] / max(1, r["len_l"])) <= 1.25]
    combined_test = prose_test_recs + ui_test_recs
    combined_lc = prose_lc + ui_lc

    comb_acc, comb_loss = _eval_weights(norm_blend, combined_test)
    comb_lc_acc, _ = _eval_weights(norm_blend, combined_lc)
    bal_comb_acc, _ = _eval_weights(PUBLIC_TASTE_PRIORS["balanced_craft"], combined_test)
    bal_comb_lc_acc, _ = _eval_weights(PUBLIC_TASTE_PRIORS["balanced_craft"], combined_lc)
    len_comb_acc = _eval_length_baseline(combined_test)
    len_comb_lc_acc = _eval_length_baseline(combined_lc)

    top_pos = [
        [k, round(v, 4)]
        for k, v in sorted(norm_blend.items(), key=lambda kv: kv[1], reverse=True)
        if v > 1e-4
    ][:5]
    top_neg = [
        [k, round(v, 4)]
        for k, v in sorted(norm_blend.items(), key=lambda kv: kv[1])
        if v < -1e-4
    ][:5]

    print(
        f"[empirical_blended_craft] combined_heldout={comb_acc:.2%} "
        f"(prose={prose_acc:.2%}, ui={ui_acc:.2%}) vs balanced_craft={bal_comb_acc:.2%} "
        f"vs len_base={len_comb_acc:.2%} | len_ctrl={comb_lc_acc:.2%} "
        f"(hc={bal_comb_lc_acc:.2%}, len={len_comb_lc_acc:.2%})"
    )
    return {
        "domain": "blended",
        "dataset": f"{LITBENCH_DATASET} + {WEBDEV_DATASET}",
        "n_train": int(prose_entry["n_train"]) + int(ui_entry["n_train"]),
        "n_test": len(combined_test),
        "n_test_length_controlled": len(combined_lc),
        "heldout_acc": round(comb_acc, 4),
        "heldout_logloss": round(comb_loss, 4),
        "prose_heldout_acc": round(prose_acc, 4),
        "ui_heldout_acc": round(ui_acc, 4),
        "length_controlled_acc": round(comb_lc_acc, 4),
        "handcrafted_prior_name": "balanced_craft",
        "handcrafted_prior_acc": round(bal_comb_acc, 4),
        "handcrafted_length_controlled_acc": round(bal_comb_lc_acc, 4),
        "length_baseline_acc": round(len_comb_acc, 4),
        "length_baseline_length_controlled_acc": round(len_comb_lc_acc, 4),
        "top_positive_features": top_pos,
        "top_negative_features": top_neg,
        "feature_names": list(FEATURE_NAMES),
        "weights": norm_blend,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate empirical public taste priors from HuggingFace preference datasets."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_EMPIRICAL_PRIORS_PATH,
        help=f"Output JSON artifact path (default: {DEFAULT_EMPIRICAL_PRIORS_PATH})",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic train/test split seed.")
    parser.add_argument("--litbench-pages", type=int, default=14, help="Stratified 100-row LitBench pages.")
    parser.add_argument("--litbench-max-pairs", type=int, default=0, help="Optional uniform cap on LitBench pairs (0=all).")
    parser.add_argument("--litbench-min-gap", type=int, default=5, help="Minimum upvote gap for LitBench pairs.")
    parser.add_argument("--webdev-pages", type=int, default=14, help="Stratified 100-row WebDev Arena pages.")
    parser.add_argument("--webdev-max-pairs", type=int, default=0, help="Optional uniform cap on WebDev pairs (0=all).")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional directory to cache raw HF pages.")
    args = parser.parse_args(argv)

    hf_token = _load_hf_token()
    print(f"Starting public taste prior calibration (seed={args.seed}, hf_auth={bool(hf_token)})...")

    lb_rows, lb_total = fetch_stratified_rows(
        LITBENCH_DATASET,
        "default",
        "train",
        num_pages=args.litbench_pages,
        page_size=100,
        hf_token=hf_token,
        cache_dir=args.cache_dir,
    )
    lb_pairs = extract_litbench_pairs(
        lb_rows,
        min_chars=200,
        min_upvote_gap=args.litbench_min_gap,
        max_pairs=args.litbench_max_pairs,
        seed=args.seed,
    )
    if len(lb_pairs) < 50:
        raise RuntimeError(f"Insufficient LitBench pairs after filtering: {len(lb_pairs)}")

    wd_rows, wd_total = fetch_stratified_rows(
        WEBDEV_DATASET,
        "default",
        "test",
        num_pages=args.webdev_pages,
        page_size=100,
        hf_token=hf_token,
        cache_dir=args.cache_dir,
    )
    wd_pairs = extract_webdev_pairs(
        wd_rows,
        min_chars=80,
        max_pairs=args.webdev_max_pairs,
        seed=args.seed,
    )
    if len(wd_pairs) < 50:
        raise RuntimeError(f"Insufficient WebDev Arena pairs after filtering: {len(wd_pairs)}")

    lb_prov, lb_prior, lb_test = calibrate_domain_corpus(
        corpus_name="empirical_litbench_prose",
        dataset_id=LITBENCH_DATASET,
        config="default",
        split="train",
        num_rows_total=lb_total,
        rows_fetched=len(lb_rows),
        raw_pairs=lb_pairs,
        kind=ArtifactKind.PROSE,
        regularization_prior_name="literary_antislop",
        handcrafted_prior_name="literary_antislop",
        seed=args.seed,
    )

    wd_prov, wd_prior, wd_test = calibrate_domain_corpus(
        corpus_name="empirical_webdev_arena_ui",
        dataset_id=WEBDEV_DATASET,
        config="default",
        split="test",
        num_rows_total=wd_total,
        rows_fetched=len(wd_rows),
        raw_pairs=wd_pairs,
        kind=ArtifactKind.HTML_UI,
        regularization_prior_name="balanced_craft",
        handcrafted_prior_name="editorial_swiss",
        seed=args.seed,
    )

    blended_prior = build_blended_prior(lb_prior, wd_prior, lb_test, wd_test)

    artifact = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_seed": args.seed,
        "feature_names": list(FEATURE_NAMES),
        "datasets": {
            "litbench_prose": lb_prov,
            "webdev_arena_ui": wd_prov,
        },
        "priors": {
            "empirical_litbench_prose": lb_prior,
            "empirical_webdev_arena_ui": wd_prior,
            "empirical_blended_craft": blended_prior,
        },
    }

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    payload = json.dumps(artifact, indent=2, sort_keys=False) + "\n"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    print(f"Wrote {out_path} ({len(payload)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
