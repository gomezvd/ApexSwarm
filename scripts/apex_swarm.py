"""Plan, generate, execute and select a response using one local chat model."""

import argparse
import ast
import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time

import aiohttp

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import apex_brute_fuzzer
import apex_component_swarm
import apex_review
import apex_sandbox
import apex_utils
import apex_v4_arena
import apex_verify_guards

try:
    import apex_patch_swarm
except Exception:
    apex_patch_swarm = None

try:
    import apex_longctx_swarm
except Exception:
    apex_longctx_swarm = None

_REPO_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT_DIR not in sys.path:
    sys.path.insert(0, _REPO_ROOT_DIR)
try:
    from inkling_lab.photon_context import (
        build_perturbed_variants as _photon_build_perturbed_variants,
        build_perturbed_variants_with_meta as _photon_build_perturbed_variants_with_meta,
    )
except Exception:
    _photon_build_perturbed_variants = None
    _photon_build_perturbed_variants_with_meta = None

try:
    from inkling_lab import metal_swap as _metal_swap
except Exception:
    _metal_swap = None

_PHOTON_CODET_POOL_LOCK = threading.Lock()
_PHOTON_CODET_POOL_CACHE: dict[str, object] = {}


def _resolve_photon_codet_dir(explicit: str | None = None) -> Path | None:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit).expanduser())
    env_dir = os.environ.get("APEX_PHOTON_CODET_DIR", "").strip()
    if env_dir:
        cands.append(Path(env_dir).expanduser())
    root = Path(_REPO_ROOT_DIR)
    cands.extend([
        root / "output" / "photon_uptrain",
        root / "assets" / "photon_uptrain",
    ])
    for cand in cands:
        if (cand / "uptrain_adapters.safetensors").is_file() and (cand / "config.json").is_file():
            return cand.resolve()
    return None


def _get_photon_codet_pool(explicit_dir: str | None = None):
    ckpt_dir = _resolve_photon_codet_dir(explicit_dir)
    if ckpt_dir is None:
        return None
    key = str(ckpt_dir)
    with _PHOTON_CODET_POOL_LOCK:
        cached = _PHOTON_CODET_POOL_CACHE.get(key)
        if cached is not None:
            return cached
        from experimental.photon_uptrain.codet_pool import PhotonCodeTPool
        from experimental.photon_uptrain.model import PHOTONUptrainLM

        model, tokenizer = PHOTONUptrainLM.from_checkpoint(ckpt_dir)
        pool = PhotonCodeTPool(model, tokenizer)
        _PHOTON_CODET_POOL_CACHE[key] = pool
        return pool


def _extract_primary_python_func(code_src: str) -> str | None:
    try:
        tree = ast.parse(code_src)
    except SyntaxError:
        return None
    public_defs = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_")
    ]
    if public_defs:
        return public_defs[0]
    any_defs = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return any_defs[0] if any_defs else None


_MINI_PYTEST_SHIM = (
    "class _ApexMiniPytest:\n"
    "    class _Raises:\n"
    "        def __init__(self, exc): self.exc = exc\n"
    "        def __enter__(self): return self\n"
    "        def __exit__(self, et, ev, tb):\n"
    "            if et is None: raise AssertionError(f'Expected {self.exc}')\n"
    "            return issubclass(et, self.exc)\n"
    "    @classmethod\n"
    "    def raises(cls, exc): return cls._Raises(exc)\n"
    "pytest = _ApexMiniPytest()\n"
)


def _normalize_photon_codet_suite(snippet: str) -> str:
    """Convert `def test_*():` suites from PhotonCodeTPool into directly executable top-level suites for apex_sandbox."""
    text = (snippet or "").strip()
    if not text:
        return ""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ""

    # Strip `import pytest` since apex_sandbox runs without pytest; attach lightweight shim if needed.
    lines = text.splitlines()
    needs_pytest_shim = "pytest.raises" in text
    cleaned_lines = [ln for ln in lines if ln.strip() not in ("import pytest", "from pytest import raises")]
    text = "\n".join(cleaned_lines).strip()
    if not text:
        return ""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ""

    top_asserts = any(isinstance(n, ast.Assert) for n in tree.body)
    zero_arg_tests = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name.startswith("test")
        and not n.args.args
        and not n.args.posonlyargs
        and not n.args.kwonlyargs
    ]

    out = text
    if zero_arg_tests and not top_asserts:
        # Check whether the test functions are already called at module level
        called_names = {
            n.value.func.id
            for n in tree.body
            if isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
        }
        uncalled = [fn for fn in zero_arg_tests if fn.name not in called_names]
        if (
            len(tree.body) == 1
            and len(zero_arg_tests) == 1
            and not any(isinstance(sub, (ast.Return, ast.Global, ast.Nonlocal)) for sub in ast.walk(zero_arg_tests[0]))
        ):
            # Unnest single `def test_*():` body so split_python_test_suite() can split atomic asserts!
            import textwrap

            fn_node = zero_arg_tests[0]
            body_lines = text.splitlines()[fn_node.lineno:]
            unnested = textwrap.dedent("\n".join(body_lines)).strip()
            if unnested:
                try:
                    ast.parse(unnested)
                    out = unnested
                except SyntaxError:
                    out = text + "\n" + fn_node.name + "()"
        elif uncalled:
            out = text + "\n" + "\n".join(f"{fn.name}()" for fn in uncalled)

    if needs_pytest_shim and "pytest.raises" in out:
        out = _MINI_PYTEST_SHIM + out
    return out.strip()


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


_LOGPROBS_STAGES = frozenset({
    "program",
    "fast_program",
    "direct_candidate",
    "solver",
    "fast_solver",
    "direct_high",
    "repair",
    "ce_repair",
    "repair_clean_room",
})

# Only fire scratchpad-commit recovery on actual answer/code generation stages
# (NEVER on judge/referee/audit/plan/blind_test/fast_solver).
_COMMIT_RECOVERY_STAGES = frozenset({
    "solver",
    "program",
    "direct_candidate",
    "direct_high",
    "patch",
    "repair",
    "ce_repair",
    "repair_clean_room",
    "tir_repair",
    "inline_code_tir",
})

# Process-wide capability & rejected-feature caches so new Swarm instances
# per HTTP request never repeat HTTP 400 probes against Splash/TensorFold/Kapitsa.
_CAPS_CACHE: dict[tuple[str, str], dict] = {}
_CAPS_LOCKS: dict[tuple[int, str, str], asyncio.Lock] = {}
_LOOP_GUARD_REJECTED: set[str] = set()
_LOGPROBS_REJECTED: set[str] = set()
_CORTHEON_FLAG_REJECTED: set[str] = set()

class _TransientBackendError(RuntimeError):
    """Transient HTTP 502/503/504 backend error eligible for bounded retry."""


_UNFENCED_PY_PREFIXES = ("class ", "def ", "async def ", "import ", "from ", "@")


def _extract_unfenced_embedded_python(prompt: str) -> str:
    """Generic fallback extracting an unfenced Python module embedded in a patch prompt."""
    if not prompt or not prompt.strip():
        return ""
    lines = prompt.splitlines()
    n = len(lines)
    for start in range(n):
        line = lines[start]
        stripped = line.lstrip()
        if not stripped or line != stripped:
            continue
        if not any(stripped.startswith(p) for p in _UNFENCED_PY_PREFIXES):
            continue
        min_end = max(start + 8, n - 40)
        for end in range(n, min_end - 1, -1):
            snippet = "\n".join(lines[start:end]).strip()
            non_empty = [ln for ln in snippet.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
            if len(non_empty) < 8:
                break
            try:
                tree = ast.parse(snippet)
            except SyntaxError:
                continue
            if any(isinstance(nd, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) for nd in tree.body):
                return snippet
    return ""


def _parse_audit_verdict_label(text: str) -> str:
    """Parse explicit VALID vs INVALID auditor verdict; returns '' when empty/ambiguous."""
    s = (text or "").strip()
    if not s:
        return ""
    up = s.upper()
    if re.search(r"\bINVALID\b", up):
        return "INVALID"
    if re.search(r"\bVALID\b", up):
        return "VALID"
    return "" 

try:
    from swarm_code_utils import (
        ANGLES,
        FAST_EXPLORE_K_SCHEDULE,
        FAST_EXPLORE_STAGES,
        SHARED_SYSTEM,
        STAGE_ROLES,
        Problem,
        WaveBlackboard,
        _is_suspicious_empty_zero_json,
        _normalize_probe_output,
        _parse_referee_verdict,
        _parse_valid_verdict,
        _speed_tier,
        _summarize_sandbox_error,
        apply_search_replace,
        extract_code_block,
        extract_embedded_source,
        extract_json_object,
        extract_stdio_examples,
        gather_with_quorum,
        is_valid_python_syntax,
        resolve_node_bin,
        split_python_test_suite,
    )
except ImportError:
    from .swarm_code_utils import (
        ANGLES,
        FAST_EXPLORE_K_SCHEDULE,
        FAST_EXPLORE_STAGES,
        SHARED_SYSTEM,
        STAGE_ROLES,
        Problem,
        WaveBlackboard,
        _is_suspicious_empty_zero_json,
        _normalize_probe_output,
        _parse_referee_verdict,
        _parse_valid_verdict,
        _speed_tier,
        _summarize_sandbox_error,
        apply_search_replace,
        extract_code_block,
        extract_embedded_source,
        extract_json_object,
        extract_stdio_examples,
        gather_with_quorum,
        is_valid_python_syntax,
        resolve_node_bin,
        split_python_test_suite,
    )



# ===========================================================================
# R&D 2026-12 TTC Frontier Primitives (T1–T4)
# ===========================================================================

class DMTDStagnationGuard:
    """D-MTD Anti-Livelock & Wall-Deadline Circuit-Breaker (arXiv:2612.09306).

    Prevents delegation/verification livelock and hard client TimeoutError empty outputs:
    - Tracks best verified partial candidate and test-pass progress across rounds.
    - Signals `"rotate"` on 1st stagnant round (strategy/family rotation).
    - Signals `"commit"` on >=2 consecutive stagnant rounds OR when <15% wall budget remains,
      guaranteeing a clean partial/best commit rather than an empty timeout crash.
    """

    def __init__(
        self,
        *,
        wall_deadline_sec: float = 540.0,
        max_stagnant_rounds: int = 2,
        reserve_frac: float = 0.15,
        enabled: bool = True,
    ) -> None:
        self.wall_deadline_sec = max(0.0, float(wall_deadline_sec))
        self.max_stagnant_rounds = max(1, int(max_stagnant_rounds))
        self.reserve_frac = min(0.45, max(0.02, float(reserve_frac)))
        self.enabled = bool(enabled)
        self.started_at = time.monotonic()
        self.best_score: tuple = ()
        self.best_candidate: str = ""
        self.stagnant_rounds: int = 0
        self.rotations: int = 0
        self.last_diff_sig: str = ""

    def elapsed_sec(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    def remaining_sec(self) -> float:
        if self.wall_deadline_sec <= 0:
            return float("inf")
        return max(0.0, self.wall_deadline_sec - self.elapsed_sec())

    def remaining_frac(self) -> float:
        if self.wall_deadline_sec <= 0:
            return 1.0
        return max(0.0, self.remaining_sec() / self.wall_deadline_sec)

    def in_reserve_window(self) -> bool:
        if not self.enabled or self.wall_deadline_sec <= 0:
            return False
        return self.remaining_frac() <= self.reserve_frac

    def record_round(
        self,
        score_key: tuple | int | float,
        candidate: str,
        *,
        diff_sig: str = "",
    ) -> str:
        """Record round progress and return `'continue'`, `'rotate'`, or `'commit'`."""
        norm_key = score_key if isinstance(score_key, tuple) else (score_key,)
        if candidate and (not self.best_candidate or norm_key > self.best_score):
            self.best_score = norm_key
            self.best_candidate = candidate
            self.stagnant_rounds = 0
            self.last_diff_sig = diff_sig
            return "commit" if self.in_reserve_window() else "continue"

        if not self.enabled:
            return "continue"

        # No strict improvement in score_key (or identical diff_sig)
        self.stagnant_rounds += 1
        if self.in_reserve_window() or self.stagnant_rounds >= self.max_stagnant_rounds:
            return "commit"
        self.rotations += 1
        return "rotate"


_MULTIFILE_HDR_LINE_RE = re.compile(
    r"^\s*(?:#\s*===\s*FILE:\s*(?P<p1>.+?)\s*===|===\s*FILE:\s*(?P<p2>.+?)\s*===|"
    r"#\s*File:\s*(?P<p3>.+?)\s*|###\s*(?P<p4>[A-Za-z0-9_./-]+\.[A-Za-z0-9_]+)\s*)$"
)


def reconcile_multifile_patch_headers(prompt: str, patch_text: str) -> tuple[str, bool]:
    """State-vs-Source Output Contract Guard (arXiv:2612.11030 + 2612.04609) for multi-file patches.

    When `<problem>` explicitly specifies bare `FILE: <filename>` headers (without `# === FILE:`),
    normalizes `# === FILE: path ===` / `=== FILE: path ===` / `# File: path` headers to `FILE: path`
    while leaving all `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` blocks untouched.
    """
    if not prompt or not patch_text:
        return patch_text, False
    # Only convert when prompt explicitly specifies bare `FILE:` and does NOT ask for `# === FILE:`
    asks_comment_triple = "# === FILE:" in prompt or "=== FILE:" in prompt
    asks_bare_file = bool(
        re.search(r"`FILE:\s*<|FILE:\s*<[a-zA-Z0-9_.-]+>|^\s*FILE:\s*[A-Za-z0-9_./-]+\.[a-zA-Z0-9]+", prompt, re.M)
    )
    if not asks_bare_file or asks_comment_triple:
        return patch_text, False

    changed = False
    out_lines: list[str] = []
    in_block = False
    for line in patch_text.splitlines():
        st = line.strip()
        if st.startswith("<<<<<<< SEARCH"):
            in_block = True
            out_lines.append(line)
            continue
        if st.startswith(">>>>>>> REPLACE"):
            in_block = False
            out_lines.append(line)
            continue
        if not in_block:
            m = _MULTIFILE_HDR_LINE_RE.match(line)
            if m:
                path_s = (m.group("p1") or m.group("p2") or m.group("p3") or m.group("p4") or "").strip().strip("`")
                if path_s:
                    out_lines.append(f"FILE: {path_s}")
                    changed = True
                    continue
        out_lines.append(line)
    return ("\n".join(out_lines) + ("\n" if patch_text.endswith("\n") else ""), changed)


def f2r_should_stop(
    cluster_counts: dict[str, int],
    *,
    m_repeat: int = 2,
    require_cross_family: bool = False,
    cluster_families: dict[str, set[str]] | None = None,
    blocked_keys: set[str] | None = None,
) -> tuple[bool, str | None]:
    """First-to-Repeat Sampling (F2R, arXiv:2612.08857): stop the instant a valid cluster hits m_repeat."""
    if not cluster_counts or m_repeat <= 0:
        return False, None
    blocked = blocked_keys or set()
    best_key: str | None = None
    best_cnt = 0
    for key, cnt in cluster_counts.items():
        if not key or key in blocked or _is_suspicious_empty_zero_json(key):
            continue
        if cnt < m_repeat:
            continue
        if require_cross_family and cluster_families is not None:
            if len(cluster_families.get(key, set())) < 2:
                continue
        if cnt > best_cnt:
            best_cnt = cnt
            best_key = key
    return (best_key is not None), best_key


def marginal_gain_should_continue(
    sample_count: int,
    vote_margin: int,
    latest_agrees_with_leader: bool,
    mean_tokens_per_sample: float,
    *,
    min_gain_per_ktok: float = 0.035,
) -> tuple[bool, float]:
    """3-Feature Marginal-Gain Budgeted Self-Consistency Gate (arXiv:2612.10487).

    Strictly uses ONLY the 3 paper-validated features (sample_count, vote_margin,
    latest_agrees_with_leader) divided by running token-cost forecast to avoid the
    10-feature overfitting penalty demonstrated on 20/24 transfer targets.
    """
    n = max(1, int(sample_count))
    margin = max(0, int(vote_margin))
    # One-step leader-flip probability * conditional accuracy benefit
    base_flip = 0.14 if latest_agrees_with_leader else 0.35
    p_flip = base_flip * math.exp(-0.65 * margin) / math.sqrt(n)
    cond_benefit = 0.55 if margin <= 1 else (0.30 if margin == 2 else 0.12)
    expected_gain = p_flip * cond_benefit
    ktok_cost = max(0.25, float(mean_tokens_per_sample or 512.0) / 1000.0)
    mg_per_ktok = expected_gain / ktok_cost
    return (mg_per_ktok >= float(min_gain_per_ktok)), round(mg_per_ktok, 6)


class HedgeCounterexampleBank:
    """Cumulative Counterexample Regression Bank (Hedge, arXiv:2612.10817).

    Stores every discovered counterexample (public I/O, brute-oracle pairs, coverage-fuzz tests,
    DiffProbe inputs) and verifies every candidate repair against ALL stored counterexamples
    so fixing CE #k can never silently regress CE #1..k-1.
    """

    def __init__(self) -> None:
        self.stdio_pairs: list[tuple[str, str]] = []  # (stdin, expected_stdout)
        self.assert_suites: list[str] = []
        self._seen_stdio: set[tuple[str, str]] = set()
        self._seen_suites: set[str] = set()

    def add_stdio_ce(self, inp: str, expected: str) -> None:
        key = (inp, expected)
        if key not in self._seen_stdio:
            self._seen_stdio.add(key)
            self.stdio_pairs.append(key)

    def add_suite_ce(self, suite: str) -> None:
        s = (suite or "").strip()
        if s and s not in self._seen_suites:
            self._seen_suites.add(s)
            self.assert_suites.append(s)

    def count(self) -> int:
        return len(self.stdio_pairs) + len(self.assert_suites)

    def verify_sync(self, candidate_src: str, *, timeout: int = 4) -> tuple[int, int, list[str]]:
        """Execute `candidate_src` against ALL stored counterexamples; return (passed, total, fail_notes)."""
        passed = 0
        total = 0
        fails: list[str] = []
        for idx, (inp, exp) in enumerate(self.stdio_pairs):
            total += 1
            proc = apex_sandbox.execute(candidate_src, node=None, timeout=timeout, input_text=inp)
            got_l = [ln.rstrip() for ln in (proc.stdout or "").strip().splitlines()]
            exp_l = [ln.rstrip() for ln in exp.strip().splitlines()]
            if proc.returncode == 0 and got_l == exp_l:
                passed += 1
            else:
                fails.append(f"CE-stdio#{idx + 1}: expected={exp.strip()[:80]!r}, got={(proc.stdout or '').strip()[:80]!r}")
        for idx, suite in enumerate(self.assert_suites):
            total += 1
            src_full = candidate_src + "\n\n" + suite + "\nprint('APEX_CE_OK')\n"
            if "from __future__ import annotations" not in candidate_src:
                src_full = "from __future__ import annotations\n" + src_full
            proc = apex_sandbox.execute(src_full, node=None, timeout=timeout)
            if proc.returncode == 0 and (proc.stdout or "").rstrip().endswith("APEX_CE_OK"):
                passed += 1
            else:
                fails.append(f"CE-suite#{idx + 1}: {(proc.stderr or 'failed').strip().splitlines()[-1][:100]}")
        return passed, total, fails


class FolioBranchLedger:
    """Defeasible Nogoods & Shared Lemmas Ledger (Folio, arXiv:2612.10848).

    - Fallible LLM verifier rejections become *defeasible* nogoods (frozen, retractable on audit).
    - Verified passing checks become shared *lemmas* reused across cross-family lanes.
    - Two-watched-term indexing avoids O(N*M) entailment checks.
    """

    def __init__(self) -> None:
        self.lemmas: list[tuple[str, str]] = []  # (tag, summary)
        self.nogoods: dict[str, dict] = {}  # ng_id -> {sig, watched, frozen_branches, retracted}
        self._watch_index: dict[str, set[str]] = {}

    def add_lemma(self, tag: str, summary: str) -> None:
        s = summary.strip()[:160]
        if s and all(ex != s for _, ex in self.lemmas) and len(self.lemmas) < 8:
            self.lemmas.append((tag, s))

    def add_nogood(self, ng_id: str, error_sig: str, watched_terms: list[str], branch_id: str = "") -> None:
        terms = [t.lower().strip() for t in watched_terms if t and t.strip()][:2]
        entry = self.nogoods.setdefault(
            ng_id,
            {"sig": error_sig[:180], "watched": terms, "frozen_branches": set(), "retracted": False},
        )
        if branch_id:
            entry["frozen_branches"].add(branch_id)
        for wt in terms:
            self._watch_index.setdefault(wt, set()).add(ng_id)

    def retract_nogood(self, ng_id: str) -> list[str]:
        entry = self.nogoods.get(ng_id)
        if not entry or entry["retracted"]:
            return []
        entry["retracted"] = True
        return sorted(entry["frozen_branches"])

    def matching_active_nogoods(self, text: str) -> list[str]:
        low = (text or "").lower()
        hits: list[str] = []
        checked: set[str] = set()
        for wt, ng_ids in self._watch_index.items():
            if wt in low:
                for ng_id in ng_ids:
                    if ng_id in checked:
                        continue
                    checked.add(ng_id)
                    entry = self.nogoods[ng_id]
                    if entry["retracted"]:
                        continue
                    if all(w in low for w in entry["watched"]):
                        hits.append(ng_id)
        return hits

    def render_lemmas(self, max_items: int = 4) -> str:
        if not self.lemmas:
            return ""
        lines = [f"- [{tag}] {txt}" for tag, txt in self.lemmas[:max_items]]
        return "Verified shared lemmas:\n" + "\n".join(lines)


def build_sparse_ring_blackboards(
    observations: list[str],
    n_lanes: int,
    *,
    k_neighbors: int = 2,
    max_islands: int = 3,
    max_chars: int = 900,
) -> list[str]:
    """Sparse Ring-Island Visibility for Multi-Lane Swarms (arXiv:2612.10221).

    Replaces global full-visibility blackboard broadcast (which causes 2x faster premature herding
    and local-grader overfitting spread) with sparse k-neighbor island views capped to <=max_islands
    distinct prefix strings so Radix/Splash KV caches stay warm while keeping lineages diverse.
    """
    if n_lanes <= 0:
        return []
    clean_obs = [o.strip() for o in observations if isinstance(o, str) and o.strip()]
    if not clean_obs:
        return ["" for _ in range(n_lanes)]
    n_islands = max(1, min(int(max_islands), n_lanes))
    if n_islands == 1 or len(clean_obs) <= 1:
        body = "\n".join(f"- {o}" for o in clean_obs[:4])
        txt = (
            "<blackboard>\n[Sparse Island 0]\n"
            "Stage A execution facts (verify against <problem>; do not copy blindly):\n"
            f"{body}\n</blackboard>"
        )[:max_chars]
        # Keep last lane clean-room when >=3 lanes
        return [txt if i < max(1, n_lanes - (1 if n_lanes >= 3 else 0)) else "" for i in range(n_lanes)]

    # Build sparse ring views: each non-clean island sees k_neighbors observations rotated on the ring
    k_eff = max(1, min(int(k_neighbors), len(clean_obs)))
    island_texts: list[str] = []
    # Reserve last island slot for clean-room diversity when n_islands >= 3
    n_informed_islands = n_islands - 1 if n_islands >= 3 else n_islands
    for isl in range(n_informed_islands):
        subset = [clean_obs[(isl + j) % len(clean_obs)] for j in range(k_eff)]
        body = "\n".join(f"- {o}" for o in subset)
        txt = (
            f"<blackboard>\n[Sparse Island {isl}]\n"
            "Stage A sparse-neighborhood execution facts (verify independently against <problem>):\n"
            f"{body}\n</blackboard>"
        )
        if len(txt) > max_chars:
            txt = txt[: max_chars - 14].rsplit("\n", 1)[0] + "\n</blackboard>"
        island_texts.append(txt)
    if n_islands >= 3:
        island_texts.append("")  # Clean-room orthogonal lineage island

    return [island_texts[i % len(island_texts)] for i in range(n_lanes)]


# T4B: JudgeFolio-1 Calibrated Triad Weights (arXiv:2612.10937)
# Calibrated via LOO-CV on ApexSwarm/benchmarks/bench_results.json (6-pillar Triad: +2.74 pp LOO-CV,
# Sharpe 2.426 -> 3.184; v5.1-Hardcore 10-task LOO-CV: +9.98 pp; discrete Triad: +2.28 to +3.00 pp).
# Normalized around mean 1.0 across the 3 Triad families so single/unknown models default to 1.0.
JUDGEFOLIO1_TRIAD_SHARES: dict[str, float] = {
    "inkling": 0.468,
    "qwen4": 0.418,
    "qwen3.8": 0.114,
}


def compute_judgefolio1_weights(
    returns_matrix: list[list[float]],
    *,
    prior_strength: float = 0.5,
) -> list[float]:
    """Closed-form JudgeFolio-1 portfolio weights (arXiv:2612.10937) from per-item excess returns."""
    if not returns_matrix or not returns_matrix[0]:
        return []
    n_items = len(returns_matrix)
    n_judges = len(returns_matrix[0])
    means = [sum(row[j] for row in returns_matrix) / n_items for j in range(n_judges)]
    row_maj = [sum(row) / n_judges for row in returns_matrix]
    excess_over_maj = [
        sum(returns_matrix[i][j] - row_maj[i] for i in range(n_items)) / n_items
        for j in range(n_judges)
    ]
    raw = [max(1e-4, means[j] + float(prior_strength) * excess_over_maj[j]) for j in range(n_judges)]
    total = sum(raw)
    return [round(v / total, 6) for v in raw]


def judgefolio_family_weight(model_name: str | None) -> float:
    """Return calibrated JudgeFolio-1 vote multiplier for a Triad model family (mean=1.0)."""
    low = str(model_name or "").lower()
    if "inkling" in low:
        return round(JUDGEFOLIO1_TRIAD_SHARES["inkling"] * 3.0, 4)  # 1.404
    if "qwen4" in low or "qwen-4" in low:
        return round(JUDGEFOLIO1_TRIAD_SHARES["qwen4"] * 3.0, 4)    # 1.254
    if "qwen3.8" in low or "qwen-3.8" in low or "27b" in low:
        return round(JUDGEFOLIO1_TRIAD_SHARES["qwen3.8"] * 3.0, 4)  # 0.342
    return 1.0


def _is_blind_unknown_dynamics_prompt(prompt: str) -> bool:
    try:
        from inkling_lab import sim_verify as _sv_bd
        return bool(_sv_bd.is_blind_unknown_dynamics(prompt))
    except Exception:
        return False


_CLEAN_DIRECT_STDLIB_SYS = (
    "Return ONLY a single standalone Python 3 solution using pure stdlib only "
    "(never import time, os, sys, numpy, or __future__)."
)


def resolve_cheap_orthogonal_ddw_lanes(
    *,
    archetype_value: str,
    primary_model: str,
    specialist_model: str | None,
    fast_model: str | None,
    has_parallel_specialist: bool,
    wave1_orth_model_env: str | None = None,
    enabled_env: str = "1",
) -> dict:
    """Compute ultra-cheap conditional orthogonal Wave-1 lanes for blind-oracle Hardcore archetypes.

    Zero overhead on general coding/chat/tool prompts (`archetype_value == 'general'`).
    Uses clean `direct=True` low-temperature framing (proven 9.02/10 on HC1, 7.62 on HC5, 9.76 on HC2, 9.10 on HC7):
      - `closed_loop_controller` / `stateful_simulation`:
          3x parallel `beam-1-0-501b` medium ($0.0075 total, eliminates bimodal variance) +
          1x `deepseek-v4-1-flash` medium ($0.006, HC2 9.76) +
          1x `glm-5-3-flash-2` low ($0.002)
      - `distributed_protocol`:
          1x `beam-1-0-501b` medium + 2x parallel `glm-5-3-flash-2` low ($0.006 total, HC7 8.16-9.10) +
          1x fast `deepseek-v4-1-flash` low (zero stalls!)
    Total extra cost: ~$0.015-$0.02/task (15x-35x cheaper than Kimi K3!).
    """
    if str(enabled_env or "1").strip().lower() in ("0", "false", "no", "off"):
        return {"active": False, "specialist_effort": None, "specialist_samples": 1, "extra_lanes": []}
    arch_low = str(archetype_value or "general").strip().lower()
    if arch_low == "general":
        return {"active": False, "specialist_effort": None, "specialist_samples": 1, "extra_lanes": []}

    pm = str(primary_model or "").lower()
    sm = str(specialist_model or "").lower()
    fm = str(fast_model or "").lower()
    is_cloud = any(h in (pm + " " + sm + " " + fm) for h in ("muse", "beam-", "deepseek-v4", "glm-5-3"))
    if not (is_cloud and has_parallel_specialist):
        return {"active": False, "specialist_effort": None, "specialist_samples": 1, "extra_lanes": []}

    extra_lanes: list[dict] = []
    spec_eff = "medium" if "beam-" in sm else None
    is_dist_proto = arch_low == "distributed_protocol"
    spec_samples = 1 if is_dist_proto else (3 if "beam-" in sm else 1)

    # Lane A: DeepSeek-v4.1-Flash low on blind dynamics (15-30s, $0.0015, zero 200s stalls); omitted on BFT where GLM-5.3-Flash-2 dominates
    if "deepseek-v4-1-flash" in fm and not is_dist_proto:
        extra_lanes.append(
            {
                "role": "cheap_orthogonal_ds41_fast",
                "model": fast_model,
                "effort": "low",
                "max_tokens": 16384,
                "use_fast": True,
                "direct": True,
                "system_override": _CLEAN_DIRECT_STDLIB_SYS,
                "extra_req": {"x_apex_direct_primary": True, "temperature": 0.2},
                "prompt": "",
            }
        )

    # Lane B: GLM-5.3-Flash-2 orthogonal wildcard (2x parallel on distributed_protocol -> HC7 8.16-9.10!)
    w1_env = str(wave1_orth_model_env).strip() if wave1_orth_model_env is not None else "glm-5-3-flash-2"
    if w1_env and w1_env.lower() not in ("0", "false", "no", "off", "none"):
        _glm_temps = (0.2, 0.3) if is_dist_proto else (0.22,)
        for _gi, _gt in enumerate(_glm_temps):
            extra_lanes.append(
                {
                    "role": f"cheap_orthogonal_glm53_flash_{_gi}",
                    "model": w1_env,
                    "effort": "low",
                    "max_tokens": 16384,
                    "use_fast": False,
                    "direct": True,
                    "system_override": _CLEAN_DIRECT_STDLIB_SYS,
                    "extra_req": {"x_apex_direct_primary": True, "temperature": _gt},
                    "prompt": "",
                }
            )

    return {
        "active": True,
        "specialist_effort": spec_eff,
        "specialist_samples": spec_samples,
        "extra_lanes": extra_lanes,
    }


def resolve_orthogonal_rescue_route(
    *,
    round_idx: int,
    rep_prompt: str,
    rescue_used: int,
    rescue_model: str,
    rescue_url: str = "",
    fallback_endpoint: str = "",
    max_tokens: int = 16384,
    timeout_s: float = 165.0,
) -> dict | None:
    """Return bounded 1-call orthogonal reasoning route on Round 2+ mechanism pivot, or None."""
    model = str(rescue_model or "").strip()
    is_pivot = round_idx >= 2 or "STRUCTURAL MECHANISM PIVOT" in str(rep_prompt or "")
    if not (is_pivot and model and rescue_used == 0):
        return None
    ml = model.lower()
    is_kimi = "kimi" in ml
    needs_direct_primary = any(h in ml for h in ("kimi", "glm-5-3", "beam-", "deepseek-v4", "inkling-small"))
    return {
        "model_override": model,
        "endpoint_override": str(rescue_url or "").strip() or str(fallback_endpoint or "").strip(),
        "max_tokens": int(max_tokens),
        "timeout_s": float(timeout_s),
        "effort": "high" if is_kimi else "medium",
        "extra_req": {"x_apex_direct_primary": True} if needs_direct_primary else None,
    }


class Swarm:
    def __init__(
        self,
        session,
        endpoint,
        model,
        problem,
        lanes,
        on_progress=None,
        max_tokens_cap: int | None = None,
        fast_endpoint: str | None = None,
        fast_model: str | None = None,
        strict_fast_hit: bool = False,
        fast_cascade_exit: bool = False,
        fast_transcribe_endpoint: str | None = None,
        fast_transcribe_model: str | None = None,
        enable_inline_code_tir: bool = True,
        enable_brute_fuzz: bool = True,
        skip_stage_a: bool = False,
        specialist_endpoint: str | None = None,
        specialist_model: str | None = None,
        parallel_specialist: bool | None = None,
        accent_endpoint: str | None = None,
        accent_model: str | None = None,
    ):
        self.session, self.endpoint, self.model = session, endpoint, model
        self.fast_endpoint = fast_endpoint.rstrip("/") if fast_endpoint else None
        self.fast_model = fast_model or None
        self.fast_transcribe_endpoint = fast_transcribe_endpoint.rstrip("/") if fast_transcribe_endpoint else self.fast_endpoint
        self.fast_transcribe_model = fast_transcribe_model or self.fast_model
        self.specialist_endpoint = specialist_endpoint.rstrip("/") if specialist_endpoint else None
        self.specialist_model = specialist_model or None
        self._specialist_lock = asyncio.Lock()
        self.accent_endpoint = accent_endpoint.rstrip("/") if accent_endpoint else None
        self.accent_model = accent_model or None
        self._accent_lock = asyncio.Lock()
        self.parallel_specialist = (
            bool(parallel_specialist)
            if parallel_specialist is not None
            else (os.environ.get("APEX_PARALLEL_SPECIALIST", "").strip().lower() in ("1", "true", "yes"))
        )
        self.exclusive_swap = bool(
            _metal_swap is not None
            and _metal_swap.is_exclusive_swap_enabled()
            and self.specialist_endpoint
            and self.specialist_model
        )
        if self.exclusive_swap:
            self.parallel_specialist = False
        self.eco_4slot_cascade = _env_flag("APEX_ECO48_CASCADE", False) or self.exclusive_swap
        self.strict_fast_hit = bool(strict_fast_hit)
        self.fast_cascade_exit = bool(fast_cascade_exit)
        self.enable_inline_code_tir = bool(enable_inline_code_tir)
        self.enable_brute_fuzz = bool(enable_brute_fuzz)
        self.skip_stage_a = bool(skip_stage_a)
        self.p, self.lanes = problem, lanes
        self.on_progress = on_progress
        self.max_tokens_cap = max_tokens_cap
        self.v4_enabled = os.environ.get("APEX_V4_ENABLED", "").strip().lower() in ("1", "true", "yes")
        self.test_synth_model = os.environ.get("APEX_TEST_SYNTH_MODEL", "").strip() or None
        self.arbiter_model = os.environ.get("APEX_ARBITER_MODEL", "").strip() or None
        self.frontier_salvage = _env_flag("APEX_FRONTIER_SALVAGE", True)
        self.warm_prefix_enabled = self.frontier_salvage and _env_flag("APEX_WARM_PREFIX", True)
        self.adaptive_consensus = _env_flag("APEX_ADAPTIVE_CONSENSUS", True)
        self.fast_pair_enabled = self.adaptive_consensus and _env_flag("APEX_FAST_PAIR", True)
        self.zero_grace_quorum = self.adaptive_consensus and _env_flag("APEX_ZERO_GRACE_QUORUM", True)
        self.v4v_guard_enabled = _env_flag("APEX_V4V_GUARD", True)
        self.logprobs_conf_enabled = _env_flag("APEX_LOGPROBS_CONF", True)
        self.ast_hygiene_enabled = _env_flag("APEX_AST_HYGIENE", True)
        self.dmtd_enabled = _env_flag("APEX_DMTD_GUARD", True)
        try:
            self.wall_deadline_sec = float(os.environ.get("APEX_SWARM_WALL_DEADLINE_SEC", "410") or 0)
        except ValueError:
            self.wall_deadline_sec = 540.0
        self.dmtd = DMTDStagnationGuard(
            wall_deadline_sec=self.wall_deadline_sec,
            enabled=self.dmtd_enabled,
        )
        self.f2r_enabled = _env_flag("APEX_F2R_STOP", True)
        self.marginal_gain_enabled = _env_flag("APEX_MARGINAL_GAIN_GATE", True)
        self.cov_fuzz_enabled = _env_flag("APEX_COV_FUZZ", True)
        self.sparse_ring_bb_enabled = _env_flag("APEX_SPARSE_RING_BB", True)
        self.judgefolio_enabled = _env_flag("APEX_JUDGEFOLIO_WEIGHTS", True)
        self.folio = FolioBranchLedger()
        self.ce_bank = HedgeCounterexampleBank()
        self.photon_perturb_mode = os.environ.get("APEX_PHOTON_PERTURB", "auto").strip().lower()
        self._photon_variants_cache: dict[tuple[int, str], list] = {}
        self.photon_codet_mode = os.environ.get("APEX_PHOTON_CODET", "0").strip().lower()
        self.photon_codet_enabled = self.photon_codet_mode in ("1", "true", "yes", "on", "auto_long")
        self.photon_codet_dir = os.environ.get("APEX_PHOTON_CODET_DIR", "").strip() or None
        self.photon_codet_lanes = max(1, min(16, int(os.environ.get("APEX_PHOTON_CODET_LANES", "16") or 16)))
        self.photon_codet_max_tokens = max(16, min(256, int(os.environ.get("APEX_PHOTON_CODET_MAX_TOKENS", "48") or 48)))
        self.photon_codet_temperature = float(os.environ.get("APEX_PHOTON_CODET_TEMPERATURE", "0.45") or 0.45)
        self.photon_codet_max_suites = max(1, min(16, int(os.environ.get("APEX_PHOTON_CODET_MAX_SUITES", "6") or 6)))
        self._caps_cache: dict[tuple[str, str], dict] = _CAPS_CACHE
        self._warmed_prefixes: set[tuple[str, str, int]] = set()
        self._loop_guard_rejected: set[str] = _LOOP_GUARD_REJECTED
        self._logprobs_rejected: set[str] = _LOGPROBS_REJECTED
        self._cortheon_flag_rejected: set[str] = _CORTHEON_FLAG_REJECTED
        self.trace = []
        self.matrix = []
        self.blackboards = []
        self.node = resolve_node_bin()

    def _ask_accepts_prompt_override(self) -> bool:
        fn = getattr(self.ask, "__func__", self.ask)
        if fn is Swarm.ask:
            return True
        try:
            import inspect
            sig = inspect.signature(self.ask)
            return "prompt_override" in sig.parameters or any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
            )
        except Exception:
            return False

    _ZONE4_DIVERSITY_FRAMES: tuple[str, ...] = (
        "Diversity lens: derive from first principles and verify boundary/edge cases independently.",
        "Diversity lens: stress-test invariants and counterexamples before finalizing the solution.",
        "Diversity lens: decompose sub-problems cleanly and cross-check every intermediate result.",
        "Diversity lens: prefer minimal, exact logic and double-check all constraints and types.",
        "Diversity lens: examine alternative formulations and confirm exact equivalence with the spec.",
        "Diversity lens: check failure modes, corner inputs, and off-by-one risks systematically.",
        "Diversity lens: prioritize clarity, precision, and strict adherence to every output requirement.",
    )

    def _photon_zone4_suffix(self, lane_idx: int, total_lanes: int) -> str:
        """Cache-safe Zone-4 diversity lens for long prompts (>= 1200 chars) to preserve 99% prefix KV cache."""
        mode = self.photon_perturb_mode
        if not mode or mode in ("0", "false", "no", "off") or lane_idx <= 0:
            return ""
        cache_safe = os.environ.get("APEX_PHOTON_PERTURB_CACHE_SAFE", "1").strip().lower() not in ("0", "false", "no")
        if not cache_safe or len(self.p.prompt) < 1200:
            return ""
        n_eff = max(2, int(total_lanes))
        if mode == "auto" and n_eff < 4:
            return ""
        frame = self._ZONE4_DIVERSITY_FRAMES[(lane_idx - 1) % len(self._ZONE4_DIVERSITY_FRAMES)]
        self.trace.append(
            dict(
                stage="photon_perturb",
                lane=lane_idx,
                strategy="zone4_cache_safe",
                protected_ok=True,
            )
        )
        return "\n" + frame

    def _photon_variant_prompt(self, lane_idx: int, total_lanes: int) -> str | None:
        """Return a PHOTON Table-5 perturbed prompt for lane >= 1 when APEX_PHOTON_PERTURB is enabled.

        For long prompts (>= 1200 chars) under cache-safe mode (default ON), returns None so the shared
        <problem> prefix remains 100% byte-identical for upstream/local prefix KV caching (83%-99.5% hit)
        and diversity is injected in Zone 4 via `_photon_zone4_suffix()` instead.
        """
        mode = self.photon_perturb_mode
        if not mode or mode in ("0", "false", "no", "off"):
            return None
        if not self._ask_accepts_prompt_override():
            return None
        if lane_idx <= 0 or _photon_build_perturbed_variants_with_meta is None:
            return None
        if len(self.p.prompt) >= 40000:
            return None
        cache_safe = os.environ.get("APEX_PHOTON_PERTURB_CACHE_SAFE", "1").strip().lower() not in ("0", "false", "no")
        if cache_safe and len(self.p.prompt) >= 1200:
            return None
        n_eff = max(2, int(total_lanes))
        if mode == "auto":
            if n_eff < 4:
                return None
            strat = "mixed"
        elif mode in ("1", "true", "yes", "on", "mixed"):
            strat = "mixed"
        elif mode in ("span_insert", "token_insert", "paraphrase", "framing"):
            strat = mode
        else:
            return None
        need = max(n_eff, lane_idx + 1)
        key = (need, strat)
        variants = self._photon_variants_cache.get(key)
        if variants is None:
            variants = _photon_build_perturbed_variants_with_meta(
                self.p.prompt,
                n=need,
                strategy=strat,
                seed=42,
            )
            self._photon_variants_cache[key] = variants
        if lane_idx < len(variants):
            v = variants[lane_idx]
            self.trace.append(
                dict(
                    stage="photon_perturb",
                    lane=lane_idx,
                    strategy=v.strategy,
                    protected_ok=v.protected_spans_preserved,
                )
            )
            return v.prompt
        return None

    async def _maybe_photon_codet_suites(
        self,
        candidates: list[str],
        existing_suites: list[str] | None = None,
    ) -> list[str]:
        """Synthesize cross-family Python CodeT suites via PHOTON-Uptrain v2 (N=8..16 lanes) when APEX_PHOTON_CODET=1."""
        if not self.photon_codet_enabled or not candidates:
            return []
        if self.photon_codet_mode == "auto_long":
            approx_chars = len(getattr(self.p, "prompt", "") or "") + len(candidates[0])
            if self.lanes < 8 or approx_chars < 1800:
                return []

        func_name: str | None = None
        ref_idx = 0
        for i, cand in enumerate(candidates):
            fn = _extract_primary_python_func(cand)
            if fn:
                func_name = fn
                ref_idx = i
                break
        if not func_name:
            self.trace.append(dict(stage="photon_codet_skip", reason="no_top_level_function"))
            return []

        ref_code = candidates[ref_idx]
        alt_cands = [c for j, c in enumerate(candidates) if j != ref_idx and c != ref_code][:4]

        try:
            pool = await asyncio.to_thread(_get_photon_codet_pool, self.photon_codet_dir)
            if pool is None:
                self.trace.append(dict(stage="photon_codet_skip", reason="checkpoint_not_found"))
                return []

            from experimental.photon_uptrain.codet_pool import CodeTTask

            task = CodeTTask(
                name=f"swarm_{func_name}",
                func_name=func_name,
                reference_code=ref_code,
                buggy_variants=alt_cands,
            )
            n_lanes = self.photon_codet_lanes
            await self._progress(
                f"[ApexSwarm · PHOTON-CodeT] Sweeping {n_lanes}L RecGen B=4 suites for `{func_name}`...\n"
            )
            report = await asyncio.to_thread(
                pool.generate_and_verify,
                task,
                n_lanes=n_lanes,
                max_new_tokens=self.photon_codet_max_tokens,
                temperature=self.photon_codet_temperature,
            )
        except Exception as exc:
            self.trace.append(dict(stage="photon_codet_error", error=f"{type(exc).__name__}: {exc}"[:200]))
            return []

        existing_norm = {s.strip() for s in (existing_suites or []) if s and s.strip()}
        ranked = sorted(
            (
                r
                for r in report.candidates
                if r.ast_valid and r.has_assertion and (r.extracted_code or "").strip()
            ),
            key=lambda r: (
                int(getattr(r, "killed_mutants", 0) or 0) > 0,
                int(getattr(r, "killed_mutants", 0) or 0),
                bool(r.sandbox_passed),
                len(getattr(r, "unique_assertions", []) or []),
            ),
            reverse=True,
        )
        added: list[str] = []
        seen_local: set[str] = set()
        for cand_res in ranked:
            snippet = _normalize_photon_codet_suite(cand_res.extracted_code)
            if not snippet or snippet in existing_norm or snippet in seen_local:
                continue
            seen_local.add(snippet)
            added.append(snippet)
            if len(added) >= self.photon_codet_max_suites:
                break

        rstats = getattr(report, "recgen_stats", {}) or {}
        self.trace.append(
            dict(
                stage="photon_codet",
                func_name=func_name,
                n_lanes=int(getattr(report, "n_lanes", n_lanes)),
                ast_valid=int(getattr(report, "ast_valid_count", 0)),
                sandbox_passed=int(getattr(report, "passing_count", 0)),
                mutants_killed=int(getattr(report, "mutants_killed", 0)),
                mutants_total=int(getattr(report, "mutants_total", len(alt_cands))),
                added_suites=len(added),
                kv_cache_active_mb=rstats.get("kv_cache_active_mb"),
                agg_tok_per_sec=rstats.get("agg_tok_per_sec"),
                wall_seconds=rstats.get("wall_seconds"),
            )
        )
        return added

    def _specialist_effort(self, aggressive: bool = False) -> str:
        sm = str(self.specialist_model or "").lower()
        if "qwen" in sm:
            return "none"
        if "muse" in sm:
            return "low"
        if "beam" in sm:
            return "low" if aggressive else "medium"
        if "deepseek-v4-1-flash" in sm:
            return "none"
        if aggressive and "deepseek" in sm:
            return "low"
        return "medium"

    async def _progress(self, text: str):
        if self.on_progress is not None:
            res = self.on_progress(text)
            if asyncio.iscoroutine(res):
                await res

    async def _probe_caps(self, endpoint: str | None, model: str | None = None) -> dict:
        """Probe /v1/models once per (endpoint, model) for loop_guard, prompt_cache, thinking_budget, logprobs & context_length."""
        ep = (endpoint or "").rstrip("/")
        if not self.frontier_salvage or self.session is None or not ep:
            return {}
        get_fn = getattr(self.session, "get", None)
        if not callable(get_fn):
            return {}
        mdl = str(model or "")
        key = (ep, mdl)
        cached = self._caps_cache.get(key)
        if cached is not None:
            return cached
        loop_id = id(asyncio.get_running_loop())
        if len(_CAPS_LOCKS) > 128:
            _CAPS_LOCKS.clear()
        lock = _CAPS_LOCKS.setdefault((loop_id, ep, mdl), asyncio.Lock())
        async with lock:
            cached = self._caps_cache.get(key)
            if cached is not None:
                return cached
            caps_out: dict = {}
            try:
                try:
                    ctx_mgr = get_fn(ep + "/v1/models", timeout=aiohttp.ClientTimeout(total=3.0))
                except TypeError:
                    ctx_mgr = get_fn(ep + "/v1/models")
                async with ctx_mgr as resp:
                    if getattr(resp, "status", 0) == 200:
                        data_obj = await resp.json()
                        items = data_obj.get("data", []) if isinstance(data_obj, dict) else []
                        entry = None
                        if mdl and items:
                            for it in items:
                                if not isinstance(it, dict):
                                    continue
                                if it.get("id") == mdl:
                                    entry = it
                                    break
                                aliases = it.get("aliases")
                                if isinstance(aliases, (list, tuple)) and mdl in aliases:
                                    entry = it
                                    break
                                if it.get("alias") == mdl:
                                    entry = it
                                    break
                        if entry is None and items and isinstance(items[0], dict):
                            entry = items[0]
                        if isinstance(entry, dict):
                            caps_raw = entry.get("capabilities")
                            caps_dict = caps_raw if isinstance(caps_raw, dict) else {}
                            caps_list = (
                                {str(x).lower() for x in caps_raw if isinstance(x, str)}
                                if isinstance(caps_raw, list)
                                else set()
                            )
                            reasoning_raw = entry.get("reasoning")
                            reasoning_info = reasoning_raw if isinstance(reasoning_raw, dict) else {}
                            meta_raw = entry.get("meta")
                            meta = meta_raw if isinstance(meta_raw, dict) else {}
                            tf_keys = {"structures", "thinking_budget", "reasoning_optional", "thinking_switch", "loop_guard", "prompt_cache"}
                            is_tf = (entry.get("owned_by") == "tensorfold") or bool(caps_dict.keys() & tf_keys)
                            efforts_raw = reasoning_info.get("supported_efforts") or reasoning_info.get("efforts")
                            efforts = [str(e) for e in efforts_raw] if isinstance(efforts_raw, (list, tuple)) else []
                            ctx_len = int(
                                entry.get("context_length")
                                or entry.get("max_model_len")
                                or meta.get("n_ctx")
                                or 0
                            )
                            caps_out = {
                                "model_id": str(entry.get("id") or mdl),
                                "is_tensorfold": is_tf,
                                "loop_guard": bool(caps_dict.get("loop_guard", False)),
                                "prompt_cache": bool(caps_dict.get("prompt_cache", False)),
                                "thinking_budget": bool(caps_dict.get("thinking_budget", False)),
                                "thinking_switch": bool(caps_dict.get("thinking_switch", False)),
                                "reasoning_optional": bool(caps_dict.get("reasoning_optional", True)),
                                "logprobs": bool(caps_dict.get("logprobs", False)) or ("logprobs" in caps_list),
                                "logprobs_explicit": ("logprobs" in caps_dict) or ("logprobs" in caps_list),
                                "context_length": ctx_len,
                                "supported_efforts": efforts,
                            }
            except Exception:
                caps_out = {}
            self._caps_cache[key] = caps_out
            return caps_out

    async def warm_prefix(
        self,
        messages: list[dict] | None = None,
        *,
        endpoint: str | None = None,
        model: str | None = None,
    ) -> bool:
        """1-token KV prefix primer before multi-lane fan-outs (best-effort, deduped, >=256-char guard)."""
        if not self.warm_prefix_enabled or self.session is None:
            return False
        ep = (endpoint or self.endpoint or "").rstrip("/")
        mdl = model or self.model
        if not ep or not mdl or not callable(getattr(self.session, "post", None)):
            return False
        prefix_msgs = messages or [
            dict(role="system", content=SHARED_SYSTEM),
            dict(role="user", content="<problem>\n" + self.p.prompt + "\n</problem>\n"),
        ]
        total_chars = sum(len(str(m.get("content") or "")) for m in prefix_msgs)
        if total_chars < 256:
            return False
        sig = hash(tuple((str(m.get("role") or ""), str(m.get("content") or "")) for m in prefix_msgs))
        warm_key = (ep, str(mdl), sig)
        if warm_key in self._warmed_prefixes:
            return False
        self._warmed_prefixes.add(warm_key)
        caps = await self._probe_caps(ep, mdl)
        warm_req: dict = {
            "model": mdl,
            "messages": prefix_msgs,
            "max_tokens": 1,
            "temperature": 0.0,
        }
        mdl_low = str(mdl).lower()
        is_qwen_warm = "qwen" in mdl_low
        if caps.get("thinking_switch") or is_qwen_warm:
            warm_req["chat_template_kwargs"] = {"enable_thinking": False}
        if caps.get("thinking_budget"):
            warm_req["thinking_budget"] = 0
        efforts = caps.get("supported_efforts") or []
        if "none" in efforts:
            warm_req["reasoning_effort"] = "none"
        elif "minimal" in efforts:
            warm_req["reasoning_effort"] = "minimal"
        elif not is_qwen_warm and not caps.get("thinking_switch"):
            warm_req["reasoning_effort"] = "low" if "muse" in mdl_low else "minimal"
            warm_req["thinking_token_budget"] = 0
        if caps.get("is_tensorfold") and ep not in self._cortheon_flag_rejected:
            warm_req["cortheon"] = False
        t0_w = time.monotonic()
        try:
            async with self.session.post(ep + "/v1/chat/completions", json=warm_req) as resp:
                ok_w = getattr(resp, "status", 0) == 200
                if ok_w:
                    try:
                        await resp.json()
                    except Exception:
                        pass
                    self.trace.append(
                        dict(
                            stage="warm_prefix",
                            model=mdl,
                            chars=total_chars,
                            seconds=round(time.monotonic() - t0_w, 3),
                            finish="stop",
                        )
                    )
                    return True
        except Exception:
            pass
        return False

    async def ask(
        self,
        stage,
        operation,
        limit,
        budget=96,
        direct=False,
        effort=None,
        k_schedule=None,
        use_specialist: bool = False,
        use_accent: bool = False,
        model_override: str | None = None,
        endpoint_override: str | None = None,
        extra_req: dict | None = None,
        prompt_override: str | None = None,
        system_override: str | None = None,
    ):
        start = time.monotonic()
        effective_prompt = prompt_override if prompt_override is not None else self.p.prompt
        if direct:
            messages = [
                dict(role="system", content=system_override if system_override is not None else self.p.contract),
                dict(role="user", content=effective_prompt),
            ]
        else:
            # Keep a single constant system prompt + <problem> prefix so every wave shares ONE Zero-Copy Prefix KV!
            role_spec = STAGE_ROLES.get(stage, self.p.contract)
            messages = [
                dict(role="system", content=SHARED_SYSTEM),
                dict(
                    role="user",
                    content="<problem>\n"
                    + effective_prompt
                    + "\n</problem>\n\nRole:\n"
                    + role_spec
                    + "\n\nAssignment:\n"
                    + operation,
                ),
            ]
        # Note: on Splash 1.7.3 + Inkling-2-Mini, reasoning_effort="minimal" enforces a tight thinking budget
        # (5s for plan, 11-15s for blind_test with 0% truncation), whereas "none" falls back to unbounded thinking
        # on long prompts (causing judge/diff_referee/audit_test to truncate at 1024). Use "minimal" + temp=0.2!
        _no_think_stages: set[str] = set()
        _minimal_think_stages = {
            "plan",
            "judge",
            "blind_test",
            "diff_probe",
            "audit_test",
            "diff_referee",
            "discriminator",
            "fast_solver",
            "fast_program",
        }
        _sample_stages = {
            "fast_solver",
            "solver",
            "program",
            "fast_program",
            "direct_candidate",
            "audit_program",
            "independent",
            "spec_repair",
            "repair",
            "tir_repair",
            "fast_tir_repair",
            "inline_code_tir",
            "brute_fuzzer",
            "ce_repair",
            "exec_arbiter",
            "repair_clean_room",
            "patch",
        }
        _repair_stages = {"spec_repair", "repair", "ce_repair", "repair_clean_room"}
        if effort:
            eff = effort
        elif stage in _no_think_stages:
            eff = "none"
        elif stage in _minimal_think_stages or (stage in {"program", "direct_candidate"} and budget <= 640) or (stage == "audit_program" and budget <= 512):
            eff = "minimal"
        elif (
            stage in {"independent", "direct_high"}
            or (stage == "solver" and (budget >= 768 or self.skip_stage_a))
            or (stage in _repair_stages and budget >= 768)
            or (budget >= 1280 and self.lanes > 8)
        ):
            eff = "medium"
        else:
            eff = "low"
        ks = k_schedule if k_schedule is not None else (FAST_EXPLORE_K_SCHEDULE if stage in FAST_EXPLORE_STAGES else None)
        if stage in {"headroom_solver", "headroom_harvest"}:
            eff_max_tok = int(limit)
        elif stage in _repair_stages:
            # Repair stages already see candidate code & failing traces; never inflate to 24K under skip_stage_a!
            _rep_cap = 12288 if self.parallel_specialist else 8192
            eff_max_tok = min(max(int(limit), 6144), _rep_cap)
            if self.max_tokens_cap is not None:
                eff_max_tok = min(eff_max_tok, int(self.max_tokens_cap))
        else:
            _deep_floor = 24576 if (self.skip_stage_a and self.parallel_specialist) else 16384
            eff_max_tok = (
                max(limit, _deep_floor)
                if eff in ("medium", "high", "xhigh")
                else (max(limit, 8192) if stage in _sample_stages else limit)
            )
            if self.max_tokens_cap is not None and stage in _sample_stages:
                eff_max_tok = min(eff_max_tok, int(self.max_tokens_cap))
        routed_specialist = bool(use_specialist and self.specialist_endpoint and self.specialist_model)
        use_fast_transcribe = bool(
            (not routed_specialist)
            and stage == "fast_harvest"
            and self.fast_transcribe_endpoint
            and self.fast_transcribe_model
        )
        _strong_local_fast = bool(
            (not routed_specialist)
            and (not self.parallel_specialist)
            and self.fast_endpoint
            and self.fast_model
            and not bool(re.search(r"(?<![a-z0-9])(?:0\.5b|1\.5b|3b|4b|7b|8b|9b)(?![a-z0-9])", (self.fast_model or "").lower()))
        )
        use_fast_brain = bool(
            (not routed_specialist)
            and self.fast_endpoint
            and self.fast_model
            and (
                stage in {"fast_solver", "fast_program", "fast_tir_repair", "fast_quant_sim", "fast_blind_test", "fast_runtime_repair"}
                or (stage in {"program", "direct_candidate"} and budget <= 448 and not direct)
                or (_strong_local_fast and stage in {"blind_test", "diff_probe", "discriminator"})
            )
        )
        routed_accent = bool(use_accent and self.accent_endpoint and self.accent_model)
        if endpoint_override and model_override:
            target_endpoint = endpoint_override
            target_model = model_override
            routed_specialist = True
        elif model_override and self.v4_enabled:
            target_endpoint = self.specialist_endpoint or self.endpoint
            target_model = model_override
            routed_specialist = True
        elif self.v4_enabled and self.test_synth_model and stage in {"blind_test", "quant_sim", "diff_probe", "audit_test"}:
            target_endpoint = self.specialist_endpoint or self.endpoint
            target_model = self.test_synth_model
            routed_specialist = True
        elif self.v4_enabled and self.arbiter_model and stage in {"judge", "exec_arbiter", "structured_merge", "quant_referee"}:
            target_endpoint = self.specialist_endpoint or self.endpoint
            target_model = self.arbiter_model
            routed_specialist = True
        elif routed_accent:
            target_endpoint = self.accent_endpoint
            target_model = self.accent_model
        elif routed_specialist:
            target_endpoint = self.specialist_endpoint
            target_model = self.specialist_model
        elif use_fast_transcribe:
            target_endpoint = self.fast_transcribe_endpoint
            target_model = self.fast_transcribe_model
        elif use_fast_brain:
            target_endpoint = self.fast_endpoint
            target_model = self.fast_model
        else:
            target_endpoint = self.endpoint
            target_model = self.model
        tm_low = str(target_model or "").lower()
        is_clover = bool(use_fast_brain or use_fast_transcribe or ("clover" in tm_low))
        is_qwen_target = "qwen" in tm_low
        temp_val = (
            0.15
            if (routed_specialist and eff == "none")
            else (
                (0.6 if is_clover else 0.5)
                if (stage in _sample_stages or eff in ("medium", "high", "xhigh"))
                else (
                    0.35
                    if stage in {"blind_test", "discriminator"}
                    else (0.3 if stage in {"plan", "diff_probe"} else 0.2)
                )
            )
        )
        # Rely on clean per-stage max_tokens + quorum straggler cancellation rather than a blind char kill-switch
        # (a blind char cap kills ALL lanes on hard formal-systems tasks like L4).
        use_stream_watchdog = False
        think_char_cap = 0
        caps = await self._probe_caps(target_endpoint, target_model)
        ctx_env_key = "APEX_SPECIALIST_MAX_CONTEXT" if routed_specialist else "APEX_MAX_CONTEXT"
        srv_ctx = int(os.environ.get(ctx_env_key) or os.environ.get("APEX_MAX_CONTEXT") or "0")
        if srv_ctx <= 0 and caps.get("context_length", 0) > 0:
            srv_ctx = int(caps["context_length"])
        if srv_ctx > 0:
            if apex_longctx_swarm is not None and apex_longctx_swarm.is_longctx_swarm_enabled():
                est_prompt_toks = max(256, apex_longctx_swarm.estimate_prompt_tokens(messages) + 128)
                if est_prompt_toks + 1536 > srv_ctx and len(effective_prompt) > 6000:
                    try:
                        _sl_res = apex_longctx_swarm.slice_for_context_window(
                            effective_prompt,
                            srv_ctx,
                            min_completion=1536,
                            safety_margin=512,
                        )
                        if _sl_res.sliced_prompt and len(_sl_res.sliced_prompt) < len(effective_prompt):
                            effective_prompt = _sl_res.sliced_prompt
                            if direct:
                                messages = [
                                    dict(role="system", content=system_override if system_override is not None else self.p.contract),
                                    dict(role="user", content=effective_prompt),
                                ]
                            else:
                                role_spec = STAGE_ROLES.get(stage, self.p.contract)
                                messages = [
                                    dict(role="system", content=SHARED_SYSTEM),
                                    dict(
                                        role="user",
                                        content="<problem>\n"
                                        + effective_prompt
                                        + "\n</problem>\n\nRole:\n"
                                        + role_spec
                                        + "\n\nAssignment:\n"
                                        + operation,
                                    ),
                                ]
                            est_prompt_toks = max(256, apex_longctx_swarm.estimate_prompt_tokens(messages) + 128)
                            self.trace.append(
                                dict(
                                    stage="longctx_window_slice",
                                    routed_specialist=routed_specialist,
                                    srv_ctx=srv_ctx,
                                    orig_chars=_sl_res.original_chars,
                                    sliced_chars=_sl_res.sliced_chars,
                                    est_toks=est_prompt_toks,
                                )
                            )
                    except Exception:
                        pass
            else:
                est_prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
                est_prompt_toks = max(256, est_prompt_chars // 3 + 256)
            eff_max_tok = max(256, min(eff_max_tok, srv_ctx - est_prompt_toks))
        _stage_a_eff_env = os.environ.get("APEX_FAST_STAGE_A_EFFORT", "").strip().lower()
        if stage == "fast_solver" and _stage_a_eff_env in ("none", "low", "medium") and "muse" not in tm_low:
            eff = _stage_a_eff_env
            if eff == "none":
                budget = 0
        req_eff = "none" if is_clover else ("minimal" if (eff == "none" and "exl3" in tm_low) else eff)
        if "muse" in tm_low and req_eff in ("none", "off", "minimal"):
            req_eff = "low"
        req = dict(
            model=target_model,
            messages=messages,
            max_tokens=eff_max_tok,
            temperature=temp_val,
            reasoning_effort=req_eff,
        )
        if extra_req and isinstance(extra_req, dict):
            req.update(extra_req)
        if use_stream_watchdog:
            req["stream"] = True
        if is_clover:
            req["top_p"] = 0.95
            req["top_k"] = 20
        else:
            eff_budget = int(budget)
            if eff == "none":
                if is_qwen_target or caps.get("thinking_switch"):
                    req["chat_template_kwargs"] = {"enable_thinking": False}
                    req.pop("reasoning_effort", None)
                    eff_budget = 0
                elif "exl3" in tm_low:
                    eff_budget = min(max(32, eff_budget), 64)
            req["thinking_token_budget"] = eff_budget
            if eff_budget > 0 and (is_qwen_target or "exl3" in tm_low or caps.get("thinking_budget")):
                req["thinking_budget"] = eff_budget
            if is_qwen_target:
                _q4_force_direct = (
                    (use_fast_brain and stage in {"fast_solver", "fast_program", "fast_tir_repair", "blind_test", "diff_probe", "discriminator"})
                    or eff in ("none", "minimal")
                    or stage == "fast_tir_repair"
                )
                if "qwen4" in tm_low and _q4_force_direct:
                    req["top_p"] = 0.80
                    req["top_k"] = 20
                    req.setdefault("presence_penalty", 1.5)
                    req["chat_template_kwargs"] = {"enable_thinking": False}
                    req.pop("reasoning_effort", None)
                    req["thinking_token_budget"] = 0
                    if use_fast_brain and stage in {"fast_solver", "fast_program"}:
                        req["max_tokens"] = min(int(req["max_tokens"]), 5120)
                else:
                    req["top_p"] = 0.95
                    req["top_k"] = 20
                    if eff == "none":
                        req.setdefault("presence_penalty", 1.2)
                    elif "qwen4" in tm_low:
                        req.setdefault("presence_penalty", 0.5)
                        req["max_tokens"] = min(int(req["max_tokens"]), 12288)
            elif ks is not None:
                req["k_schedule"] = ks
        ep_key = str(target_endpoint or "").rstrip("/")
        if self.frontier_salvage and caps.get("loop_guard") and ep_key not in self._loop_guard_rejected:
            req["loop_guard"] = True
        if self.frontier_salvage and caps.get("is_tensorfold") and ep_key not in self._cortheon_flag_rejected:
            req["cortheon"] = False
        _want_logprobs = (
            self.logprobs_conf_enabled
            and stage in _LOGPROBS_STAGES
            and ep_key not in self._logprobs_rejected
            and not (caps.get("logprobs_explicit") and not caps.get("logprobs"))
        )
        if _want_logprobs:
            req["logprobs"] = True
            req["top_logprobs"] = 5
        row = dict(
            stage=stage,
            operation=operation,
            model=target_model,
            specialist=routed_specialist,
            max_tokens=req["max_tokens"],
            thinking_budget=budget,
            output="",
            finish="cancelled",
        )
        self.trace.append(row)
        answer = ""
        reason_txt = ""
        usage = None
        fin_reason = "stop"
        lp_content = None

        async def _post_once():
            nonlocal answer, reason_txt, usage, fin_reason, lp_content
            for _clamp_try in range(4):
                async with self.session.post(
                    target_endpoint + "/v1/chat/completions", json=req
                ) as response:
                    if response.status != 200:
                        err_txt = await response.text()
                        if response.status in (400, 422) and _clamp_try < 3:
                            err_low = err_txt.lower()
                            stripped_any = False
                            if "logprobs" in req and ("logprob" in err_low or "unsupported" in err_low or "extra_forbidden" in err_low or "unknown field" in err_low):
                                req.pop("logprobs", None)
                                req.pop("top_logprobs", None)
                                self._logprobs_rejected.add(ep_key)
                                stripped_any = True
                            if "loop_guard" in req and ("loop_guard" in err_low or "extra_forbidden" in err_low or "unknown field" in err_low):
                                req.pop("loop_guard", None)
                                self._loop_guard_rejected.add(ep_key)
                                stripped_any = True
                            if "cortheon" in req and ("cortheon" in err_low or "extra_forbidden" in err_low or "unknown field" in err_low):
                                req.pop("cortheon", None)
                                self._cortheon_flag_rejected.add(ep_key)
                                stripped_any = True
                            if stripped_any:
                                continue
                            m_room = re.search(r"request at most (\d+) reply tokens", err_txt)
                            if m_room and int(m_room.group(1)) >= 128:
                                req["max_tokens"] = max(128, int(m_room.group(1)) - 64)
                                continue
                            # Broad fallback: if optional frontier fields were added and server returned 400/422, drop them once
                            if any(k in req for k in ("logprobs", "top_logprobs", "loop_guard", "cortheon")):
                                if req.pop("logprobs", None) is not None:
                                    self._logprobs_rejected.add(ep_key)
                                req.pop("top_logprobs", None)
                                if req.pop("loop_guard", None) is not None:
                                    self._loop_guard_rejected.add(ep_key)
                                if req.pop("cortheon", None) is not None:
                                    self._cortheon_flag_rejected.add(ep_key)
                                continue
                        if response.status in (502, 503, 504):
                            raise _TransientBackendError(
                                f"HTTP {response.status}: {err_txt[:300]}"
                            )
                        raise RuntimeError(
                            f"HTTP {response.status}: {err_txt[:300]}"
                        )
                    ctype = str(response.headers.get("Content-Type") or "").lower()
                    if use_stream_watchdog and "text/event-stream" in ctype:
                        content_parts: list[str] = []
                        reason_parts: list[str] = []
                        stream_lps: list[dict] = []
                        reason_chars = 0
                        aborted_think = False
                        async for raw_line in response.content:
                            ln = raw_line.decode("utf-8", errors="ignore").strip()
                            if not ln.startswith("data: "):
                                continue
                            payload_s = ln[6:].strip()
                            if payload_s == "[DONE]":
                                break
                            try:
                                ev = json.loads(payload_s)
                            except Exception:
                                continue
                            if isinstance(ev.get("usage"), dict):
                                usage = ev["usage"]
                            ch0 = (ev.get("choices") or [{}])[0]
                            if ch0.get("finish_reason"):
                                fin_reason = str(ch0["finish_reason"])
                            ch_lp = ch0.get("logprobs")
                            if isinstance(ch_lp, dict) and isinstance(ch_lp.get("content"), list):
                                stream_lps.extend(ch_lp["content"])
                            delta = ch0.get("delta") or {}
                            c_chunk = delta.get("content")
                            if c_chunk:
                                content_parts.append(str(c_chunk))
                            r_chunk = delta.get("reasoning_content") or delta.get("reasoning")
                            if r_chunk and not content_parts:
                                rs = str(r_chunk)
                                reason_parts.append(rs)
                                reason_chars += len(rs)
                                if reason_chars > think_char_cap:
                                    aborted_think = True
                                    fin_reason = "think_cap"
                                    break
                        answer = "" if aborted_think else "".join(content_parts).strip()
                        reason_txt = "".join(reason_parts).strip()
                        if stream_lps:
                            lp_content = stream_lps
                    else:
                        obj = await response.json()
                        choice = obj["choices"][0]
                        msg0 = choice.get("message") or {}
                        answer = (msg0.get("content") or "").strip()
                        reason_txt = str(msg0.get("reasoning_content") or msg0.get("reasoning") or "").strip()
                        usage = obj.get("usage")
                        fin_reason = choice.get("finish_reason") or "stop"
                        ch_lp = choice.get("logprobs")
                        if isinstance(ch_lp, dict) and isinstance(ch_lp.get("content"), list):
                            lp_content = ch_lp["content"]
                    return

        for attempt_idx in range(3):
            try:
                if self.exclusive_swap and _metal_swap is not None:
                    _swap_role = "specialist" if routed_specialist else "primary"
                    _swap_peer = self.endpoint if routed_specialist else self.specialist_endpoint
                    async with _metal_swap.get_metal_swap_coordinator().lease(
                        _swap_role, self.session, peer_base_url=_swap_peer, enabled=True
                    ):
                        if routed_specialist:
                            async with self._specialist_lock:
                                await _post_once()
                        else:
                            await _post_once()
                elif routed_specialist and not self.parallel_specialist:
                    async with self._specialist_lock:
                        await _post_once()
                else:
                    await _post_once()
                break
            except (
                _TransientBackendError,
                aiohttp.ClientOSError,
                aiohttp.ClientConnectorError,
                aiohttp.ServerDisconnectedError,
                aiohttp.ClientPayloadError,
                ConnectionResetError,
            ):
                if attempt_idx == 2:
                    if routed_accent:
                        fin_reason = "accent_skip"
                        break
                    if routed_specialist and use_specialist:
                        fin_reason = "specialist_skip"
                        break
                    raise
                await asyncio.sleep(1.5 * (attempt_idx + 1))
            except RuntimeError:
                if routed_accent:
                    fin_reason = "accent_skip"
                    break
                if routed_specialist:
                    if use_specialist:
                        fin_reason = "specialist_skip"
                        break
                    # Implicit specialist repair (e.g. >16K prompt exceeding specialist ctx): retry cleanly on primary brain
                    routed_specialist = False
                    target_endpoint = self.endpoint
                    target_model = self.model
                    req["model"] = target_model
                    req["max_tokens"] = min(eff_max_tok, self.max_tokens_cap)
                    req.pop("chat_template_kwargs", None)
                    req["reasoning_effort"] = eff
                    row["specialist"] = False
                    row["model"] = target_model
                    continue
                raise
        # Cortheon Scratchpad-Commit Recovery: when reasoning exhausts max_tokens leaving empty content,
        # fire one fast enable_thinking=False commit pass seeded with the reasoning tail.
        if (
            self.frontier_salvage
            and fin_reason == "length"
            and not answer.strip()
            and reason_txt.strip()
            and stage in _COMMIT_RECOVERY_STAGES
            and self.session is not None
            and callable(getattr(self.session, "post", None))
        ):
            commit_prompt = (
                "Your reasoning scratchpad reached the token limit before emitting the final answer. "
                "Do not continue brainstorming. Output ONLY the final requested answer/code directly now.\n\n"
                f"Scratchpad excerpt:\n{reason_txt[-2400:]}"
            )
            commit_msgs = [dict(m) for m in messages]
            if commit_msgs and commit_msgs[-1].get("role") == "user":
                commit_msgs[-1]["content"] = f"{commit_msgs[-1].get('content', '')}\n\n{commit_prompt}"
            else:
                commit_msgs.append(dict(role="user", content=commit_prompt))
            _code_commit_stages = {
                "solver",
                "direct_candidate",
                "direct_high",
                "repair",
                "ce_repair",
                "repair_clean_room",
                "patch",
            }
            _commit_max_tok = (
                min(max(4096, eff_max_tok // 2), 6144)
                if stage in _code_commit_stages
                else min(max(1024, eff_max_tok // 4), 2048)
            )
            commit_req: dict = {
                "model": target_model,
                "messages": commit_msgs,
                "max_tokens": _commit_max_tok,
                "temperature": min(temp_val, 0.25),
            }
            if is_qwen_target or caps.get("thinking_switch"):
                commit_req["chat_template_kwargs"] = {"enable_thinking": False}
            if caps.get("thinking_budget"):
                commit_req["thinking_budget"] = 0
            efforts = caps.get("supported_efforts") or []
            if "none" in efforts:
                commit_req["reasoning_effort"] = "none"
            elif "minimal" in efforts or "exl3" in tm_low:
                commit_req["reasoning_effort"] = "minimal"
            elif not is_qwen_target and not caps.get("thinking_switch"):
                # Splash/Inkling falls back to unbounded thinking if reasoning_effort is omitted!
                commit_req["reasoning_effort"] = "low" if "muse" in tm_low else "minimal"
                commit_req["thinking_token_budget"] = 0
            if caps.get("is_tensorfold") and ep_key not in self._cortheon_flag_rejected:
                commit_req["cortheon"] = False
            try:
                async with self.session.post(target_endpoint + "/v1/chat/completions", json=commit_req) as c_resp:
                    if c_resp.status == 200:
                        c_obj = await c_resp.json()
                        c_ch = (c_obj.get("choices") or [{}])[0]
                        c_msg = c_ch.get("message") or {}
                        c_txt = (c_msg.get("content") or "").strip()
                        if c_txt:
                            answer = c_txt
                            fin_reason = str(c_ch.get("finish_reason") or "stop")
                            row["scratchpad_recovered"] = True
                            c_lp = c_ch.get("logprobs")
                            if isinstance(c_lp, dict) and isinstance(c_lp.get("content"), list):
                                lp_content = c_lp["content"]
            except Exception:
                pass

        if self.frontier_salvage and answer:
            rescued_ans = apex_utils.rescue_stray_tool_calls(answer)
            if rescued_ans != answer:
                answer = rescued_ans
                row["stray_rescued"] = True

        if req.get("logprobs") and not lp_content and ep_key:
            self._logprobs_rejected.add(ep_key)

        if lp_content and self.logprobs_conf_enabled:
            row["consilience_w"] = round(apex_verify_guards.consilience_weight(lp_content), 4)
            row["surprisal"] = round(apex_verify_guards.length_norm_surprisal(lp_content), 4)

        row.update(
            output=answer,
            usage=usage,
            finish=fin_reason,
            seconds=time.monotonic() - start,
        )
        if reason_txt:
            row["reasoning"] = reason_txt[-6000:]
        return answer

    async def judge(self, a, b):
        async def vote(left, right):
            return await self.ask(
                "judge",
                "Compare two possible answers against the original contract. "
                "Check correctness, edge cases and efficiency. "
                "Start immediately with ONLY the single capital letter A or B (no explanation, no other words).\nA:\n"
                + left[:14000]
                + "\nB:\n"
                + right[:14000],
                2560,
            )

        def _parse_vote(v: str) -> str:
            s = (v or "").strip()
            clean = s.strip(" .`*:\n").upper()
            if clean in ("A", "B"):
                return clean
            m_first = re.match(r"^\s*[\*`]*\b([AB])\b", s, flags=re.I)
            if m_first:
                return m_first.group(1).upper()
            m_verdict = re.findall(r"(?:winner|verdict|answer|better|choose)\s*(?:is|:|=)?\s*[\*`]*\b([AB])\b", s, flags=re.I)
            if m_verdict:
                return m_verdict[-1].upper()
            return ""

        votes = await asyncio.gather(vote(a, b), vote(b, a))
        normalized = [_parse_vote(v) for v in votes]
        return b if normalized == ["B", "A"] else a

    async def audit_test_suite(self, suite: str, observed_errs: list[str], *, contested: bool = False) -> bool:
        """Dual-auditor V4V gate for 0%-pass or contested minority blind tests: requires 2/2 VALID."""
        err_note = "\n".join(f"- {e}" for e in observed_errs[:3]) if observed_errs else "- AssertionError"
        foci = (
            "Check API signature, input types/shapes, fixtures, and any helper/reference functions (e.g. brute-force helpers) literally against <problem>.",
            "Recompute every asserted expected value and boundary/edge-case rule strictly from <problem> (reject if any helper, expected value, or extra rejection requirement is NOT explicitly demanded by <problem>).",
        )
        header = (
            "This generated blind test SPLIT candidate implementations (only a minority passed while other otherwise-valid candidates failed). "
            if contested
            else "Every candidate implementation failed this test. "
        )
        starter_note = (
            "If <problem> contains starter/buggy code, interpret negative constraints in the context of fixing that original bug — "
            "REJECT (INVALID) any test that invents extra rejection/early-return branches or stricter invariants not stated in <problem>.\n"
            if self.v4v_guard_enabled
            else ""
        )
        audit_budget = 192 if self.v4v_guard_enabled else 64
        audit_effort = "low" if self.v4v_guard_enabled else None
        use_spec_second = bool(
            self.v4v_guard_enabled
            and self.specialist_endpoint
            and self.specialist_model
            and not self.exclusive_swap
        )

        async def _run_auditor(idx_a: int, focus: str) -> str:
            kw: dict = {}
            if idx_a == 1 and use_spec_second:
                spec_eff = self._specialist_effort(aggressive=False)
                kw["use_specialist"] = True
                kw["effort"] = spec_eff
                bud = 0 if spec_eff == "none" else audit_budget
            else:
                if audit_effort is not None:
                    kw["effort"] = audit_effort
                bud = audit_budget
            return await self.ask(
                "audit_test",
                header
                + "Decide whether the test itself (including ALL fixtures and helper functions) "
                "is 100% faithful to <problem>, or if the test has a bug/wrong assumption.\n"
                + starter_note
                + f"Audit focus: {focus}\n"
                f"Observed candidate failures:\n{err_note}\n"
                f"Test code:\n{suite[:2400]}\n"
                "Keep reasoning very brief (do NOT re-implement the solution). Start immediately with ONLY VALID or INVALID.",
                4096,
                bud,
                **kw,
            )

        verdicts = await asyncio.gather(*(_run_auditor(i, focus) for i, focus in enumerate(foci)))
        if not contested:
            return all(_parse_valid_verdict(v) for v in verdicts)
        parsed = [_parse_audit_verdict_label(v) for v in verdicts]
        # For >0%-pass contested suites, only quarantine on explicit INVALID (never on empty/truncated replies)
        if any(p == "INVALID" for p in parsed) and not all(p == "VALID" for p in parsed):
            return False
        return True

    async def referee_diff(self, cand_a: str, cand_b: str, probe_code: str, out_a: str, out_b: str) -> str:
        """Position-swapped dual referee on an observed behavioral divergence -> 'A', 'B', 'NEITHER', or 'TIE'."""
        ref_budget = 192 if self.v4v_guard_enabled else 64
        ref_effort = "low" if self.v4v_guard_enabled else None
        starter_note = (
            "If <problem> contains starter/buggy code, interpret negative constraints in the context of fixing that original bug — "
            "do NOT favor an over-defensive rejection/early-return guard unless <problem> explicitly requires rejecting the call.\n"
            if self.v4v_guard_enabled
            else ""
        )

        async def _call(left_c: str, right_c: str, left_o: str, right_o: str, *, use_spec: bool = False) -> str:
            kw: dict = {}
            if use_spec:
                spec_eff = self._specialist_effort(aggressive=False)
                kw["use_specialist"] = True
                kw["effort"] = spec_eff
                bud = 0 if spec_eff == "none" else ref_budget
            else:
                if ref_effort is not None:
                    kw["effort"] = ref_effort
                bud = ref_budget
            raw = await self.ask(
                "diff_referee",
                "Two implementations passed all assertions but produced DIFFERENT outputs on a behavioral probe.\n"
                "Inspect the probe, both observed outputs, and both implementations against <problem>.\n"
                + starter_note
                + "Start immediately with ONLY one word: A (if A matches <problem> and B is wrong), "
                "B (if B matches <problem> and A is wrong), or NEITHER (if both have bugs on this probe).\n"
                f"Probe:\n{probe_code[:1800]}\n\n"
                f"Output A:\n{left_o[:1200]}\n\n"
                f"Output B:\n{right_o[:1200]}\n\n"
                f"Candidate A:\n{left_c[:3200]}\n\n"
                f"Candidate B:\n{right_c[:3200]}",
                2560,
                bud,
                **kw,
            )
            return _parse_referee_verdict(raw)

        has_spec = bool(
            self.v4v_guard_enabled
            and self.specialist_endpoint
            and self.specialist_model
            and not self.exclusive_swap
        )
        calls = [
            _call(cand_a, cand_b, out_a, out_b, use_spec=False),
            _call(cand_b, cand_a, out_b, out_a, use_spec=False),
        ]
        if has_spec:
            calls.append(_call(cand_a, cand_b, out_a, out_b, use_spec=True))
            calls.append(_call(cand_b, cand_a, out_b, out_a, use_spec=True))
        res_v = await asyncio.gather(*calls)
        v_fwd, v_rev = res_v[0], res_v[1]
        prim_verdict = (
            "A" if (v_fwd == "A" and v_rev == "B")
            else ("B" if (v_fwd == "B" and v_rev == "A")
                  else ("NEITHER" if (v_fwd == "NEITHER" and v_rev == "NEITHER") else "TIE"))
        )
        if not has_spec:
            return prim_verdict
        sv_fwd, sv_rev = res_v[2], res_v[3]
        spec_verdict = (
            "A" if (sv_fwd == "A" and sv_rev == "B")
            else ("B" if (sv_fwd == "B" and sv_rev == "A")
                  else ("NEITHER" if (sv_fwd == "NEITHER" and sv_rev == "NEITHER") else "TIE"))
        )
        if prim_verdict == spec_verdict:
            return prim_verdict
        if prim_verdict == "TIE" and spec_verdict in ("A", "B"):
            return spec_verdict
        if spec_verdict == "TIE" and prim_verdict in ("A", "B"):
            return prim_verdict
        return "TIE"

    async def tournament(self, items: list[str]) -> str:
        """All-pairs parallel symmetric judge tournament (1 wave instead of N-1 sequential rounds!)."""
        uniq = list(dict.fromkeys(x for x in items if x))
        if not uniq:
            return ""
        if len(uniq) == 1:
            return uniq[0]
        top = uniq[:4]
        if len(top) == 2:
            return await self.judge(top[0], top[1])
        pairs = [(i, j) for i in range(len(top)) for j in range(i + 1, len(top))]
        winners = await asyncio.gather(*(self.judge(top[i], top[j]) for i, j in pairs))
        wins = Counter()
        for (i, j), w in zip(pairs, winners):
            wins[i if w == top[i] else j] += 1
        best_idx = max(range(len(top)), key=lambda i: (wins[i], -i))
        return top[best_idx]

    async def plans(self):
        await self.warm_prefix()
        count = min(6, max(2, self.lanes // 4))
        ideas = await asyncio.gather(
            *(
                self.ask(
                    "plan",
                    f"In 60 words {angle}. Suggest a concrete solution plan. "
                    "Do not output a final answer yet.",
                    1536,
                    32,
                )
                for angle in ANGLES[:count]
            )
        )
        return list(dict.fromkeys(s for s in ideas if s)) or list(ANGLES)

    async def structured(self, plans):
        async def execute(answer, label):
            source = extract_code_block(answer)
            proc = await asyncio.to_thread(apex_sandbox.execute, source, timeout=6)
            data = extract_json_object(proc.stdout) if proc.returncode == 0 else None
            self.trace.append(
                dict(
                    stage="execution",
                    candidate=label,
                    status=proc.returncode,
                    stdout=proc.stdout[-2048:],
                    error=proc.stderr[-512:],
                    source=source[:5500] if not isinstance(data, (dict, list)) else "",
                )
            )
            return source, data

        async def attempt(i, fast=False, blackboard: str = ""):
            plan = plans[i % len(plans)]
            # Long repository audit prompts already contain the evidence to quote directly.
            is_long = len(self.p.prompt) >= 40000
            tool = (not is_long) and (fast or i % 5 != 4)
            pkg_guidance = apex_verify_guards.get_sandbox_package_guidance()
            mpmath_hint = (
                " For nonlinear/geometric/optimization equations where symbolic sympy.solve may time out, "
                "use 50-digit mpmath (`mp.dps = 50`, `mp.findroot`/`mp.quad`/`mp.identify`) or numpy/scipy "
                "and verify by direct substitution."
                if (not fast and i % 3 == 2)
                else ""
            )
            instruction = (
                "Write a complete standalone Python 3 program to compute the exact requested answer. "
                "DO NOT calculate or solve the math by hand in your thoughts — immediately write concise Python 3 "
                "code to compute every field via exact enumeration, fractions, DP, or search. "
                f"{pkg_guidance}.{mpmath_hint} "
                "Print the exact requested JSON (object or array) using json.dumps(result, separators=(',', ':'), allow_nan=False). "
                "It will be executed offline. Embed all input; never use input(). Output code only."
                if tool
                else "Return only the final JSON (object or array)."
            )
            if fast:
                budget = (128, 224, 320, 448)[i % 4] if tool else (128, 192, 256, 384)[i % 4]
                stage_name = "program" if tool else "direct_candidate"
            else:
                budget = (512, 768, 896)[i % 3] if tool else (512, 640, 768)[i % 3]
                stage_name = "program" if tool else "direct_candidate"
            op_prefix = (blackboard + "\n\n") if blackboard else ""
            t0_ask = len(self.trace)
            _p_override = self._photon_variant_prompt(i, self.lanes)
            _z4_suf = "" if _p_override is not None else self._photon_zone4_suffix(i, self.lanes)
            _p_kw = {"prompt_override": _p_override} if _p_override is not None else {}
            answer = await self.ask(
                stage_name,
                op_prefix
                + instruction
                + "\nPlan: "
                + plan
                + "\nCheck: "
                + ANGLES[(i // len(plans) + i) % len(ANGLES)]
                + _z4_suf,
                3072 if tool else 2304,
                budget,
                **_p_kw,
            )
            if tool:
                t_exec_before = len(self.trace)
                source, data = await execute(answer, f"{'f' if fast else 'd'}{i}")
                fmt_reject = (
                    apex_verify_guards.check_answer_format_gate(self.p.prompt, data)
                    if isinstance(data, dict)
                    else ""
                )
                if fmt_reject:
                    self.trace.append(
                        dict(stage="format_gate_reject", candidate=f"{'f' if fast else 'd'}{i}", reason=fmt_reject)
                    )
                    data = None
                # Zero-Anchoring Executable TIR Self-Repair: 1 fast isolated turn on THIS lane's own stderr/stdout
                # or format/bounds rejection without leaking any other lane's answer.
                if source and not isinstance(data, (dict, list)):
                    last_exec = next(
                        (r for r in reversed(self.trace[t_exec_before:]) if r.get("stage") == "execution"),
                        None,
                    )
                    err_diag = (last_exec.get("error") or "").strip() if last_exec else ""
                    out_diag = (last_exec.get("stdout") or "").strip() if last_exec else ""
                    if fmt_reject:
                        diag_text = f"format/bounds gate rejected output: {fmt_reject}"
                    elif err_diag:
                        diag_text = f"stderr: {_summarize_sandbox_error(err_diag)}"
                    elif out_diag:
                        diag_text = f"stdout (not valid JSON dict): {out_diag[:240]}"
                    else:
                        diag_text = "empty stdout / non-zero exit"
                    tir_stage = "fast_tir_repair" if (fast and self.fast_endpoint and self.fast_model) else "tir_repair"
                    repaired = await self.ask(
                        tir_stage,
                        "Your Python 3 program failed execution or failed format/bounds validation.\n"
                        f"Diagnostic: {diag_text}\n"
                        f"{pkg_guidance}\n"
                        "Fix ONLY this bug cleanly and print the requested JSON (object or array) using json.dumps(result, separators=(',', ':'), allow_nan=False). Output Python code only.\n"
                        f"Broken code:\n```python\n{source[:4500]}\n```",
                        2048,
                        256,
                    )
                    rep_src = extract_code_block(repaired, "python")
                    if rep_src and rep_src.strip() != source.strip():
                        try:
                            ast.parse(rep_src)
                        except SyntaxError:
                            rep_src = ""
                    if rep_src:
                        rep_src2, rep_data = await execute(rep_src, f"{'f' if fast else 'd'}{i}-tir")
                        if isinstance(rep_data, (dict, list)):
                            rep_fmt_reject = apex_verify_guards.check_answer_format_gate(self.p.prompt, rep_data) if isinstance(rep_data, dict) else ""
                            if not rep_fmt_reject:
                                source, data = rep_src2, rep_data
                            else:
                                self.trace.append(
                                    dict(
                                        stage="format_gate_reject",
                                        candidate=f"{'f' if fast else 'd'}{i}-tir",
                                        reason=rep_fmt_reject,
                                    )
                                )
            else:
                source, data = "", extract_json_object(answer)
                if isinstance(data, dict) and apex_verify_guards.check_answer_format_gate(self.p.prompt, data):
                    data = None
            result = (
                json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                if isinstance(data, (dict, list)) and bool(data)
                else ""
            )
            cand_w = 1.0
            if self.logprobs_conf_enabled:
                for tr_r in reversed(self.trace[t0_ask:]):
                    if tr_r.get("consilience_w") is not None:
                        cand_w = float(tr_r["consilience_w"])
                        break
            return source, result, cand_w

        if not (self.fast_endpoint and self.fast_model and len(self.p.prompt) < 40000):
            await self.warm_prefix()
        eff_lanes = min(self.lanes, 8) if len(self.p.prompt) > 30000 else self.lanes
        is_hybrid_sv = bool(self.fast_endpoint and self.fast_model)
        answers: list[tuple[str, str]] = []
        evidence: dict[str, tuple[str, str]] = {}
        evidence_weights: dict[str, float] = {}

        def _record_structured_item(item) -> tuple[str, str, float] | None:
            if not isinstance(item, tuple) or len(item) < 2:
                return None
            src_i = item[0]
            res_i = item[1]
            w_i = float(item[2]) if len(item) >= 3 else 1.0
            if self.judgefolio_enabled and (self.specialist_model or self.fast_model):
                _last_mod = (self.trace[-1].get("model") if self.trace else None) or self.model
                w_i *= judgefolio_family_weight(_last_mod)
            answers.append((src_i, res_i))
            if src_i and res_i:
                try:
                    ast_k = ast.dump(ast.parse(src_i))
                    if ast_k not in evidence:
                        evidence[ast_k] = (src_i, res_i)
                        evidence_weights[ast_k] = w_i
                except SyntaxError:
                    pass
            return src_i, res_i, w_i

        def _cluster_structured_results(pairs: list[tuple[str, float]]) -> list[tuple[str, int, float]]:
            """Group structured JSON strings by exact rational/symbolic equivalence when adaptive_consensus is on."""
            clusters: list[list] = []  # [rep_str, count, weight_sum]
            for res_s, w_s in pairs:
                if not res_s:
                    continue
                placed = False
                for cl in clusters:
                    same = (
                        apex_verify_guards.answers_equivalent(cl[0], res_s)
                        if self.adaptive_consensus
                        else (cl[0] == res_s)
                    )
                    if same:
                        cl[0] = apex_verify_guards.prefer_canonical_answer(cl[0], res_s) if self.adaptive_consensus else cl[0]
                        cl[1] += 1
                        cl[2] += float(w_s)
                        placed = True
                        break
                if not placed:
                    clusters.append([res_s, 1, float(w_s)])
            clusters.sort(key=lambda c: (round(c[2], 6), c[1]), reverse=True)
            return [(c[0], c[1], c[2]) for c in clusters]

        def _has_irreversible_lead(clusters: list[tuple[str, int, float]], remaining: int) -> bool:
            if not clusters:
                return False
            top_ans, top_cnt, _ = clusters[0]
            if _is_suspicious_empty_zero_json(top_ans):
                return False
            second_cnt = clusters[1][1] if len(clusters) >= 2 else 0
            return top_cnt > (second_cnt + remaining)

        async def _run_structured_wave(
            coros: list,
            *,
            min_done: int,
            grace_sec: float,
            prior_exec_pairs: list[tuple[str, float]] | None = None,
            min_lead_votes: int = 2,
        ) -> list[tuple[str, str, float]]:
            if not coros:
                return []
            if not self.zero_grace_quorum:
                raw_g = await gather_with_quorum(coros, min_done=min_done, grace_sec=grace_sec)
                return [x for x in raw_g if isinstance(x, tuple)]
            tasks = [asyncio.create_task(c) for c in coros]
            pending = set(tasks)
            collected: list[tuple[str, str, float]] = []
            running_pairs = list(prior_exec_pairs or [])
            done_cnt = 0
            try:
                while pending:
                    done_s, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for t in done_s:
                        done_cnt += 1
                        if t.cancelled() or t.exception() is not None:
                            continue
                        val = t.result()
                        if isinstance(val, tuple) and len(val) >= 2:
                            collected.append(val)
                            if val[0] and val[1]:
                                running_pairs.append((val[1], float(val[2]) if len(val) >= 3 else 1.0))
                    if not pending:
                        break
                    if done_cnt >= min_done:
                        cl_now = _cluster_structured_results(running_pairs)
                        _f2r_counts = {ans_k: cnt_k for ans_k, cnt_k, _ in cl_now}
                        _f2r_hit, _f2r_ans = (
                            f2r_should_stop(_f2r_counts, m_repeat=max(2, min_lead_votes))
                            if self.f2r_enabled
                            else (False, None)
                        )
                        _irrev_hit = bool(
                            cl_now and cl_now[0][1] >= min_lead_votes and _has_irreversible_lead(cl_now, len(pending))
                        )
                        if _irrev_hit or (_f2r_hit and len(cl_now) == 1):
                            for pt in pending:
                                pt.cancel()
                            await asyncio.gather(*pending, return_exceptions=True)
                            self.trace.append(
                                dict(
                                    stage="zero_grace_irreversible_abort" if _irrev_hit else "f2r_early_stop",
                                    cancelled=len(pending),
                                    leader_votes=cl_now[0][1],
                                )
                            )
                            pending.clear()
                            break
                        if done_cnt >= len(tasks):
                            break
                        # Quorum reached without irreversible lead: short settle only (never 10-12s stall)
                        if grace_sec > 0:
                            _, pending = await asyncio.wait(pending, timeout=min(grace_sec, 1.5))
                        for pt in pending:
                            pt.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        pending.clear()
                        break
            except BaseException:
                for pt in pending:
                    pt.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                raise
            return collected

        # Adaptive 2-stage Cascade (Stage-1A B=2 Fast Pair -> remaining Stage-A -> Deep escalation ONLY on disagreement!)
        _aggr_struct = os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
        _use_eco48_struct = bool(self.eco_4slot_cascade and 4 <= eff_lanes < 8)
        if eff_lanes >= 8 or (_aggr_struct and eff_lanes >= 6) or _use_eco48_struct:
            fast_n = 2 if _use_eco48_struct else (3 if (_aggr_struct and eff_lanes < 8) else 4)
            t0_fast_exec = len(self.trace)
            fast_raw: list[tuple[str, str, float]] = []
            fast_pair_hit = False

            if self.fast_pair_enabled and len(self.p.prompt) < 40000 and (fast_n >= 3 or _use_eco48_struct):
                # Stage 1A: B=2 Fast Pair -> instant 2-call exit when 2 distinct-AST verified scripts agree!
                pair_res = await asyncio.gather(attempt(0, fast=True), attempt(1, fast=True))
                for item in pair_res:
                    rec = _record_structured_item(item)
                    if rec is not None:
                        fast_raw.append(rec)
                pair_exec_pairs = [(r, w) for s, r, w in fast_raw if s and r]
                pair_clusters = _cluster_structured_results(pair_exec_pairs)
                if (
                    len(pair_exec_pairs) >= 2
                    and len(pair_clusters) == 1
                    and not _is_suspicious_empty_zero_json(pair_clusters[0][0])
                ):
                    if len(evidence) >= 2:
                        fast_pair_hit = True
                        self.trace.append(
                            dict(
                                stage="fast_pair_hit",
                                calls=2,
                                answer=pair_clusters[0][0][:240],
                            )
                        )
                    elif self.specialist_endpoint and self.specialist_model:
                        # Identical-AST pair on fast brain -> confirm with 1 clean-room orthogonal specialist script!
                        _sp_prog = await self.ask(
                            "program",
                            "Write a complete standalone Python 3 program from first principles to compute the exact "
                            "requested answer. Print the exact requested JSON (object or array) using "
                            "json.dumps(result, separators=(',', ':'), allow_nan=False). Output code only.",
                            3072,
                            0,
                            effort="none",
                            use_specialist=True,
                        )
                        _sp_src, _sp_data = await execute(_sp_prog, "spec_pair_verify")
                        if isinstance(_sp_data, (dict, list)) and bool(_sp_data):
                            _sp_res = json.dumps(_sp_data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                            _rec_sp = _record_structured_item((_sp_src, _sp_res, 1.2))
                            if _rec_sp is not None:
                                fast_raw.append(_rec_sp)
                            _same_sp = (
                                apex_verify_guards.answers_equivalent(pair_clusters[0][0], _sp_res)
                                if self.adaptive_consensus
                                else (pair_clusters[0][0] == _sp_res)
                            )
                            if _same_sp:
                                fast_pair_hit = True
                                self.trace.append(
                                    dict(
                                        stage="fast_pair_cross_family_hit",
                                        calls=3,
                                        specialist=self.specialist_model,
                                        answer=pair_clusters[0][0][:240],
                                    )
                                )
                else:
                    # Stage 1B: launch remaining Stage-A slots with zero-grace irreversible-lead early-abort
                    if fast_n > 2:
                        rem_fast = await _run_structured_wave(
                            [attempt(i, fast=True) for i in range(2, fast_n)],
                            min_done=max(1, min(3, fast_n) - 2),
                            grace_sec=12.0,
                            prior_exec_pairs=pair_exec_pairs,
                            min_lead_votes=2,
                        )
                        for item in rem_fast:
                            rec = _record_structured_item(item)
                            if rec is not None:
                                fast_raw.append(rec)
            else:
                fast_gathered = await _run_structured_wave(
                    [attempt(i, fast=True) for i in range(fast_n)],
                    min_done=min(3, fast_n),
                    grace_sec=12.0,
                    min_lead_votes=2 if (_aggr_struct and not is_hybrid_sv) else 3,
                )
                for item in fast_gathered:
                    rec = _record_structured_item(item)
                    if rec is not None:
                        fast_raw.append(rec)

            fast_exec_pairs = [(r, w) for s, r, w in fast_raw if s and r]
            fast_exec_clusters = _cluster_structured_results(fast_exec_pairs)
            ev_clusters = _cluster_structured_results(
                [(res_e, evidence_weights.get(k, 1.0)) for k, (_, res_e) in evidence.items()]
            )
            fast_direct_clusters = _cluster_structured_results([(r, w) for s, r, w in fast_raw if (not s) and r])
            sole_fast_exec = fast_exec_clusters[0][0] if len(fast_exec_clusters) == 1 else ""
            # Empty-Zero Sentinel Guard: never early-close on degenerate all-zero/empty JSON dicts
            empty_zero_blocked = bool(sole_fast_exec and _is_suspicious_empty_zero_json(sole_fast_exec))
            min_votes_for_hit = 2 if (_aggr_struct and not is_hybrid_sv) else 3
            min_distinct_for_hit = 2 if (is_hybrid_sv or _aggr_struct) else 1
            fast_hit = (
                fast_pair_hit
                or (
                    len(fast_exec_clusters) == 1
                    and fast_exec_clusters[0][1] >= min_votes_for_hit
                    and len(evidence) >= min_distinct_for_hit
                    and not empty_zero_blocked
                )
                or (
                    len(self.p.prompt) >= 40000
                    and fast_direct_clusters
                    and fast_direct_clusters[0][1] >= min_votes_for_hit
                    and not _is_suspicious_empty_zero_json(fast_direct_clusters[0][0])
                )
            )
            if fast_exec_clusters and not empty_zero_blocked:
                self.dmtd.record_round(fast_exec_clusters[0][1], fast_exec_clusters[0][0])
            # T2 Marginal-Gain 3-feature gate (arXiv:2612.10487): skip wasteful Stage-B when leader dominates per ktok
            if (
                not fast_hit
                and self.marginal_gain_enabled
                and not is_hybrid_sv
                and not empty_zero_blocked
                and fast_exec_clusters
                and len(evidence) >= 2
            ):
                _mg_n = sum(c[1] for c in fast_exec_clusters)
                _mg_second = fast_exec_clusters[1][1] if len(fast_exec_clusters) >= 2 else 0
                _mg_margin = fast_exec_clusters[0][1] - _mg_second
                _mg_latest_agrees = bool(fast_exec_pairs and fast_exec_pairs[-1][0] == fast_exec_clusters[0][0])
                _mg_toks = [
                    int((r.get("usage") or {}).get("completion_tokens") or 0)
                    for r in self.trace[t0_fast_exec:]
                    if r.get("usage")
                ]
                _mg_mean_tok = (sum(_mg_toks) / len(_mg_toks)) if _mg_toks else 1024.0
                _mg_cont, _mg_val = marginal_gain_should_continue(
                    _mg_n, _mg_margin, _mg_latest_agrees, _mg_mean_tok
                )
                if not _mg_cont and _mg_margin >= 2 and _mg_latest_agrees:
                    fast_hit = True
                    self.trace.append(
                        dict(
                            stage="marginal_gain_early_close",
                            kind="structured",
                            samples=_mg_n,
                            margin=_mg_margin,
                            mean_tok=round(_mg_mean_tok, 1),
                            mg_per_ktok=_mg_val,
                        )
                    )
            if not fast_hit and self.dmtd.in_reserve_window() and fast_exec_clusters:
                fast_hit = True
                self.trace.append(dict(stage="dmtd_reserve_skip_stage_b", kind="structured"))
            if not fast_hit:
                bb = WaveBlackboard()
                if empty_zero_blocked:
                    bb.add_note(
                        f"Stage A unanimously returned degenerate zero/empty output {sole_fast_exec} — "
                        "verify non-empty input parsing, loop bounds, and filter predicates before returning zero."
                    )
                if is_hybrid_sv:
                    # SpecVerify Clean-Bypass Escalation: fast brain missed strict unanimous mechanical proof ->
                    # discard fast-brain answers/evidence so they NEVER contaminate Inkling's votes!
                    answers.clear()
                    evidence.clear()
                    evidence_weights.clear()
                    self.trace.append(dict(stage="spec_verify_escalate", kind="structured"))
                for row in self.trace[t0_fast_exec:]:
                    if row.get("stage") == "execution" and row.get("status", 0) != 0 and row.get("error"):
                        err_s = (
                            apex_verify_guards.non_anchoring_error_hint(str(row["error"]))
                            if self.adaptive_consensus
                            else str(row["error"])
                        )
                        if err_s:
                            bb.add_error(err_s)
                if len(ev_clusters) > 1:
                    bb.add_note(
                        f"Stage A split across {len(ev_clusters)} distinct executed JSON outputs — "
                        "re-check every quantifier, boundary, and equivalence rule in <problem>."
                    )
                elif len(evidence) == 0 and len(self.p.prompt) < 40000:
                    bb.add_note(
                        "0/4 Stage A programs produced valid JSON stdout — ensure standalone Python 3 stdlib code "
                        "prints exactly one JSON object via json.dumps."
                    )
                bb_text = bb.render()
                rem_n = min(4, max(3, eff_lanes)) if _use_eco48_struct else (eff_lanes - fast_n)
                if bb_text and rem_n >= 3:
                    if self.adaptive_consensus:
                        # Keep >= 2/3 of Wave-2 slots strictly unanchored (Cortheon ReasonForge v5 anti-anchoring),
                        # placing informed blackboard only on <= 1/3 program lanes so wrong Stage-A priors never dominate.
                        target_informed = max(1, rem_n // 3)
                        prog_offsets = [idx_o for idx_o in range(rem_n) if (fast_n + idx_o) % 5 != 4]
                        informed_offsets = set(prog_offsets[:target_informed])
                        n_informed = len(informed_offsets)
                        n_clean = rem_n - n_informed
                    else:
                        n_clean = max(1, rem_n // 3)
                        n_informed = rem_n - n_clean
                        informed_offsets = set(range(n_informed))
                else:
                    n_clean = 0
                    n_informed = 0
                    informed_offsets = set()
                if bb_text:
                    bb_rec = dict(stage="blackboard", kind="structured", informed=n_informed, clean_room=n_clean, text=bb_text)
                    self.blackboards.append(bb_rec)
                    self.trace.append(bb_rec)
                bb_note = f" + blackboard ({n_informed}/{rem_n} informed, {n_clean} clean-room)" if bb_text else ""
                await self._progress(
                    f"[ApexSwarm · Cascade] Stage A fast-4 had {len(evidence)} exec / {len(ev_clusters)} distinct -> "
                    f"escalating {rem_n} deep lanes{bb_note}...\n"
                )
                quorum = max(3, (rem_n * 7 + 9) // 10)
                deep_valid = await _run_structured_wave(
                    [
                        attempt(fast_n + i, fast=False, blackboard=(bb_text if i in informed_offsets else ""))
                        for i in range(rem_n)
                    ],
                    min_done=quorum,
                    grace_sec=10.0,
                    prior_exec_pairs=[(r, evidence_weights.get(k, 1.0)) for k, (_, r) in evidence.items()],
                    min_lead_votes=2,
                )
                for item in deep_valid:
                    _record_structured_item(item)
            else:
                hit_label = "Stage 1A Fast Pair (2 lanes)" if fast_pair_hit else f"Stage A ({len(fast_raw)} fast lanes)"
                await self._progress(
                    f"[ApexSwarm · Cascade Fast-Hit] Closed on {hit_label} ({len(evidence)} executed programs)!\n"
                )
        else:
            raw_answers = await asyncio.gather(*(attempt(i, fast=False) for i in range(eff_lanes)))
            for item in raw_answers:
                _record_structured_item(item)
        # Canonicalize evidence keys using equivalence clustering + Consilience confidence weights
        _ev_clusters = _cluster_structured_results(
            [(res_e, evidence_weights.get(k, 1.0)) for k, (_, res_e) in evidence.items()]
        )
        votes = Counter()
        weighted_votes: dict[str, float] = {}
        for rep_ans, cnt_ans, w_ans in _ev_clusters:
            votes[rep_ans] = cnt_ans
            weighted_votes[rep_ans] = w_ans
            # Re-bind equivalent evidence entries to the canonical representative so downstream lookups match
            for k_e, (s_e, r_e) in list(evidence.items()):
                if r_e != rep_ans and (
                    apex_verify_guards.answers_equivalent(rep_ans, r_e) if self.adaptive_consensus else (rep_ans == r_e)
                ):
                    evidence[k_e] = (s_e, rep_ans)
        await self._progress(
            f"[ApexSwarm · Wave 2] Executed {len(evidence)} distinct Python programs -> {len(votes)} distinct result(s).\n"
        )
        _wording_trap_re = re.compile(
            r"\b(?:in any order|up to|rotations?|reflections?|symmetr\w*|labeled|unlabeled|"
            r"isomorph\w*|necklace\w*|bracelet\w*|coloring\w*|equivalence|half-open)\b",
            re.I,
        )
        if len(votes) == 1 and evidence and len(self.p.prompt) < 12000 and len(next(iter(votes))) < 2000 and _wording_trap_re.search(self.p.prompt):
            # Break correlated-misread unanimous consensus (e.g. fixing color frequencies instead of
            # 'in any order', or merging labeled permutations when forbidden) via adversarial literal audit!
            sole_result = next(iter(votes))
            sole_src = next(s for s, r in evidence.values() if r == sole_result)
            await self._progress(
                "[ApexSwarm · Wave 2b] Running adversarial literal-spec audit against unanimous consensus...\n"
            )
            spec_audits = await asyncio.gather(
                *(
                    self.ask(
                        "audit_program",
                        "ADVERSARIAL LITERAL-SPEC AUDIT: Every previous program agreed on "
                        f"{sole_result}, which can happen from a shared misreading of the wording.\n"
                        "Re-read EVERY clause of <problem> word by word: especially 'in any order', "
                        "'distinct', 'labeled vs unlabeled', 'color permutations do / do not identify', "
                        "'rotations and reflections', 'half-open', and boundary inequalities.\n"
                        "Specifically check if the candidate program below silently fixed an arbitrary order, "
                        "collapsed non-equivalent labelings, or miscounted symmetry classes. "
                        "DO NOT calculate by hand in your thoughts — immediately write an independent concise Python 3 "
                        "program implementing the STRICT LITERAL wording and print JSON.\n"
                        f"Focus: {focus}\n"
                        f"Candidate program to audit:\n{sole_src[:5000]}",
                        3072,
                        512,
                    )
                    for focus in (
                        "quantifiers, 'in any order', and whether label/color permutations are counted separately or collapsed",
                        "exact equivalence relation (rotations, reflections, wrap-around, distinctness, boundary inequalities)",
                    )
                )
            )
            audit_execs = await asyncio.gather(
                *(execute(a, f"literal-audit-{i}") for i, a in enumerate(spec_audits))
            )
            audit_results = [
                (src, json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
                for src, r in audit_execs
                if src and isinstance(r, (dict, list)) and bool(r)
            ]
            alt_results = [(s, r) for s, r in audit_results if r != sole_result]
            if alt_results:
                alt_votes = Counter(r for _, r in alt_results)
                top_alt_res, top_alt_cnt = alt_votes.most_common(1)[0]
                top_alt_src = next(s for s, r in alt_results if r == top_alt_res)
                if top_alt_cnt >= 2:
                    await self._progress(
                        f"[ApexSwarm · Wave 2b] Both literal-spec audits overturned consensus: {sole_result} -> {top_alt_res}\n"
                    )
                    return top_alt_res
                # 1 audit found a concrete alternative -> let strict pairwise judge compare both programs!
                cand_sole = f"Result: {sole_result}\nProgram:\n{sole_src[:3000]}"
                cand_alt = f"Result: {top_alt_res}\nProgram:\n{top_alt_src[:3000]}"
                picked = await self.judge(cand_sole, cand_alt)
                if picked == cand_alt:
                    await self._progress(
                        f"[ApexSwarm · Wave 2b] Literal judge preferred audit correction: {sole_result} -> {top_alt_res}\n"
                    )
                    return top_alt_res
        if len(votes) > 1:
            alternatives = []
            for result, _ in votes.most_common(3):
                src = next(s for s, r in evidence.values() if r == result)
                alternatives.append(
                    f"Observed output: {result}\nProgram:\n{src[:5000]}"
                )
            audits = await asyncio.gather(
                *(
                    self.ask(
                        "audit_program",
                        "The programs disagree. Check the interpretation of every quantifier, symmetry, unit and boundary. "
                        "DO NOT solve or compute by hand in your thoughts — immediately write concise Python 3 stdlib "
                        "code implementing an independent exact calculation and print one JSON object. Output Python only.\n"
                        + "\n\n".join(alternatives[i:] + alternatives[:i]),
                        3072,
                        384,
                    )
                    for i in range(len(alternatives))
                )
            )
            reviewed = await asyncio.gather(
                *(execute(a, f"audit-{i}") for i, a in enumerate(audits))
            )
            audit_votes = Counter(
                json.dumps(r, sort_keys=True, ensure_ascii=False)
                for _, r in reviewed
                if isinstance(r, dict)
            )
            if audit_votes and audit_votes.most_common(1)[0][1] > len(reviewed) // 2:
                return audit_votes.most_common(1)[0][0]
            votes.update(audit_votes)
        if not votes:
            votes.update(a for _, a in answers if a)
        if not votes:
            result = await self.ask(
                "repair",
                "Independent programs failed to produce JSON. Use this plan and "
                "return the final JSON directly:\n" + plans[0],
                3072,
                768,
            )
            return result
        if self.v4_enabled and self.parallel_specialist and (self.specialist_model or self.accent_model):
            _v4_s_jobs = []
            if self.specialist_endpoint and self.specialist_model:
                _v4_s_jobs.append(
                    self.ask(
                        "solver",
                        "Solve <problem> thoroughly and return ONLY the required valid JSON object adhering strictly to every schema and evidence requirement.",
                        8192,
                        512,
                        effort=self._specialist_effort(aggressive=True),
                        use_specialist=True,
                    )
                )
            if self.accent_endpoint and self.accent_model:
                _v4_s_jobs.append(
                    self.ask(
                        "solver",
                        "Solve <problem> independently from first principles, checking every subtle contradiction, edge case, or mathematical detail, and return ONLY the required valid JSON object.",
                        8192,
                        512,
                        effort="low",
                        use_accent=True,
                    )
                )
            if _v4_s_jobs:
                _v4_s_res = await asyncio.gather(*_v4_s_jobs, return_exceptions=True)
                for _idx_v4s, _raw_v4s in enumerate(_v4_s_res):
                    if isinstance(_raw_v4s, str) and _raw_v4s.strip():
                        _d_v4s = extract_json_object(_raw_v4s)
                        if isinstance(_d_v4s, dict) and not apex_verify_guards.check_answer_format_gate(self.p.prompt, _d_v4s):
                            _j_v4s = json.dumps(_d_v4s, sort_keys=True, ensure_ascii=False)
                            _matched_rep = next(
                                (
                                    rk for rk in list(votes.keys())
                                    if (apex_verify_guards.answers_equivalent(rk, _j_v4s) if self.adaptive_consensus else rk == _j_v4s)
                                ),
                                _j_v4s,
                            )
                            votes[_matched_rep] += 1
                            weighted_votes[_matched_rep] = weighted_votes.get(_matched_rep, 0.0) + 1.0
                            evidence[f"v4-cross-{_idx_v4s}"] = ("", _matched_rep)

        ranked = sorted(
            votes.items(),
            key=lambda kv: (round(weighted_votes.get(kv[0], float(kv[1])), 6), kv[1]),
            reverse=True,
        )
        if (
            self.v4_enabled
            and len(ranked) >= 2
            and apex_v4_arena.classify_task_regime(self.p.prompt, "json") == "STRUCTURED_AUDIT"
        ):
            top_cands_json = [r_j for r_j, _ in ranked[:3]]
            merge_raw = await self.ask(
                "structured_merge",
                "EVIDENCE-VERIFIED UNION & PRUNE MERGER: Below are independent JSON audit/analysis candidates from distinct model families for <problem>.\n"
                + "\n\n".join(f"Candidate {ci+1}:\n{cj[:6500]}" for ci, cj in enumerate(top_cands_json))
                + "\n\nSynthesize ONE complete, strictly valid JSON object matching the exact schema requested in <problem> by:\n"
                "1) Keeping every concrete bug, contradiction, invariant break, or edge case backed by verifiable evidence in <problem>,\n"
                "2) Pruning speculative or unsupported false positives, and\n"
                "3) Preserving exact required field names and types. Output ONLY the final JSON object.",
                6144,
                512,
                effort="low",
            )
            merged_obj = extract_json_object(merge_raw)
            if isinstance(merged_obj, dict) and not apex_verify_guards.check_answer_format_gate(self.p.prompt, merged_obj):
                merged_str = json.dumps(merged_obj, sort_keys=True, ensure_ascii=False)
                self.trace.append(dict(stage="v4_structured_merge_hit"))
                return merged_str
        if len(ranked) > 1 and ranked[0][1] < ranked[1][1] + 2:
            top_a, top_b = ranked[0][0], ranked[1][0]
            src_a = next((s for s, r in evidence.values() if r == top_a), "")
            src_b = next((s for s, r in evidence.values() if r == top_b), "")
            if src_a and src_b:
                arb_raw = await self.ask(
                    "exec_arbiter",
                    "EXECUTABLE ARBITER: Two candidate Python programs produced different JSON answers.\n"
                    f"Candidate A ({ranked[0][1]} votes): {top_a}\n```python\n{src_a[:2600]}\n```\n"
                    f"Candidate B ({ranked[1][1]} votes): {top_b}\n```python\n{src_b[:2600]}\n```\n"
                    "Identify the exact mathematical/logic bug between A and B and write ONE concise, independent "
                    "exact verification Python 3 script (using fractions/decimal/50-digit mpmath/brute-force on small cases or exact DP; "
                    + apex_verify_guards.get_sandbox_package_guidance()
                    + ") that prints the true JSON object via json.dumps. Output Python code only.",
                    3072,
                    768,
                )
                arb_src, arb_data = await execute(arb_raw, "exec-arbiter")
                if arb_src and isinstance(arb_data, dict):
                    arb_json = json.dumps(arb_data, sort_keys=True, ensure_ascii=False)
                    _arb_match = (
                        top_a
                        if (arb_json == top_a or (self.adaptive_consensus and apex_verify_guards.answers_equivalent(arb_json, top_a)))
                        else (
                            top_b
                            if (arb_json == top_b or (self.adaptive_consensus and apex_verify_guards.answers_equivalent(arb_json, top_b)))
                            else ""
                        )
                    )
                    if _arb_match:
                        _picked_arb = apex_verify_guards.prefer_canonical_answer(_arb_match, arb_json) if self.adaptive_consensus else _arb_match
                        self.trace.append(dict(stage="exec_arbiter_hit", picked=_picked_arb))
                        await self._progress(f"[ApexSwarm · Exec Arbiter] Mechanical tie-break selected: {_picked_arb}\n")
                        return _picked_arb
            return await self.judge(ranked[0][0], ranked[1][0])
        return ranked[0][0]

    async def code(self, plans):
        kind = self.p.kind
        js = kind == "js"
        lang = "JavaScript" if js else "Python"
        ntests = max(3, self.lanes // 3) if (self.eco_4slot_cascade and self.lanes >= 4) else max(2, self.lanes // 3)
        nsol = max(2, self.lanes - ntests) if self.eco_4slot_cascade else (self.lanes - ntests)
        if js and not self.node:
            raise RuntimeError("Node is required for a JavaScript task")
        node = self.node if js else None
        sentinel = "APEX_TEST_COMPLETED"
        end = f"console.log('{sentinel}')" if js else f"print('{sentinel}')"
        gate = asyncio.Semaphore(4)

        _v4_regime = apex_v4_arena.classify_task_regime(self.p.prompt, kind) if self.v4_enabled else "DISCRETE_EXACT"
        cand_unsafe_imp: dict[str, bool] = {}

        def _sanitize_cand(c_str: str) -> str:
            if not c_str or js:
                return c_str
            cleaned, s_notes = apex_v4_arena.sanitize_python_candidate(c_str, self.p.prompt)
            cand_unsafe_imp[cleaned] = apex_v4_arena.has_unsafe_sandbox_imports(s_notes)
            return cleaned

        async def check_timed(candidate, suite):
            src = candidate + "\n\n" + suite + "\n" + end
            if not js and not self.v4_enabled and "from __future__ import annotations" not in candidate:
                src = "from __future__ import annotations\n" + src
            async with gate:
                # Measure pure sandbox execution time INSIDE gate (not semaphore queue wait!)
                t0_s = time.monotonic()
                proc = await asyncio.to_thread(apex_sandbox.execute, src, node=node)
                dt_ms = (time.monotonic() - t0_s) * 1000.0
            ok = proc.returncode == 0 and proc.stdout.rstrip().endswith(sentinel)
            return ok, proc.stderr, dt_ms

        stdio_public_ex = extract_stdio_examples(self.p.prompt) if not js else []

        async def check_stdio_example(candidate: str, inp_s: str, exp_s: str):
            async with gate:
                t0_s = time.monotonic()
                proc = await asyncio.to_thread(
                    apex_sandbox.execute, candidate, node=None, timeout=4, input_text=inp_s
                )
                dt_ms = (time.monotonic() - t0_s) * 1000.0
            if proc.returncode != 0:
                return False, proc.stderr or f"exit_code={proc.returncode}", dt_ms
            got_l = [ln.rstrip() for ln in proc.stdout.strip().splitlines()]
            exp_l = [ln.rstrip() for ln in exp_s.strip().splitlines()]
            if got_l != exp_l:
                return False, f"Expected stdout {exp_l!r}, got {got_l!r}", dt_ms
            return True, "", dt_ms

        async def check_detail(candidate, suite):
            ok, err, _ = await check_timed(candidate, suite)
            return ok, err

        async def check(candidate, suite):
            ok, _, _ = await check_timed(candidate, suite)
            return ok

        async def suite_is_valid(s):
            if not s or not s.strip():
                return False
            if not js and not is_valid_python_syntax(s):
                return False
            ok, err = await check_detail("", s)
            if ok or "SyntaxError" in err:
                return False
            return True

        _wave1_seeds: list = []
        _idea_seed_mod = None
        if (not js) and os.environ.get("APEX_IDEA_SEED", "1").strip().lower() not in ("0", "false", "no", "off"):
            try:
                from inkling_lab import idea_seed as _idea_seed_mod
                _seed_arch = _idea_seed_mod.detect_problem_archetype(self.p.prompt)
                if _seed_arch != _idea_seed_mod.ProblemArchetype.STANDARD:
                    _wave1_seeds = list(_idea_seed_mod.build_orthogonal_mechanism_seeds(self.p.prompt, _seed_arch, n_seeds=3))
            except Exception:
                _wave1_seeds = []
                _idea_seed_mod = None

        def _make_solver_coro(idx: int, bud: int, fast: bool, blackboard: str = "", effort_override: str | None = None):
            op_prefix = (blackboard + "\n\n") if blackboard else ""
            kw = {"effort": effort_override} if effort_override is not None else {}
            _p_override = self._photon_variant_prompt(idx, self.lanes)
            _z4_suf = "" if _p_override is not None else self._photon_zone4_suffix(idx, self.lanes)
            if _p_override is not None:
                kw["prompt_override"] = _p_override
            _instr = (
                op_prefix
                + "Implement the requested solution. Keep the code concise, clean, and complete "
                "(avoid verbose boilerplate or long comments so it never truncates). Deliver only the final source.\nPlan: "
                + plans[idx % len(plans)]
                + "\nCheck: "
                + ANGLES[idx % len(ANGLES)]
                + _z4_suf
            )
            if _wave1_seeds and _idea_seed_mod is not None and idx >= 1:
                _instr = _idea_seed_mod.inject_seed_into_solver_prompt(
                    _instr, _wave1_seeds[(idx - 1) % len(_wave1_seeds)]
                )
            return self.ask(
                "fast_solver" if fast else "solver",
                _instr,
                max(4608, bud + 3840),
                bud,
                **kw,
            )

        def _make_test_coro(idx: int):
            return self.ask(
                "blind_test",
                f"Write a short, rock-solid executable {lang} test snippet (15-35 lines max) APPENDED after the "
                "candidate implementation. Use its exact interface directly in the same scope. No solution "
                "implementation, imports of a solution file, logging, mock API, or test framework. Use "
                + (
                    "require('node:assert/strict')"
                    if js
                    else "top-level assert statements"
                )
                + f". Write 2-3 SMALL concrete examples whose expected answers are 100% certain by simple hand calculation. Focus: {ANGLES[(2 * idx + 1) % len(ANGLES)]}. Output code only.",
                3072,
                128,
            )

        prim_family = apex_verify_guards.model_family_key(str(self.model or ""))
        fast_family = apex_verify_guards.model_family_key(str(self.fast_model or "")) if self.fast_model else prim_family
        spec_family = apex_verify_guards.model_family_key(str(self.specialist_model or "")) if self.specialist_model else prim_family
        cand_family: dict[str, str] = {}
        cand_surprisal: dict[str, float] = {}
        suite_family: dict[str, str] = {}

        def _ingest_solvers(raw_list, buds, rows, cand_list, cand_trunc, cand_budget):
            for idx_s, raw_s in enumerate(raw_list):
                if not raw_s:
                    continue
                code_s = extract_code_block(raw_s, kind)
                if js:
                    code_s = re.sub(r"^\s*export\s+(?:default\s+)?", "", code_s, flags=re.M)
                elif code_s:
                    code_s = _sanitize_cand(code_s)
                if not code_s:
                    continue
                row_s = rows[idx_s] if idx_s < len(rows) else {}
                is_trunc = row_s.get("finish") == "length"
                bud_s = buds[idx_s]
                fam_s = apex_verify_guards.model_family_key(str(row_s.get("model") or self.model or ""))
                surp_s = float(row_s.get("surprisal") or 0.0)
                if code_s not in cand_trunc:
                    cand_list.append(code_s)
                    cand_trunc[code_s] = is_trunc
                    cand_budget[code_s] = bud_s
                    cand_votes[code_s] = 1
                    cand_family[code_s] = fam_s
                    cand_surprisal[code_s] = surp_s
                else:
                    cand_trunc[code_s] = cand_trunc[code_s] and is_trunc
                    cand_budget[code_s] = max(cand_budget[code_s], bud_s)
                    cand_votes[code_s] = cand_votes.get(code_s, 1) + 1
                    if surp_s > cand_surprisal.get(code_s, 0.0):
                        cand_surprisal[code_s] = surp_s

        def _expand_suites(raw_test_list, existing=None, family: str | None = None):
            seen = list(existing or [])
            sfam = family or prim_family
            for x in raw_test_list:
                if not x:
                    continue
                s = extract_code_block(x, kind)
                if not s:
                    continue
                parts = split_python_test_suite(s) if not js else [s]
                for part in parts:
                    if part:
                        suite_family.setdefault(part, sfam)
                        seen.append(part)
            return list(dict.fromkeys(s for s in seen if s))[:14]

        if not (
            (not self.parallel_specialist)
            and (not self.exclusive_swap)
            and self.skip_stage_a
            and self.fast_endpoint
            and self.fast_model
            and self.specialist_endpoint
            and self.specialist_model
            and not re.search(r"(?<![a-z0-9])(?:0\.5b|1\.5b|3b|4b|7b|8b|9b)(?![a-z0-9])", (self.fast_model or "").lower())
        ):
            await self.warm_prefix()
        candidates: list[str] = []
        cand_trunc: dict[str, bool] = {}
        cand_budget: dict[str, int] = {}
        cand_votes: dict[str, int] = {}
        specialist_cands: set[str] = set()
        suites: list[str] = []
        _specialist_sniper_ran = False
        _stage_a_has_perfect = False

        # ---- DIRECT DEEP WAVE (v0.2.0+: jev:strong_direct & no public stdio oracle -> 2 deep 24K lanes: Clean-Direct + PlanSearch, high tok/s, zero premature kill) ----
        _use_eco48_code = bool(self.eco_4slot_cascade and 4 <= self.lanes < 8)
        use_cascade = ((self.lanes >= 8 or self.fast_cascade_exit) and nsol >= 4) or _use_eco48_code
        _is_quant_sim = bool(self.v4_enabled and _v4_regime == "QUANTITATIVE_SIM")
        _saved_q_harnesses: list[str] = []
        if (self.skip_stage_a or _is_quant_sim) and len(stdio_public_ex) < 2:
            deep_n = 3 if _is_quant_sim else 2
            nt_direct = 3 if (self.exclusive_swap or _is_quant_sim) else min(2, max(2, ntests))
            deep_buds = [2048, 1536, 1280][:deep_n] if _is_quant_sim else [1536, 1280][:deep_n]
            _dw_eff = os.environ.get("APEX_DEEP_WAVE_EFFORT", "").strip().lower() or "medium"
            _par_ddw_spec = bool(self.parallel_specialist and self.specialist_endpoint and self.specialist_model)
            _par_ddw_acc = bool(self.v4_enabled and self.parallel_specialist and self.accent_endpoint and self.accent_model)
            _spec_note = f" + parallel specialist ({self.specialist_model})" if _par_ddw_spec else ""
            if _par_ddw_acc:
                _spec_note += f" + accent ({self.accent_model})"
            await self._progress(
                f"[ApexSwarm · Direct Deep Wave ({_v4_regime})] Clean-direct + PlanSearch ({deep_n}x {_dw_eff}) + {nt_direct} tests{_spec_note}...\n"
            )
            t0_direct = len(self.trace)
            _use_anchor = bool(_is_quant_sim and "muse" in (self.model or "").lower())
            _clean_instruction = (
                "Implement the complete requested solution cleanly and thoroughly using ONLY standard pure-Python deterministic modules "
                "(do NOT import `time`, `os`, `sys`, or `__future__`; write explicit `__init__` methods rather than `@dataclass`). "
                "Optimize the exact objective, constraints, safety, and active liveness/information-gain criteria specified in <problem>. "
                "Output ONLY the final executable code."
                if self.v4_enabled and not js
                else "Implement the complete requested solution cleanly and thoroughly. Output ONLY the final executable code."
            )
            _fast_is_strong_ddw = bool(
                self.fast_endpoint
                and self.fast_model
                and not bool(re.search(r"(?<![a-z0-9])(?:0\.5b|1\.5b|3b|4b|7b|8b|9b)(?![a-z0-9])", (self.fast_model or "").lower()))
            )
            _ddw_local_fast_triad = bool(
                (not self.parallel_specialist)
                and (not _is_quant_sim)
                and (not self.exclusive_swap)
                and _fast_is_strong_ddw
            )
            _ddw_local_quant_triad = bool(
                os.environ.get("APEX_LOCAL_QUANT_TRIBRAIN", "1").strip().lower() not in ("0", "false", "no", "off")
                and _is_quant_sim
                and (not js)
                and (not self.parallel_specialist)
                and (not self.exclusive_swap)
                and _fast_is_strong_ddw
                and bool(self.specialist_endpoint and self.specialist_model)
            )
            if _ddw_local_quant_triad:
                # Reduce concurrent Inkling lanes from 7 -> 4 (2 deep solvers + 1 harness + 1 test) so local M5 Max
                # never gets killed by _ddw_total_cap_s while gaining 3-family orthogonal diversity (Qwen4 + Qwen3.8 + Inkling)!
                deep_n = 2
                nt_direct = 1
                deep_buds = [2048, 1280]
            _local_quant_pre_harnesses: list[str] = []
            _local_quant_origin: dict[str, str] = {}
            _fast_ddw_raw = ""
            _tribrain_spec_tests_raw: list[str] = []
            _tribrain_prim_tests_raw: list[str] = []
            _tribrain_probe_used = False
            _tribrain_active = False
            if _ddw_local_fast_triad:
                try:
                    from inkling_lab import tribrain_cascade as _tbc
                    _tribrain_active = bool(
                        _tbc.is_tribrain_cascade_enabled()
                        and self.specialist_endpoint
                        and self.specialist_model
                        and fast_family != spec_family
                    )
                except Exception:
                    _tbc = None
                    _tribrain_active = False

                if _tribrain_active and _tbc is not None:
                    # Wave 1A (0 UMA contention): 2 diverse fast drafts + 1 blind test + 1 assertion-free stress probe (~3.5-10s)
                    await self._progress(
                        f"[ApexSwarm · Tri-Brain v6.1 Wave 1A] 2x {self.fast_model} drafts + blind test + stress probe (0 UMA contention)...\n"
                    )
                    _tb_probe_prompt = _tbc.build_stress_probe_prompt(lang, js)
                    _t_fd_0 = asyncio.create_task(
                        self.ask(
                            "fast_solver",
                            _clean_instruction,
                            5120,
                            0,
                            effort="none",
                            extra_req={"temperature": 0.1},
                        )
                    )
                    _t_fd_1 = asyncio.create_task(
                        self.ask(
                            "fast_solver",
                            _clean_instruction
                            + " Double-check every boundary condition, tie-break, empty input, and edge case in <problem>.",
                            5120,
                            0,
                            effort="none",
                            extra_req={"temperature": 0.35},
                        )
                    )
                    _t_fd_bt0 = asyncio.create_task(_make_test_coro(0))
                    _t_fd_probe = asyncio.create_task(
                        self.ask("diff_probe", _tb_probe_prompt, 2048, 0, effort="none")
                    )
                    d_test_tasks = [_t_fd_bt0]
                    await asyncio.gather(_t_fd_0, _t_fd_1, _t_fd_bt0, _t_fd_probe, return_exceptions=True)

                    _f_rows = [r for r in self.trace[t0_direct:] if r.get("stage") == "fast_solver"]
                    for _fi, _ft in enumerate((_t_fd_0, _t_fd_1)):
                        _raw_f = "" if (_ft.cancelled() or _ft.exception() is not None) else (_ft.result() or "")
                        _code_f = extract_code_block(_raw_f, kind)
                        if js and _code_f:
                            _code_f = re.sub(r"^\s*export\s+(?:default\s+)?", "", _code_f, flags=re.M)
                        elif _code_f:
                            _code_f = _sanitize_cand(_code_f)
                        if _code_f:
                            _f_trunc = bool(_fi < len(_f_rows) and _f_rows[_fi].get("finish") == "length")
                            if _code_f not in cand_trunc:
                                candidates.append(_code_f)
                                cand_trunc[_code_f] = _f_trunc
                                cand_budget[_code_f] = 1024
                                cand_votes[_code_f] = 1
                                cand_family[_code_f] = fast_family
                            else:
                                cand_trunc[_code_f] = cand_trunc[_code_f] and _f_trunc
                                cand_votes[_code_f] = cand_votes.get(_code_f, 1) + 1

                    _w1_fast_test_raws = [
                        ("" if (t.cancelled() or t.exception() is not None) else (t.result() or ""))
                        for t in d_test_tasks
                    ]
                    suites = _expand_suites(_w1_fast_test_raws, existing=suites, family=fast_family)

                    _tb_stress_probes: list[str] = []
                    _p_raw0 = "" if (_t_fd_probe.cancelled() or _t_fd_probe.exception() is not None) else (_t_fd_probe.result() or "")
                    _p_code0 = extract_code_block(_p_raw0, kind)
                    if _p_code0 and (js or is_valid_python_syntax(_p_code0)):
                        _tb_stress_probes.append(_p_code0)

                    # Wave 1B (0 UMA contention): 1 clean-room specialist solver + 1 orthogonal assertion-free stress probe (~7-15s)
                    await self._progress(
                        f"[ApexSwarm · Tri-Brain v6.1 Wave 1B] Clean-room {self.specialist_model} solver + orthogonal stress probe...\n"
                    )
                    _specialist_sniper_ran = True
                    _t0_w1s = len(self.trace)
                    _w1_spec_eff = self._specialist_effort(aggressive=True)
                    _w1_spec_raw = await self.ask(
                        "solver",
                        "Implement the complete requested solution cleanly and thoroughly from scratch, "
                        "adhering literally to every edge case in <problem>. Output ONLY the final executable code.",
                        8192,
                        0 if _w1_spec_eff == "none" else 896,
                        effort=_w1_spec_eff,
                        use_specialist=True,
                    )
                    _w1_spec_rows = [r for r in self.trace[_t0_w1s:] if r.get("specialist")]
                    _w1_spec_trunc = bool(_w1_spec_rows and _w1_spec_rows[-1].get("finish") == "length")
                    _w1_spec_code = extract_code_block(_w1_spec_raw, kind)
                    if js and _w1_spec_code:
                        _w1_spec_code = re.sub(r"^\s*export\s+(?:default\s+)?", "", _w1_spec_code, flags=re.M)
                    elif _w1_spec_code:
                        _w1_spec_code = _sanitize_cand(_w1_spec_code)
                    if _w1_spec_code:
                        specialist_cands.add(_w1_spec_code)
                        if _w1_spec_code not in cand_trunc:
                            candidates.append(_w1_spec_code)
                            cand_trunc[_w1_spec_code] = _w1_spec_trunc
                            cand_budget[_w1_spec_code] = 1536
                            cand_votes[_w1_spec_code] = 1
                            cand_family[_w1_spec_code] = spec_family
                        else:
                            cand_trunc[_w1_spec_code] = cand_trunc[_w1_spec_code] and _w1_spec_trunc
                            cand_budget[_w1_spec_code] = max(cand_budget[_w1_spec_code], 1536)
                            cand_votes[_w1_spec_code] = cand_votes.get(_w1_spec_code, 1) + 1

                    _w1_spec_probe_raw = await self.ask(
                        "diff_probe",
                        _tb_probe_prompt,
                        2048,
                        0,
                        effort="none",
                        use_specialist=True,
                    )
                    _p_code1 = extract_code_block(_w1_spec_probe_raw, kind)
                    if _p_code1 and (js or is_valid_python_syntax(_p_code1)) and _p_code1 not in _tb_stress_probes:
                        _tb_stress_probes.append(_p_code1)

                    # Wave 1 Differential Behavioral Stress Consensus Gate (0%-pass buggy-suite pruning + dual stress probes!)
                    _w1_fail_notes: list[str] = []
                    if len(candidates) >= 2 and (_tb_stress_probes or suites):
                        _w1_vflags = await asyncio.gather(*(suite_is_valid(s) for s in suites)) if suites else []
                        _w1_useful = [s for s, keep in zip(suites, _w1_vflags) if keep]

                        async def _w1_eval_cand(c_src: str) -> tuple[tuple[bool, ...], float, str]:
                            chk = await asyncio.gather(*(check_timed(c_src, s) for s in ["", *_w1_useful]))
                            vec = [bool(ok) for ok, _, _ in chk]
                            tot_ms = sum(ms for _, _, ms in chk)
                            first_e = next((_summarize_sandbox_error(err) for ok, err, _ in chk if (not ok) and err), "")
                            if stdio_public_ex:
                                st_res = await asyncio.gather(
                                    *(check_stdio_example(c_src, inp_s, exp_s) for inp_s, exp_s in stdio_public_ex)
                                )
                                vec.extend(bool(ok) for ok, _, _ in st_res)
                                tot_ms += sum(ms for _, _, ms in st_res)
                                if not first_e:
                                    first_e = next((err for ok, err, _ in st_res if (not ok) and err), "")
                            return tuple(vec), tot_ms, first_e

                        _w1_evals = list(await asyncio.gather(*(_w1_eval_cand(c) for c in candidates)))
                        _w1_vecs = [ev[0] for ev in _w1_evals]
                        _w1_ms = [ev[1] for ev in _w1_evals]
                        _w1_safe = [
                            (not apex_verify_guards.has_fatal_python_hygiene([] if js else apex_verify_guards.check_python_hygiene(c)))
                            and (js or not apex_v4_arena.has_unsafe_sandbox_imports(c))
                            for c in candidates
                        ]
                        for _ev in _w1_evals:
                            if _ev[2] and len(_w1_fail_notes) < 2:
                                _w1_fail_notes.append(f"Wave-1 suite failure: {_ev[2][:180]}")

                        _w1_diff = await _tbc.evaluate_differential_behavioral_consensus(
                            candidates=candidates,
                            vectors=_w1_vecs,
                            trunc_flags=[cand_trunc.get(c, False) for c in candidates],
                            cand_families=[cand_family.get(c, prim_family) for c in candidates],
                            cand_ms=_w1_ms,
                            n_suites=len(_w1_useful),
                            n_stdio=len(stdio_public_ex),
                            probes=_tb_stress_probes,
                            is_js=js,
                            node_bin=node,
                            sandbox_exec=apex_sandbox.execute,
                            gate=gate,
                            normalize_fn=_normalize_probe_output,
                            speed_tier_fn=_speed_tier,
                            safe_flags=_w1_safe,
                            family_priority=(prim_family, spec_family, fast_family),
                            min_non_error_cases=6,
                        )
                        self.trace.append(
                            dict(
                                stage="tribrain_wave1_gate",
                                closed=_w1_diff.can_close,
                                families=list(_w1_diff.families_agreed),
                                probes_matched=_w1_diff.probes_matched,
                                non_error_cases=_w1_diff.total_non_error_cases,
                                active_suites=_w1_diff.active_suites_passed,
                                reason=_w1_diff.reason,
                                divergence=_w1_diff.divergence_note[:240],
                            )
                        )
                        if _w1_diff.can_close:
                            _cand_w = candidates[_w1_diff.winner_idx]
                            self.matrix.append(
                                dict(
                                    stage="tribrain_wave1_fast_hit",
                                    suites=_w1_useful,
                                    candidates=list(candidates),
                                    vectors=_w1_vecs,
                                    truncated=[cand_trunc.get(c, False) for c in candidates],
                                    ranking=[_w1_diff.winner_idx, _w1_diff.partner_idx],
                                    families_agreed=list(_w1_diff.families_agreed),
                                    probes_matched=_w1_diff.probes_matched,
                                    non_error_cases=_w1_diff.total_non_error_cases,
                                )
                            )
                            await self._progress(
                                f"[ApexSwarm · Tri-Brain Wave-1 Differential Fast-Hit] {list(_w1_diff.families_agreed)} matched 100% across "
                                f"{_w1_diff.probes_matched} independent stress probe(s) ({_w1_diff.total_non_error_cases} non-error cases) -> instant close!\n"
                            )
                            return _cand_w
                        elif _w1_diff.divergence_note:
                            _w1_fail_notes.append(_w1_diff.divergence_note[:320])

                    # Wave 1 did not close -> escalate cleanly to Wave 2 (100% Inkling deep bandwidth + deep adversarial test!)
                    await self._progress(
                        f"[ApexSwarm · Tri-Brain Wave 2 Escalation] Escalating to deep {self.model} + deep adversarial test...\n"
                    )
                    _w2_hint = (
                        "\n\n[Non-anchoring Wave-1 edge-case diagnostics — pay special attention to these failure modes:]\n"
                        + "\n".join(f"- {n}" for n in _w1_fail_notes[:3])
                        if _w1_fail_notes
                        else ""
                    )
                    clean_direct_coro = self.ask(
                        "solver",
                        _clean_instruction + _w2_hint,
                        16384,
                        deep_buds[0],
                        effort=_dw_eff,
                    )
                    _ink_test_coro = self.ask(
                        "deep_blind_test",
                        f"Write a short, rock-solid executable {lang} deep adversarial test snippet (20-40 lines max) "
                        "APPENDED after the candidate implementation. Use its exact interface directly in the same scope. "
                        "No solution implementation, imports of a solution file, logging, mock API, or test framework. Use "
                        + ("require('node:assert/strict')" if js else "top-level assert statements")
                        + ". Target the hardest subtle edge cases, corner cases, and spec invariants whose expected answers "
                        "are 100% certain by hand calculation. Output code only.",
                        4096,
                        512,
                        effort="low",
                    )
                    d_sol_tasks = [asyncio.create_task(clean_direct_coro)]
                    d_test_tasks = [asyncio.create_task(_ink_test_coro)]
                else:
                    # Step A (0 UMA contention): fast clean draft + blind tests at 100% fast-brain GPU bandwidth (~15s)
                    _t_fd_draft = asyncio.create_task(
                        self.ask("fast_solver", _clean_instruction, 5120, 0, effort="none")
                    )
                    d_test_tasks = [asyncio.create_task(_make_test_coro(i)) for i in range(nt_direct)]
                    await asyncio.gather(_t_fd_draft, *d_test_tasks, return_exceptions=True)
                    _fast_ddw_raw = "" if (_t_fd_draft.cancelled() or _t_fd_draft.exception() is not None) else (_t_fd_draft.result() or "")
                    _fast_ddw_code = extract_code_block(_fast_ddw_raw, kind)
                    if js and _fast_ddw_code:
                        _fast_ddw_code = re.sub(r"^\s*export\s+(?:default\s+)?", "", _fast_ddw_code, flags=re.M)
                    elif _fast_ddw_code:
                        _fast_ddw_code = _sanitize_cand(_fast_ddw_code)
                    if _fast_ddw_code:
                        _f_rows = [r for r in self.trace[t0_direct:] if r.get("stage") == "fast_solver"]
                        _f_trunc = bool(_f_rows and _f_rows[-1].get("finish") == "length")
                        candidates.append(_fast_ddw_code)
                        cand_trunc[_fast_ddw_code] = _f_trunc
                        cand_budget[_fast_ddw_code] = 1024
                        cand_family[_fast_ddw_code] = fast_family
                    # Step B (0 UMA contention): 1 solo deep Inkling solver at 100% single-stream bandwidth!
                    clean_direct_coro = self.ask(
                        "solver",
                        _clean_instruction,
                        16384,
                        deep_buds[0],
                        effort=_dw_eff,
                    )
                    d_sol_tasks = [asyncio.create_task(clean_direct_coro)]
            elif _ddw_local_quant_triad:
                # Local Tri-Brain Quant-Sim Arena (v6.3): 0-UMA-contention sequential 3-family synthesis!
                # Wave 1A: 2x diverse Qwen4-35B solvers + 1x Qwen4 CVaR harness + 1x Qwen4 API smoke test (~14-20s)
                await self._progress(
                    f"[ApexSwarm · Local Tri-Brain Quant Wave 1A] 2x {self.fast_model} solvers + CVaR harness + smoke test (0 UMA contention)...\n"
                )
                _lq_q4_p0 = (
                    _clean_instruction
                    + " Focus on online parameter/regime identification, anti-lock-in safety, exact spec adherence, and zero hardcoded magic scale thresholds."
                )
                _lq_q4_p1 = (
                    "Design an orthogonal, mathematically principled, adaptive solution from scratch for <problem> "
                    "(pure deterministic Python stdlib only; no `time`, `os`, `sys`, or `__future__`; explicit `__init__`, no `@dataclass`). "
                    "Optimize worst-case tail/CVaR performance under unknown shifted hidden dynamics and adversarial regimes. Output ONLY executable code."
                )
                _lq_q4_res = await asyncio.gather(
                    self.ask("fast_solver", _lq_q4_p0, 8192, 0, effort="none", extra_req={"temperature": 0.15}),
                    self.ask("fast_solver", _lq_q4_p1, 8192, 0, effort="none", extra_req={"temperature": 0.40}),
                    self.ask("fast_quant_sim", apex_v4_arena.QUANT_HARNESS_PROMPT, 4096, 0, effort="none", extra_req={"temperature": 0.15}),
                    self.ask(
                        "fast_blind_test",
                        "Write a concise executable Python API smoke test (15-25 lines, top-level assert statements, NO imports of solution file, NO hand-guessed numerical constants) "
                        "appended after the candidate to verify exact class/function names, call signatures, JSON-decoded list inputs, return types/keys, and non-NaN execution on a small synthetic input. Output code only.",
                        2048, 0, effort="none", extra_req={"temperature": 0.1},
                    ),
                    return_exceptions=True,
                )
                _lq_q4_raws = [r if isinstance(r, str) else "" for r in _lq_q4_res]
                for _qi_idx, _qraw in enumerate(_lq_q4_raws[:2]):
                    _qc = extract_code_block(_qraw, kind)
                    if _qc:
                        _qc = _sanitize_cand(_qc)
                    if _qc and _qc not in candidates:
                        candidates.append(_qc)
                        cand_trunc[_qc] = False
                        cand_budget[_qc] = 1024
                        cand_family[_qc] = fast_family
                        _local_quant_origin[_qc] = f"{self.fast_model}#q4_{_qi_idx}"
                _qh_q4 = extract_code_block(_lq_q4_raws[2], "python")
                if _qh_q4 and is_valid_python_syntax(_qh_q4) and "APEX_QUANT_SCORES" in _qh_q4:
                    _qh_q4c, _ = apex_v4_arena.sanitize_python_candidate(_qh_q4, "")
                    _local_quant_pre_harnesses.append(_qh_q4c)
                if _lq_q4_raws[3]:
                    suites = _expand_suites([_lq_q4_raws[3]], existing=suites, family=fast_family)

                # Wave 1B: 1x clean-room Qwen3.8-27B coding specialist + 1x Qwen3.8 CVaR harness (0 UMA contention, ~18-26s)
                await self._progress(
                    f"[ApexSwarm · Local Tri-Brain Quant Wave 1B] Clean-room {self.specialist_model} solver + orthogonal CVaR harness...\n"
                )
                _lq_s_raw = ""
                _lq_sh_raw = ""
                try:
                    _lq_s_raw = await asyncio.wait_for(
                        self.ask(
                            "specialist_solver",
                            _clean_instruction,
                            10240, 0, effort="none", use_specialist=True, extra_req={"temperature": 0.15},
                        ),
                        timeout=75.0,
                    )
                except Exception:
                    _lq_s_raw = ""
                try:
                    _lq_sh_raw = await asyncio.wait_for(
                        self.ask(
                            "specialist_quant_sim",
                            apex_v4_arena.QUANT_HARNESS_PROMPT,
                            4096, 0, effort="none", use_specialist=True, extra_req={"temperature": 0.15},
                        ),
                        timeout=45.0,
                    )
                except Exception:
                    _lq_sh_raw = ""
                _sc_lq = extract_code_block(_lq_s_raw, kind)
                if _sc_lq:
                    _sc_lq = _sanitize_cand(_sc_lq)
                if _sc_lq:
                    specialist_cands.add(_sc_lq)
                    _local_quant_origin.setdefault(_sc_lq, f"{self.specialist_model}#spec0")
                    if _sc_lq not in candidates:
                        candidates.append(_sc_lq)
                        cand_trunc[_sc_lq] = False
                        cand_budget[_sc_lq] = 1536
                        cand_family[_sc_lq] = spec_family
                _qh_sp = extract_code_block(_lq_sh_raw, "python")
                if _qh_sp and is_valid_python_syntax(_qh_sp) and "APEX_QUANT_SCORES" in _qh_sp:
                    _qh_spc, _ = apex_v4_arena.sanitize_python_candidate(_qh_sp, "")
                    _local_quant_pre_harnesses.append(_qh_spc)

                # Fast 1-turn runtime smoke repair for any Wave 1A/1B candidate that throws a trivial API/KeyError crash
                if suites and candidates:
                    _sm_suite = suites[0]
                    _sm_valid = await suite_is_valid(_sm_suite)
                    if _sm_valid:
                        _rep_add: list[tuple[str, str, str]] = []
                        for _ci_c in list(candidates):
                            _ok_sm, _err_sm = await check_detail(_ci_c, _sm_suite)
                            if (not _ok_sm) and _err_sm and ("AssertionError" not in _err_sm):
                                _is_sp_c = _ci_c in specialist_cands
                                _rep_p = (
                                    f"Your candidate for <problem> raised a runtime exception on a basic API smoke check:\n"
                                    f"Error: {_err_sm[:380]}\n\n"
                                    f"Previous code:\n```python\n{_ci_c[:9000]}\n```\n"
                                    "Fix the exact runtime/key/attribute bug cleanly while preserving the full algorithm. Output ONLY executable Python code."
                                )
                                try:
                                    _rr = await asyncio.wait_for(
                                        self.ask(
                                            "specialist_runtime_repair" if _is_sp_c else "fast_runtime_repair",
                                            _rep_p,
                                            10240 if _is_sp_c else 8192,
                                            0,
                                            effort="none",
                                            use_specialist=_is_sp_c,
                                            extra_req={"temperature": 0.1},
                                        ),
                                        timeout=45.0,
                                    )
                                    _rc = extract_code_block(_rr, kind)
                                    if _rc:
                                        _rc = _sanitize_cand(_rc)
                                        _ok_r, _ = await check_detail(_rc, _sm_suite)
                                        if _ok_r and _rc not in candidates:
                                            _rep_add.append((_rc, cand_family.get(_ci_c, fast_family), _local_quant_origin.get(_ci_c, "repaired") + "_fix"))
                                except Exception:
                                    pass
                        for _rc, _rfam, _rorig in _rep_add:
                            candidates.append(_rc)
                            cand_trunc[_rc] = False
                            cand_budget[_rc] = 1280
                            cand_family[_rc] = _rfam
                            _local_quant_origin[_rc] = _rorig
                            if _rfam == spec_family:
                                specialist_cands.add(_rc)

                # Wave 1C: 1x solo deep Inkling-2-Mini solver at full single-stream bandwidth + 1x Inkling CVaR harness (~50-75s!)
                await self._progress(
                    f"[ApexSwarm · Local Tri-Brain Quant Wave 1C] Solo deep {self.model} + CVaR harness ({len(candidates)} prior Qwen4/Qwen3.8 candidates)...\n"
                )
                clean_direct_coro = self.ask(
                    "solver",
                    _clean_instruction,
                    16384,
                    1536,
                    effort=_dw_eff,
                )
                d_sol_tasks = [asyncio.create_task(clean_direct_coro)]
                d_test_tasks = []
            else:
                _ddw_arch_val = "general"
                if not js and _par_ddw_spec:
                    try:
                        from inkling_lab import sim_verify as _sv_ddw
                        _ddw_arch_obj, _ = _sv_ddw.classify_prompt_archetype(self.p.prompt)
                        _ddw_arch_val = _ddw_arch_obj.value
                    except Exception:
                        _ddw_arch_val = "general"
                _cheap_triad = resolve_cheap_orthogonal_ddw_lanes(
                    archetype_value=_ddw_arch_val,
                    primary_model=str(self.model or ""),
                    specialist_model=self.specialist_model,
                    fast_model=self.fast_model,
                    has_parallel_specialist=bool(_par_ddw_spec),
                    wave1_orth_model_env=os.environ.get("APEX_ORTHOGONAL_WAVE1_MODEL"),
                    enabled_env=os.environ.get("APEX_HARDCORE_CHEAP_TRIAD", "1"),
                )
                _anchor_extra = {"x_apex_anchor": True} if _use_anchor else {}
                if _cheap_triad["active"]:
                    _anchor_extra["temperature"] = 0.25
                clean_direct_coro = self.ask(
                    "solver",
                    _clean_instruction,
                    32768 if _use_anchor else (24576 if (self.parallel_specialist or _is_quant_sim) else 16384),
                    deep_buds[0],
                    effort="medium" if _use_anchor else _dw_eff,
                    extra_req=_anchor_extra or None,
                )
                # When Cheap Orthogonal Triad is active, run 1 clean direct=True medium Muse anchor
                # alongside archetype-matched multi-sample Beam + DS4.1-Flash + GLM-5.3-Flash-2!
                if _cheap_triad["active"]:
                    d_sol_tasks = [asyncio.create_task(clean_direct_coro)]
                else:
                    d_sol_tasks = [asyncio.create_task(clean_direct_coro)] + [
                        asyncio.create_task(_make_solver_coro(i, deep_buds[i], False, effort_override=_dw_eff))
                        for i in range(1, deep_n)
                    ]
                d_test_tasks = [asyncio.create_task(_make_test_coro(i)) for i in range(nt_direct)]
            d_spec_tasks: list[asyncio.Task] = []
            d_spec_task_families: list[str] = []
            if _par_ddw_spec:
                _specialist_sniper_ran = True
                _ddw_spec_eff = self._specialist_effort(
                    aggressive=(os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes"))
                )
                try:
                    _n_ddw_spec = max(1, min(3, int(os.environ.get("APEX_DDW_SPECIALISTS", "1") or "1")))
                except Exception:
                    _n_ddw_spec = 1
                _spec_prompts = [
                    "Implement the complete requested solution cleanly and thoroughly from scratch (pure deterministic stdlib only; no `time`/`os`/`__future__`), adhering literally to every edge case and environment constraint in <problem>. Output ONLY the final executable code.",
                    "Design an independent, mathematically principled, high-robustness implementation from scratch using an orthogonal strategy from naive heuristics (pure deterministic stdlib only; no `time`/`os`/`__future__`), optimizing both mean and worst-regime performance in <problem>. Output ONLY the final executable code.",
                    "Write a rigorously verified, edge-case-proof implementation from first principles with clean defensive numerical stability and zero extraneous imports. Output ONLY the final executable code.",
                ]
                if "_cheap_triad" not in locals():
                    _ddw_arch_val = "general"
                    _cheap_triad = {"active": False, "specialist_effort": None, "specialist_samples": 1, "extra_lanes": []}
                _n_spec_to_run = int(_cheap_triad.get("specialist_samples", 1)) if _cheap_triad["active"] else _n_ddw_spec
                _beam_temps = (0.20, 0.28, 0.35)
                for _si in range(_n_spec_to_run):
                    if _cheap_triad["active"] and _cheap_triad["specialist_effort"]:
                        _slot_eff = _cheap_triad["specialist_effort"]
                    else:
                        _slot_eff = (
                            ("low" if _si == 0 else "medium")
                            if (_is_quant_sim and "beam" in str(self.specialist_model or "").lower())
                            else _ddw_spec_eff
                        )
                    _sp_instr = "" if _cheap_triad["active"] else _spec_prompts[_si % len(_spec_prompts)]
                    if (not _cheap_triad["active"]) and _wave1_seeds and _idea_seed_mod is not None and _si >= 1:
                        _sp_instr = _idea_seed_mod.inject_seed_into_solver_prompt(
                            _sp_instr, _wave1_seeds[(_si + 1) % len(_wave1_seeds)]
                        )
                    d_spec_tasks.append(
                        asyncio.create_task(
                            self.ask(
                                "solver",
                                _sp_instr,
                                24576 if _is_quant_sim else 16384,
                                0 if _slot_eff == "none" else 1280,
                                direct=bool(_cheap_triad["active"]),
                                effort=_slot_eff,
                                use_specialist=True,
                                extra_req={"temperature": _beam_temps[_si % len(_beam_temps)]} if _cheap_triad["active"] else None,
                                system_override=_CLEAN_DIRECT_STDLIB_SYS if _cheap_triad["active"] else None,
                            )
                        )
                    )
                    d_spec_task_families.append(f"{self.specialist_model or 'specialist'}#{_si}")
                if _cheap_triad["active"] and _cheap_triad["extra_lanes"]:
                    for _cl in _cheap_triad["extra_lanes"]:
                        _cl_ep = (self.fast_endpoint or self.endpoint) if _cl["use_fast"] else (self.specialist_endpoint or self.endpoint)
                        d_spec_tasks.append(
                            asyncio.create_task(
                                self.ask(
                                    "solver",
                                    _cl["prompt"],
                                    int(_cl["max_tokens"]),
                                    1024,
                                    direct=bool(_cl.get("direct", False)),
                                    effort=_cl["effort"],
                                    model_override=_cl["model"],
                                    endpoint_override=_cl_ep,
                                    extra_req=_cl["extra_req"],
                                    system_override=_cl.get("system_override"),
                                )
                            )
                        )
                        d_spec_task_families.append(str(_cl.get("role") or _cl["model"]))
                    self.trace.append(
                        dict(
                            stage="cheap_orthogonal_triad_wave1",
                            archetype=_ddw_arch_val,
                            lanes=[x["model"] for x in _cheap_triad["extra_lanes"]],
                            specialist_effort=_cheap_triad["specialist_effort"],
                        )
                    )
            if _par_ddw_acc:
                _n_acc = 2 if _is_quant_sim else 1
                _acc_prompts = [
                    "Design a mathematically sound, non-stationary & adversarial-robust implementation from first principles for <problem> (pure deterministic Python stdlib only; never import `time`, `os`, `sys`, or `__future__`). Explicitly guard against regime shifts, false positives on healthy confounders, and lock-in states. Output ONLY the final executable code.",
                    "Implement an orthogonal game-theoretic / Bayesian state-estimation solution for <problem> (pure deterministic stdlib only; explicit `__init__`, no `@dataclass` or `__future__`), optimizing worst-case multi-world payoff and strict constraint satisfaction. Output ONLY the final executable code.",
                ]
                for _ai in range(_n_acc):
                    d_spec_tasks.append(
                        asyncio.create_task(
                            self.ask(
                                "solver",
                                _acc_prompts[_ai % len(_acc_prompts)],
                                20480,
                                1024,
                                effort="low",
                                use_accent=True,
                            )
                        )
                    )
            if _is_quant_sim and self.arbiter_model:
                d_spec_tasks.append(
                    asyncio.create_task(
                        self.ask(
                            "solver",
                            "Derive the exact mathematical/statistical formulation required by <problem> and implement a clean, bug-free, deterministic stdlib solution (no `time`/`os`/`__future__`). Output ONLY the final executable code.",
                            20480,
                            1024,
                            effort="low",
                            model_override=self.arbiter_model,
                        )
                    )
                )
            d_quant_tasks: list[asyncio.Task] = []
            if _is_quant_sim and not js:
                d_quant_tasks.append(
                    asyncio.create_task(
                        self.ask("quant_sim", apex_v4_arena.QUANT_HARNESS_PROMPT, 4096, 256, effort="low")
                    )
                )
                if _par_ddw_spec and (locals().get("_cheap_triad") or {}).get("active"):
                    # 2nd orthogonal multi-world CVaR stress harness from specialist (~$0.0005, prevents single-family sim bias!)
                    d_quant_tasks.append(
                        asyncio.create_task(
                            self.ask(
                                "quant_sim",
                                apex_v4_arena.QUANT_HARNESS_PROMPT,
                                4096,
                                256,
                                effort="low",
                                use_specialist=True,
                            )
                        )
                    )
                    # 3rd orthogonal continuous harness from cheap GLM-5.3-Flash-2 (~$0.0004!)
                    d_quant_tasks.append(
                        asyncio.create_task(
                            self.ask(
                                "quant_sim",
                                apex_v4_arena.QUANT_HARNESS_PROMPT,
                                4096,
                                256,
                                effort="low",
                                model_override="glm-5-3-flash-2",
                                endpoint_override=self.specialist_endpoint or self.endpoint,
                                extra_req={"x_apex_direct_primary": True},
                            )
                        )
                    )
                if self.arbiter_model:
                    d_quant_tasks.append(
                        asyncio.create_task(
                            self.ask(
                                "quant_sim",
                                apex_v4_arena.QUANT_HARNESS_PROMPT,
                                4096,
                                256,
                                effort="low",
                                model_override=self.arbiter_model,
                            )
                        )
                    )
            p_dsol, p_dtest = set(d_sol_tasks), set(d_test_tasks)
            p_dspec = set(d_spec_tasks)
            p_dquant = set(d_quant_tasks)
            done_dsol = done_dtest = 0
            _ddw_t0 = time.monotonic()
            _ddw_total_cap_s = 120.0 if _ddw_local_quant_triad else (115.0 if (_is_quant_sim or (locals().get("_cheap_triad") or {}).get("active")) else 100.0)
            while (p_dsol and done_dsol < 1) or (p_dtest and done_dtest < nt_direct):
                _rem_wall = _ddw_total_cap_s - (time.monotonic() - _ddw_t0)
                if _rem_wall <= 0.5:
                    break
                done_d, _ = await asyncio.wait(
                    p_dsol | p_dtest | p_dspec | p_dquant,
                    timeout=_rem_wall,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done_d:
                    break
                for t in done_d:
                    if t in p_dsol:
                        p_dsol.remove(t)
                        _r_txt = "" if (t.cancelled() or t.exception() is not None) else (t.result() or "")
                        if extract_code_block(_r_txt, kind) or (len(_r_txt.strip()) >= 80):
                            done_dsol += 1
                    elif t in p_dtest:
                        p_dtest.remove(t)
                        done_dtest += 1
                    elif t in p_dspec:
                        p_dspec.remove(t)
                    elif t in p_dquant:
                        p_dquant.remove(t)
            rem_d = p_dsol | p_dtest | p_dspec | p_dquant
            if rem_d:
                _rem_wall = max(1.0, _ddw_total_cap_s - (time.monotonic() - _ddw_t0))
                _, rem_d = await asyncio.wait(rem_d, timeout=_rem_wall)
                for t in rem_d:
                    t.cancel()
                if rem_d:
                    await asyncio.gather(*rem_d, return_exceptions=True)

            def _dval(t):
                if t.cancelled():
                    return ""
                exc = t.exception()
                return "" if exc is not None else t.result()

            direct_rows = [r for r in self.trace[t0_direct:] if r.get("stage") == "solver" and r.get("model") == self.model]
            _ingest_solvers([_dval(t) for t in d_sol_tasks], deep_buds, direct_rows, candidates, cand_trunc, cand_budget)
            _cand_origin_model: dict[str, str] = {c: _local_quant_origin.get(c, str(self.model or "primary")) for c in candidates}
            if d_spec_tasks:
                for _sti, _st in enumerate(d_spec_tasks):
                    _s_raw = _dval(_st)
                    _s_code = extract_code_block(_s_raw, kind)
                    if js and _s_code:
                        _s_code = re.sub(r"^\s*export\s+(?:default\s+)?", "", _s_code, flags=re.M)
                    elif _s_code:
                        _s_code = _sanitize_cand(_s_code)
                    if _s_code:
                        specialist_cands.add(_s_code)
                        _st_fam = d_spec_task_families[_sti] if _sti < len(d_spec_task_families) else str(self.specialist_model or "specialist")
                        _cand_origin_model.setdefault(_s_code, _st_fam)
                        if _s_code not in candidates:
                            candidates.append(_s_code)
                            cand_trunc[_s_code] = False
                            cand_budget[_s_code] = 1536
                        else:
                            cand_budget[_s_code] = max(cand_budget[_s_code], 1536)
            suites = _expand_suites([_dval(t) for t in d_test_tasks], existing=suites, family=prim_family)

            # V4 QUANTITATIVE PAYOFF ARENA (replaces binary fast-hit on continuous/stochastic/Byzantine tasks!)
            if _is_quant_sim and candidates and not js:
                _dv_flags_q = await asyncio.gather(*(suite_is_valid(s) for s in suites)) if suites else []
                _q_useful = [s for s, keep in zip(suites, _dv_flags_q) if keep]

                async def _q_vec(c_src: str) -> tuple[bool, ...]:
                    chk = await asyncio.gather(*(check_detail(c_src, s) for s in ["", *_q_useful]))
                    return tuple(bool(ok) for ok, _ in chk)

                _q_vecs = list(await asyncio.gather(*(_q_vec(c) for c in candidates)))
                if _ddw_local_quant_triad and _q_useful and len(candidates) >= 2:
                    # Prune degenerate 0%-pass blind tests so 1 hand-calc test typo never disqualifies all 3 families!
                    _keep_q_idx = [
                        si for si in range(len(_q_useful))
                        if any(len(v) > si + 1 and v[si + 1] for v in _q_vecs)
                    ]
                    if len(_keep_q_idx) < len(_q_useful):
                        _q_useful = [_q_useful[si] for si in _keep_q_idx]
                        _q_vecs = [tuple([v[0], *[v[si + 1] for si in _keep_q_idx]]) if v else v for v in _q_vecs]
                _q_harnesses = list(_local_quant_pre_harnesses)
                _saved_q_harnesses.extend(_local_quant_pre_harnesses)
                for _qt in d_quant_tasks:
                    _qh_code = extract_code_block(_dval(_qt), "python")
                    if _qh_code and is_valid_python_syntax(_qh_code) and "APEX_QUANT_SCORES" in _qh_code:
                        _qh_clean, _ = apex_v4_arena.sanitize_python_candidate(_qh_code, "")
                        _q_harnesses.append(_qh_clean)
                        _saved_q_harnesses.append(_qh_clean)

                async def _eval_quant_harness_raw(c_src: str, h_src: str) -> tuple[float | None, list[float]]:
                    full_q_src = c_src + "\n\n" + h_src
                    async with gate:
                        proc = await asyncio.to_thread(apex_sandbox.execute, full_q_src, node=None, timeout=10)
                    if proc.returncode != 0:
                        return None, []
                    m_sc = re.search(r"APEX_QUANT_SCORES:\s*(\[[^\]]+\])", proc.stdout)
                    if not m_sc:
                        return None, []
                    try:
                        arr = json.loads(m_sc.group(1))
                        if isinstance(arr, list) and arr:
                            clamped = [max(0.0, min(1.0, float(x))) for x in arr]
                            return apex_v4_arena.compute_maximin_cvar_score(clamped), clamped
                    except Exception:
                        pass
                    return None, []

                cand_cvar: list[float] = [0.0 for _ in candidates]
                cand_world_scores: list[list[float]] = [[] for _ in candidates]
                _valid_q_harnesses: list[str] = []
                valid_harnesses_used = 0
                for _hs in _q_harnesses:
                    h_raw = await asyncio.gather(*(_eval_quant_harness_raw(c, _hs) for c in candidates))
                    h_scores = [x[0] for x in h_raw]
                    h_vecs = [x[1] for x in h_raw]
                    valid_vals = [v for v in h_scores if v is not None and v > -1e8]
                    if len(valid_vals) >= 2 and (max(valid_vals) - min(valid_vals) > 1e-4):
                        valid_harnesses_used += 1
                        _valid_q_harnesses.append(_hs)
                        _wlen = max((len(v) for v in h_vecs if v), default=0)
                        vmin, vmax = min(valid_vals), max(valid_vals)
                        span = max(1e-6, vmax - vmin)
                        for ci, sc in enumerate(h_scores):
                            if sc is not None and sc > -1e8:
                                cand_cvar[ci] += (sc - vmin) / span
                                cand_world_scores[ci].extend(h_vecs[ci] if len(h_vecs[ci]) == _wlen else [0.0] * _wlen)
                            else:
                                cand_cvar[ci] -= 0.5
                                cand_world_scores[ci].extend([0.0] * _wlen)

                _is_blind_dyn_q = False
                try:
                    from inkling_lab import sim_verify as _sv_q
                    _is_blind_dyn_q = _sv_q.is_blind_unknown_dynamics(self.p.prompt)
                except Exception:
                    _is_blind_dyn_q = False
                _prefer_prim_q = os.environ.get("APEX_CROSS_FAMILY_PREFER", "specialist").strip().lower() == "primary"
                viable_q = [
                    i for i in range(len(candidates))
                    if _q_vecs[i] and _q_vecs[i][0] and not cand_trunc.get(candidates[i], False)
                ]
                if viable_q:
                    def _q_rank_key(i: int):
                        c_s = candidates[i]
                        v_s = _q_vecs[i]
                        pass_frac = (sum(v_s[1:]) / max(1, len(v_s) - 1)) if len(v_s) > 1 else 1.0
                        fam_pref = (c_s not in specialist_cands) if _prefer_prim_q else (c_s in specialist_cands)
                        # On blind unknown-physics problems, do NOT let 1 noisy Muse unit test disqualify a strong
                        # orthogonal candidate (GLM-5.3-Flash-2 / DS4.1-Flash / Beam-501B); gate on pass_frac >= 0.50!
                        if _is_blind_dyn_q:
                            return (
                                not cand_unsafe_imp.get(c_s, False),
                                pass_frac >= 0.50,
                                round(cand_cvar[i], 3),
                                round(pass_frac, 2),
                                cand_budget.get(c_s, 0),
                                -i,
                            )
                        return (
                            not cand_unsafe_imp.get(c_s, False),
                            round(pass_frac, 2),
                            round(cand_cvar[i], 4),
                            fam_pref,
                            cand_budget.get(c_s, 0),
                            -i,
                        )

                    q_ranked = sorted(viable_q, key=_q_rank_key, reverse=True)
                    top_q = q_ranked[0]
                    top_pass_frac = (sum(_q_vecs[top_q][1:]) / max(1, len(_q_vecs[top_q]) - 1)) if len(_q_vecs[top_q]) > 1 else 1.0
                    _cheap_triad_active_q = bool((locals().get("_cheap_triad") or {}).get("active"))
                    _can_close_q = (
                        (len(_q_vecs[top_q]) >= 2 and top_pass_frac >= 0.999 and valid_harnesses_used >= 1)
                        or (_is_blind_dyn_q and _cheap_triad_active_q and len(viable_q) >= 1)
                        or (_ddw_local_quant_triad and len(viable_q) >= 1)
                    )
                    if _can_close_q:
                        chosen_q = top_q
                        _cvar_gap = (
                            abs(cand_cvar[q_ranked[0]] - cand_cvar[q_ranked[1]])
                            if len(q_ranked) >= 2
                            else 1.0
                        )
                        # When multi-world CVaR harnesses are missing/flat OR near-tied (< 0.25 gap), run 1 cheap
                        # orthogonal multi-family finalist tournament (top 2 overall + 1 per distinct family)!
                        _need_referee = (
                            len(q_ranked) >= 2
                            and candidates[q_ranked[0]] != candidates[q_ranked[1]]
                            and (
                                valid_harnesses_used == 0
                                or _ddw_local_quant_triad
                                or (
                                    _cvar_gap < 0.25
                                    and (
                                        _is_blind_dyn_q
                                        or sum(_q_vecs[q_ranked[1]][1:]) >= sum(_q_vecs[q_ranked[0]][1:])
                                    )
                                )
                            )
                        )
                        if _need_referee:
                            _safe_q_ranked = [idx for idx in q_ranked if not cand_unsafe_imp.get(candidates[idx], False)] or list(q_ranked)
                            _max_fin = 3 if _ddw_local_quant_triad else 5
                            _max_chars_fin = 5500 if _ddw_local_quant_triad else 14000
                            _finalists: list[int] = []
                            _seen_fams: set[str] = set()
                            for _qi in _safe_q_ranked:
                                _fam_tag = _cand_origin_model.get(candidates[_qi], f"cand_{_qi}").split("#")[0]
                                if _fam_tag not in _seen_fams:
                                    _seen_fams.add(_fam_tag)
                                    _finalists.append(_qi)
                                if len(_finalists) >= _max_fin:
                                    break
                            for _qi in _safe_q_ranked:
                                if _qi not in _finalists and len(_finalists) < min(2, len(_safe_q_ranked)):
                                    _finalists.append(_qi)
                            _letters = ["A", "B", "C", "D", "E"][:len(_finalists)]
                            _stats_str = " | ".join(
                                f"{L}: tests={sum(_q_vecs[idx][1:])}/{max(0, len(_q_vecs[idx])-1)}, cvar={cand_cvar[idx]:.3f}"
                                for L, idx in zip(_letters, _finalists)
                            )
                            _blocks_str = "\n\n".join(
                                f"=== FINALIST {L} ===\n```python\n{candidates[idx][:_max_chars_fin]}\n```"
                                for L, idx in zip(_letters, _finalists)
                            )
                            _orth_ref_model = None
                            _orth_ref_ep = None
                            _orth_ref_extra = None
                            if _cheap_triad_active_q and self.specialist_endpoint:
                                _orth_ref_model = "glm-5-3-flash-2"
                                _orth_ref_ep = self.specialist_endpoint
                                _orth_ref_extra = {"x_apex_direct_primary": True, "temperature": 0.1}
                            try:
                                ref_raw = await asyncio.wait_for(
                                    self.ask(
                                        "quant_referee",
                                        f"QUANTITATIVE & SPEC INVARIANT TOURNAMENT REFEREE: Compare Finalists {', '.join(_letters)} for <problem>.\n"
                                        f"Arena stats -> {_stats_str}.\n"
                                        "Evaluate strictly against <problem>:\n"
                                        "1) Clean standalone Python execution with zero forbidden imports (`time`, `os`, `sys`, `hashlib`, `numpy`, `__future__`),\n"
                                        "2) Exact adherence to every signature, return type, and formal invariant/liveness/optimality criterion in <problem>,\n"
                                        "3) Superior ADAPTIVE mathematical rigor under unknown/shifted hidden parameters & structural breaks: strongly penalize passive/over-throttling heuristics, hardcoded magic thresholds, or fragile unregularized parametric fits; reward online parameter/delay/regime estimation, well-calibrated probabilities, anti-lock-in safety WITH high throughput/profit, and verified worst-case fault tolerance.\n\n"
                                        f"{_blocks_str}\n\n"
                                        f"Reply with ONLY a single letter ({'/'.join(_letters)}) on the final line.",
                                        1536,
                                        384,
                                        effort="low",
                                        model_override=_orth_ref_model,
                                        endpoint_override=_orth_ref_ep,
                                        extra_req=_orth_ref_extra,
                                    ),
                                    timeout=55.0,
                                )
                            except Exception:
                                ref_raw = ""
                            _pat = r"\b([" + "".join(_letters) + r"])\b"
                            m_pick = re.findall(_pat, (ref_raw or "").strip()[-40:])
                            if m_pick and m_pick[-1] in _letters:
                                chosen_q = _finalists[_letters.index(m_pick[-1])]
                        # Phase 2: Monotonic Multi-Family Idea Crossover (A (+) B > max(A, B))
                        # Pairs Spine A with the orthogonal-family Partner B maximizing Complementary World-Gain,
                        # synthesizes ONE surgical child, and promotes STRICTLY iff it beats BOTH parents with zero tail regression!
                        _final_q_code = candidates[chosen_q]
                        _xover_enabled = os.environ.get("APEX_CROSS_FAMILY_CROSSOVER", "1").strip().lower() not in ("0", "false", "no", "off")
                        if _xover_enabled and valid_harnesses_used >= 1 and len(viable_q) >= 2 and not self.dmtd.in_reserve_window():
                            _orig_list = [_cand_origin_model.get(c, str(self.model or "primary")) for c in candidates]
                            _xpair = apex_v4_arena.select_complementary_crossover_partner(
                                chosen_idx=chosen_q,
                                viable_indices=viable_q,
                                origin_models=_orig_list,
                                cand_world_vectors=cand_world_scores,
                                unit_vecs=_q_vecs,
                                min_comp_gain=0.08,
                            )
                            if _xpair is not None:
                                _pidx = int(_xpair["partner_idx"])
                                _xprompt = apex_v4_arena.build_mechanism_crossover_prompt(
                                    spine_code=candidates[chosen_q],
                                    partner_code=candidates[_pidx],
                                    spine_family=_xpair["spine_family"],
                                    partner_family=_xpair["partner_family"],
                                    weak_worlds=_xpair["weak_worlds"],
                                    spine_cvar=cand_cvar[chosen_q],
                                    partner_cvar=cand_cvar[_pidx],
                                )
                                _x_model_ov = None
                                _x_ep_ov = None
                                _x_extra = {"temperature": 0.2}
                                _x_use_spec = False
                                if _cheap_triad_active_q and self.specialist_endpoint:
                                    # Prefer a cheap 3rd/fast reasoning synthesizer (Beam low or GLM-5.3-Flash-2)
                                    if _xpair["spine_family"] != "glm" and _xpair["partner_family"] != "glm":
                                        _x_model_ov = "glm-5-3-flash-2"
                                        _x_ep_ov = self.specialist_endpoint
                                        _x_extra = {"x_apex_direct_primary": True, "temperature": 0.2}
                                    else:
                                        _x_use_spec = True
                                elif self.specialist_endpoint and self.specialist_model:
                                    _x_use_spec = True
                                try:
                                    _xraw = await asyncio.wait_for(
                                        self.ask(
                                            "solver",
                                            _xprompt,
                                            16384,
                                            1024,
                                            effort="low",
                                            use_specialist=_x_use_spec,
                                            model_override=_x_model_ov,
                                            endpoint_override=_x_ep_ov,
                                            extra_req=_x_extra,
                                        ),
                                        timeout=55.0,
                                    )
                                    _xcode = extract_code_block(_xraw, kind)
                                    if _xcode and not js:
                                        _xcode = _sanitize_cand(_xcode)
                                    if _xcode and _xcode != candidates[chosen_q] and _xcode != candidates[_pidx]:
                                        _xvec = await _q_vec(_xcode)
                                        _xunsafe = apex_v4_arena.has_forbidden_sandbox_import(_xcode) if hasattr(apex_v4_arena, "has_forbidden_sandbox_import") else False
                                        _xworlds: list[float] = []
                                        for _vhs in _valid_q_harnesses:
                                            _xsc, _xw = await _eval_quant_harness_raw(_xcode, _vhs)
                                            _wlen_ref = len(cand_world_scores[chosen_q]) // max(1, len(_valid_q_harnesses))
                                            _xworlds.extend(_xw if (_xsc is not None and len(_xw) == _wlen_ref) else [0.0] * _wlen_ref)
                                        _x_ok, _x_reason, _x_cvar = apex_v4_arena.should_promote_crossover_child(
                                            child_syntax_ok=bool(_xvec and _xvec[0]),
                                            child_unsafe=bool(_xunsafe),
                                            child_unit_passes=sum(_xvec[1:]) if len(_xvec) > 1 else 0,
                                            parent_a_unit_passes=sum(_q_vecs[chosen_q][1:]) if len(_q_vecs[chosen_q]) > 1 else 0,
                                            child_worlds=_xworlds,
                                            parent_a_worlds=cand_world_scores[chosen_q],
                                            parent_b_worlds=cand_world_scores[_pidx],
                                            min_cvar_gain=0.06,
                                            max_tail_drop=0.0,
                                        )
                                        self.trace.append(
                                            dict(
                                                stage="v4_idea_crossover",
                                                promoted=_x_ok,
                                                reason=_x_reason,
                                                spine_family=_xpair["spine_family"],
                                                partner_family=_xpair["partner_family"],
                                                comp_gain=_xpair["comp_gain"],
                                                child_cvar=round(_x_cvar, 4),
                                            )
                                        )
                                        if _x_ok:
                                            _final_q_code = _xcode
                                            await self._progress(
                                                f"[ApexSwarm · Idea Crossover A(+)B] Promoted {_xpair['spine_family']}(+){_xpair['partner_family']} ({_x_reason})!\n"
                                            )
                                except Exception as _xexc:
                                    self.trace.append(dict(stage="v4_idea_crossover_err", error=str(_xexc)[:140]))

                        self.matrix.append(
                            dict(
                                stage="v4_quantitative_arena",
                                suites=_q_useful,
                                candidates=list(candidates),
                                vectors=_q_vecs,
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=q_ranked,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · v4 Quantitative Arena] Selected finalist #{chosen_q} across {len(viable_q)} viable Tri-Family candidates (harnesses={valid_harnesses_used})!\n"
                        )
                        return _final_q_code

            # Post-Wave-2 Local Tri-Brain Differential Consensus Fast-Hit (closes immediately after Inkling Wave 2!)
            if (not _is_quant_sim) and _tribrain_active and (_tbc is not None) and len(candidates) >= 2:
                _w2_vflags = await asyncio.gather(*(suite_is_valid(s) for s in suites)) if suites else []
                _w2_useful = [s for s, keep in zip(suites, _w2_vflags) if keep]

                async def _w2_eval_cand(c_src: str) -> tuple[tuple[bool, ...], float]:
                    chk = await asyncio.gather(*(check_timed(c_src, s) for s in ["", *_w2_useful]))
                    vec = [bool(ok) for ok, _, _ in chk]
                    tot_ms = sum(ms for _, _, ms in chk)
                    if stdio_public_ex:
                        st_res = await asyncio.gather(
                            *(check_stdio_example(c_src, inp_s, exp_s) for inp_s, exp_s in stdio_public_ex)
                        )
                        vec.extend(bool(ok) for ok, _, _ in st_res)
                        tot_ms += sum(ms for _, _, ms in st_res)
                    return tuple(vec), tot_ms

                _w2_evals = list(await asyncio.gather(*(_w2_eval_cand(c) for c in candidates)))
                _w2_vecs = [ev[0] for ev in _w2_evals]
                _w2_ms = [ev[1] for ev in _w2_evals]
                _w2_safe = [
                    (not apex_verify_guards.has_fatal_python_hygiene([] if js else apex_verify_guards.check_python_hygiene(c)))
                    and (js or not apex_v4_arena.has_unsafe_sandbox_imports(c))
                    for c in candidates
                ]
                _w2_probes = locals().get("_tb_stress_probes") or []
                _w2_diff = await _tbc.evaluate_differential_behavioral_consensus(
                    candidates=candidates,
                    vectors=_w2_vecs,
                    trunc_flags=[cand_trunc.get(c, False) for c in candidates],
                    cand_families=[cand_family.get(c, prim_family) for c in candidates],
                    cand_ms=_w2_ms,
                    n_suites=len(_w2_useful),
                    n_stdio=len(stdio_public_ex),
                    probes=_w2_probes,
                    is_js=js,
                    node_bin=node,
                    sandbox_exec=apex_sandbox.execute,
                    gate=gate,
                    normalize_fn=_normalize_probe_output,
                    speed_tier_fn=_speed_tier,
                    safe_flags=_w2_safe,
                    family_priority=(prim_family, spec_family, fast_family),
                    min_non_error_cases=6,
                )
                self.trace.append(
                    dict(
                        stage="tribrain_wave2_gate",
                        closed=_w2_diff.can_close,
                        families=list(_w2_diff.families_agreed),
                        probes_matched=_w2_diff.probes_matched,
                        non_error_cases=_w2_diff.total_non_error_cases,
                        active_suites=_w2_diff.active_suites_passed,
                        reason=_w2_diff.reason,
                        divergence=_w2_diff.divergence_note[:240],
                    )
                )
                if _w2_diff.can_close:
                    _cw2 = candidates[_w2_diff.winner_idx]
                    self.matrix.append(
                        dict(
                            stage="tribrain_wave2_fast_hit",
                            suites=_w2_useful,
                            candidates=list(candidates),
                            vectors=_w2_vecs,
                            truncated=[cand_trunc.get(c, False) for c in candidates],
                            ranking=[_w2_diff.winner_idx, _w2_diff.partner_idx],
                            families_agreed=list(_w2_diff.families_agreed),
                            probes_matched=_w2_diff.probes_matched,
                            non_error_cases=_w2_diff.total_non_error_cases,
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Tri-Brain Wave-2 Differential Fast-Hit] {list(_w2_diff.families_agreed)} matched 100% across "
                        f"{_w2_diff.probes_matched} stress probe(s) ({_w2_diff.total_non_error_cases} non-error cases) -> instant close!\n"
                    )
                    return _cw2

            # Parallel Cross-Family Fast-Hit right after Direct Deep Wave (DISCRETE_EXACT only!)
            if (not _is_quant_sim) and self.parallel_specialist and specialist_cands and candidates and suites:
                _ddw_aggr = os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
                _dv_flags = await asyncio.gather(*(suite_is_valid(s) for s in suites))
                _ddw_useful = [s for s, keep in zip(suites, _dv_flags) if keep]
                if (len(_ddw_useful) + len(stdio_public_ex)) >= 3:
                    async def _dvec_check(c_src: str) -> tuple[bool, ...]:
                        chk = await asyncio.gather(*(check_detail(c_src, s) for s in ["", *_ddw_useful]))
                        vec = [bool(ok) for ok, _ in chk]
                        if stdio_public_ex:
                            st_res = await asyncio.gather(
                                *(check_stdio_example(c_src, inp_s, exp_s) for inp_s, exp_s in stdio_public_ex)
                            )
                            vec.extend(bool(ok) for ok, _, _ in st_res)
                        return tuple(vec)
                    _d_vecs = list(await asyncio.gather(*(_dvec_check(c) for c in candidates)))
                    _d_perf = [i for i, v in enumerate(_d_vecs) if v and all(v) and not cand_trunc.get(candidates[i], False)]
                    _d_spec_perf = [i for i in _d_perf if candidates[i] in specialist_cands]
                    _d_prim_perf = [i for i in _d_perf if candidates[i] not in specialist_cands]
                    _prefer_prim = os.environ.get("APEX_CROSS_FAMILY_PREFER", "specialist").strip().lower() == "primary"
                    if _d_spec_perf and _d_prim_perf:
                        _pick_pool = _d_prim_perf if _prefer_prim else _d_spec_perf
                        best_ds = max(_pick_pool, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                        self.matrix.append(
                            dict(
                                stage="cross_family_fast_hit",
                                suites=_ddw_useful,
                                specialist_model=self.specialist_model,
                                candidates=list(candidates),
                                vectors=_d_vecs,
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=_d_perf,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · Direct Deep Cross-Family Fast-Hit] {self.specialist_model} + Primary agreed on 100% of {len(_ddw_useful) + len(stdio_public_ex)} tests (prefer={"primary" if _prefer_prim else "specialist"}) -> instant close!\n"
                        )
                        return candidates[best_ds]
                    if _d_spec_perf and (not _prefer_prim) and _ddw_aggr and (len(_ddw_useful) + len(stdio_public_ex)) >= 4:
                        best_ds = max(_d_spec_perf, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                        self.matrix.append(
                            dict(
                                stage="cross_family_specialist_verified",
                                suites=_ddw_useful,
                                specialist_model=self.specialist_model,
                                candidates=list(candidates),
                                vectors=_d_vecs,
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=_d_perf,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · Direct Deep Specialist Verified] {self.specialist_model} passed 100% of {len(_ddw_useful) + len(stdio_public_ex)} independent blind tests -> instant close!\n"
                        )
                        return candidates[best_ds]
        elif use_cascade:
            fast_buds = [320, 640] if _use_eco48_code else [192, 320, 448, 640]
            _aggr_nt = os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
            fast_nt = 2 if _use_eco48_code else (min(2, ntests) if (_aggr_nt and self.fast_cascade_exit and not self.strict_fast_hit) else min(3, ntests))
            t0_fast = len(self.trace)
            bb = WaveBlackboard()
            is_hybrid_code = bool(self.fast_endpoint and self.fast_model)
            # On strict_fast_hit (Jev STRONG_DIRECT), promote upper Stage-A slots to medium effort in parallel
            # so shallow minimal-effort misreadings (e.g. index vs value) cannot trigger premature cascade_fast_hit.
            def _stage_a_effort(slot_idx: int) -> str | None:
                if _use_eco48_code and not is_hybrid_code and slot_idx >= 1:
                    return "medium"
                if self.strict_fast_hit and not is_hybrid_code and slot_idx >= 2:
                    return "medium"
                return None
            cand_non_minimal: set[str] = set()
            # Streaming Sample-First Early-Abort (Cortheon CodeForge v7 pattern):
            # When the prompt already includes >=2 literal Sample Input/Output examples (Python),
            # dedicate all 4 Stage-A slots to diverse solvers, verify each in the sandbox the instant
            # it completes via FIRST_COMPLETED, cancel slow stragglers as soon as >=2 pass 100%,
            # and rank by _speed_tier to avoid O(N^2) TLE traps!
            if (not js) and len(stdio_public_ex) >= 2:
                async def _check_stdio_timed(cand_src: str) -> tuple[bool, float, list[dict[str, str]]]:
                    tot_ms = 0.0
                    diffs: list[dict[str, str]] = []
                    for j_ex, (inp_s, exp_s) in enumerate(stdio_public_ex):
                        async with gate:
                            t_s0 = time.perf_counter()
                            proc = await asyncio.to_thread(
                                apex_sandbox.execute, cand_src, node=None, timeout=4, input_text=inp_s
                            )
                            tot_ms += (time.perf_counter() - t_s0) * 1000.0
                        if proc.returncode != 0:
                            if proc.stderr:
                                bb.add_error(proc.stderr)
                            diffs.append(
                                dict(
                                    name=f"sample_{j_ex + 1}",
                                    inp=inp_s[:300],
                                    expected=exp_s[:200],
                                    got=(proc.stdout or "")[:200],
                                    error=_summarize_sandbox_error(proc.stderr or f"exit={proc.returncode}"),
                                )
                            )
                            return False, tot_ms, diffs
                        got_l = [ln.rstrip() for ln in proc.stdout.strip().splitlines()]
                        exp_l = [ln.rstrip() for ln in exp_s.strip().splitlines()]
                        if got_l != exp_l:
                            bb.add_stdio_mismatch(j_ex, exp_s, proc.stdout)
                            diffs.append(
                                dict(
                                    name=f"sample_{j_ex + 1}",
                                    inp=inp_s[:300],
                                    expected=exp_s.strip()[:200],
                                    got=proc.stdout.strip()[:200],
                                    error="",
                                )
                            )
                            return False, tot_ms, diffs
                    return True, tot_ms, diffs

                w1_tir_state = {"perfect": 0, "repairs": 0}
                max_w1_repairs = 2

                async def _run_stream_slot(slot_i: int) -> tuple[str, bool, bool, float]:
                    raw_ans = await _make_solver_coro(slot_i, fast_buds[slot_i], True, effort_override=_stage_a_effort(slot_i))
                    fast_rows_now = [r for r in self.trace[t0_fast:] if r.get("stage") == "fast_solver"]
                    trunc_now = bool(fast_rows_now and fast_rows_now[-1].get("finish") == "length")
                    code_s = extract_code_block(raw_ans, kind)
                    if not code_s:
                        return "", trunc_now, False, 0.0
                    ok_io, ms_io, diffs = await _check_stdio_timed(code_s)
                    if ok_io and not trunc_now:
                        w1_tir_state["perfect"] += 1
                    # CodeForge v9 Budgeted Inline Wave-1 Executable TIR Self-Repair (zero cross-slot anchoring):
                    # Skips redundant repairs once >=2 slots already pass or max_wave1_repairs_total (2) is exhausted.
                    _tir_budget_ok = (
                        not self.adaptive_consensus
                        or (w1_tir_state["perfect"] < 2 and w1_tir_state["repairs"] < max_w1_repairs)
                    )
                    if (not ok_io) and self.enable_inline_code_tir and diffs and not trunc_now and _tir_budget_ok:
                        w1_tir_state["repairs"] += 1
                        tir_prompt = apex_brute_fuzzer.build_inline_tir_repair_prompt(
                            self.p.prompt, code_s, diffs, stdin_mode=True
                        )
                        repaired_raw = await self.ask("inline_code_tir", tir_prompt, 3072, 256)
                        rep_code = extract_code_block(repaired_raw, kind)
                        if rep_code and rep_code.strip() != code_s.strip() and is_valid_python_syntax(rep_code):
                            rep_ok, rep_ms, _ = await _check_stdio_timed(rep_code)
                            self.trace.append(
                                dict(stage="inline_code_tir_eval", slot=slot_i, passed=rep_ok, ms=round(rep_ms, 2))
                            )
                            if rep_ok:
                                code_s, ok_io, ms_io = rep_code, True, rep_ms
                                w1_tir_state["perfect"] += 1
                    return code_s, trunc_now, ok_io, ms_io

                fsol_map = {
                    asyncio.create_task(_run_stream_slot(i)): i
                    for i in range(len(fast_buds))
                }
                pending_stream = set(fsol_map.keys())
                stream_ok_idx: list[int] = []
                stream_ms: dict[int, float] = {}
                stream_vecs: list[tuple[bool]] = []
                while pending_stream:
                    done_s, pending_stream = await asyncio.wait(
                        pending_stream, return_when=asyncio.FIRST_COMPLETED
                    )
                    for t in done_s:
                        slot_i = fsol_map[t]
                        if t.cancelled() or t.exception() is not None:
                            continue
                        code_s, trunc_now, ok_io, ms_io = t.result()
                        if not code_s or code_s in candidates:
                            continue
                        idx_c = len(candidates)
                        candidates.append(code_s)
                        cand_trunc[code_s] = trunc_now
                        cand_budget[code_s] = fast_buds[slot_i]
                        stream_ms[idx_c] = ms_io
                        stream_vecs.append((ok_io,))
                        if _stage_a_effort(slot_i) == "medium":
                            cand_non_minimal.add(code_s)
                        if ok_io and not trunc_now:
                            stream_ok_idx.append(idx_c)
                    _stream_ready = (
                        len(stream_ok_idx) >= 2
                        and (
                            not self.strict_fast_hit
                            or len(stream_ok_idx) >= 3
                            or any(candidates[i] in cand_non_minimal for i in stream_ok_idx)
                        )
                    )
                    if _stream_ready:
                        for pt in pending_stream:
                            pt.cancel()
                        if pending_stream:
                            await asyncio.gather(*pending_stream, return_exceptions=True)
                        pending_stream.clear()
                        break

                if len(stream_ok_idx) >= 2 and (
                    not self.strict_fast_hit
                    or len(stream_ok_idx) >= 3
                    or any(candidates[i] in cand_non_minimal for i in stream_ok_idx)
                ):
                    best_f = max(
                        stream_ok_idx,
                        key=lambda i: (
                            _speed_tier(stream_ms.get(i, 9999.0)),
                            cand_budget.get(candidates[i], 0),
                            -stream_ms.get(i, 9999.0),
                            -i,
                        ),
                    )
                    self.matrix.append(
                        dict(
                            stage="cascade_fast_hit",
                            suites=[f"stdio_example_{j}" for j in range(len(stdio_public_ex))],
                            candidates=candidates,
                            vectors=stream_vecs,
                            truncated=[cand_trunc.get(c, False) for c in candidates],
                            ranking=stream_ok_idx,
                            streaming_early_abort=True,
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Streaming Fast-Hit STDIN] {len(stream_ok_idx)}/{len(candidates)} solvers passed all "
                        f"{len(stdio_public_ex)} public I/O samples (speed_tier={_speed_tier(stream_ms.get(best_f, 0.0))}) -> instant close!\n"
                    )
                    return candidates[best_f]
                # Streaming sample-first did not reach >=2 passing solvers -> let Stage B generate full blind tests
                fast_nt = 0
            elif is_hybrid_code and not self.parallel_specialist:
                # Zero-GPU-Contention Sequential Waves for Apple Silicon Dual-Brain (SpecVerify Stage A):
                # Wave 1A: 100% Clover bandwidth (4 fast drafts) -> Wave 1B: 100% Inkling bandwidth (3 adversarial blind tests)
                await self._progress(
                    "[ApexSwarm · SpecVerify Wave 1A] Running 4 fast Clover drafts at 100% GPU bandwidth...\n"
                )
                fast_sol_res = await asyncio.gather(*(_make_solver_coro(i, fast_buds[i], True) for i in range(len(fast_buds))))
                fast_rows = [r for r in self.trace[t0_fast:] if r.get("stage") == "fast_solver"]
                _ingest_solvers(fast_sol_res, fast_buds, fast_rows, candidates, cand_trunc, cand_budget)
                if candidates:
                    await self._progress(
                        f"[ApexSwarm · SpecVerify Wave 1B] Running {fast_nt} Inkling adversarial blind tests at 100% GPU bandwidth...\n"
                    )
                    fast_test_res = await asyncio.gather(*(_make_test_coro(i) for i in range(fast_nt)))
                    suites = _expand_suites(fast_test_res)
            else:
                _par_stage_a_spec = bool(self.parallel_specialist and self.specialist_endpoint and self.specialist_model)
                fsol_tasks = [asyncio.create_task(_make_solver_coro(i, fast_buds[i], True, effort_override=_stage_a_effort(i))) for i in range(len(fast_buds))]
                ftest_tasks = [asyncio.create_task(_make_test_coro(i)) for i in range(fast_nt)]
                fspec_task = None
                if _par_stage_a_spec:
                    _specialist_sniper_ran = True
                    _s1_eff = self._specialist_effort(aggressive=_aggr_nt)
                    await self._progress(
                        f"[ApexSwarm · Parallel Wave 1+S1] Launching {len(fast_buds)} fast solvers + {fast_nt} blind tests + clean-room specialist ({self.specialist_model}, effort={_s1_eff}) simultaneously...\n"
                    )
                    fspec_task = asyncio.create_task(
                        self.ask(
                            "solver",
                            "Implement the complete requested solution cleanly and thoroughly from scratch, adhering literally to every edge case in <problem>. Output ONLY the final executable code.",
                            16384,
                            0 if _s1_eff == "none" else 768,
                            effort=_s1_eff,
                            use_specialist=True,
                        )
                    )
                p_fsol, p_ftest = set(fsol_tasks), set(ftest_tasks)
                p_fspec = {fspec_task} if fspec_task is not None else set()
                d_fsol = d_ftest = 0
                fsol_quorum = min(3, len(fast_buds))
                while (p_fsol and d_fsol < fsol_quorum) or (p_ftest and d_ftest < fast_nt):
                    _sa_to: float | None = None
                    if self.dmtd_enabled and self.wall_deadline_sec > 0:
                        _rem_s = self.dmtd.remaining_sec()
                        if d_fsol >= 1 and self.dmtd.in_reserve_window():
                            self.trace.append(dict(stage="dmtd_stage_a_cut", done_sol=d_fsol, remaining_s=round(_rem_s, 1)))
                            break
                        _sa_to = max(1.0, _rem_s - max(10.0, self.wall_deadline_sec * 0.12))
                    done_f, _ = await asyncio.wait(
                        p_fsol | p_ftest | p_fspec,
                        timeout=_sa_to,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done_f:
                        self.trace.append(dict(stage="dmtd_stage_a_timeout_cut", done_sol=d_fsol, elapsed_s=round(self.dmtd.elapsed_sec(), 1)))
                        break
                    for t in done_f:
                        if t in p_fsol:
                            p_fsol.remove(t)
                            d_fsol += 1
                        elif t in p_ftest:
                            p_ftest.remove(t)
                            d_ftest += 1
                        elif t in p_fspec:
                            p_fspec.remove(t)
                if p_fsol | p_ftest:
                    _g_ft = 0.0 if self.dmtd.in_reserve_window() else min(12.0, max(0.5, self.dmtd.remaining_sec() * 0.25))
                    _, rem_ft = await asyncio.wait(p_fsol | p_ftest, timeout=_g_ft) if _g_ft > 0 else (set(), p_fsol | p_ftest)
                    for t in rem_ft:
                        t.cancel()
                    if rem_ft:
                        await asyncio.gather(*rem_ft, return_exceptions=True)
                if p_fspec:
                    _g_sp = 0.0 if self.dmtd.in_reserve_window() else min(55.0, max(0.5, self.dmtd.remaining_sec() * 0.35))
                    _, rem_sp = await asyncio.wait(p_fspec, timeout=_g_sp) if _g_sp > 0 else (set(), p_fspec)
                    for t in rem_sp:
                        t.cancel()
                    if rem_sp:
                        await asyncio.gather(*rem_sp, return_exceptions=True)

                def _ftval(t):
                    if t.cancelled():
                        return ""
                    exc = t.exception()
                    return "" if exc is not None else t.result()

                fast_rows = [r for r in self.trace[t0_fast:] if r.get("stage") == "fast_solver"]
                fsol_vals = [_ftval(t) for t in fsol_tasks]
                _ingest_solvers(fsol_vals, fast_buds, fast_rows, candidates, cand_trunc, cand_budget)
                for slot_i, raw_v in enumerate(fsol_vals):
                    if _stage_a_effort(slot_i) == "medium" and raw_v:
                        cs_m = extract_code_block(raw_v, kind)
                        if js and cs_m:
                            cs_m = re.sub(r"^\s*export\s+(?:default\s+)?", "", cs_m, flags=re.M)
                        if cs_m:
                            cand_non_minimal.add(cs_m)
                if fspec_task is not None:
                    _p_sraw = _ftval(fspec_task)
                    _p_srows = [r for r in self.trace[t0_fast:] if r.get("specialist")]
                    _p_strunc = bool(_p_srows and _p_srows[-1].get("finish") == "length")
                    _p_scode = extract_code_block(_p_sraw, kind)
                    if js and _p_scode:
                        _p_scode = re.sub(r"^\s*export\s+(?:default\s+)?", "", _p_scode, flags=re.M)
                    if _p_scode:
                        specialist_cands.add(_p_scode)
                        cand_family[_p_scode] = spec_family
                        cand_non_minimal.add(_p_scode)
                        if _p_scode not in candidates:
                            candidates.append(_p_scode)
                            cand_trunc[_p_scode] = _p_strunc
                            cand_budget[_p_scode] = 1280
                        else:
                            cand_trunc[_p_scode] = cand_trunc[_p_scode] and _p_strunc
                            cand_budget[_p_scode] = max(cand_budget[_p_scode], 1280)
                suites = _expand_suites([_ftval(t) for t in ftest_tasks])
            if candidates:
                v_flags = await asyncio.gather(*(suite_is_valid(s) for s in suites))
                fast_useful = [s for s, keep in zip(suites, v_flags) if keep]

                async def _fvec_detail(c):
                    return list(await asyncio.gather(*(check_detail(c, s) for s in ["", *fast_useful])))

                fast_details = await asyncio.gather(*(_fvec_detail(c) for c in candidates))
                fast_vecs = [tuple(ok for ok, _ in det) for det in fast_details]
                valid_f = [v for v in fast_vecs if v and v[0]]
                if fast_useful and valid_f:
                    keep_j = [j for j in range(len(fast_useful)) if any(v[1 + j] for v in valid_f)]
                    fast_useful = [fast_useful[j] for j in keep_j]
                    fast_details = [[det[0], *(det[1 + j] for j in keep_j)] for det in fast_details]
                    fast_vecs = [tuple([v[0], *(v[1 + j] for j in keep_j)]) for v in fast_vecs]

                # Populate Stage A execution-grounded blackboard before deciding escalation
                for ci, det in enumerate(fast_details):
                    if det and not det[0][0] and det[0][1]:
                        bb.add_error(det[0][1])
                if any(cand_trunc.get(c, False) for c in candidates):
                    bb.add_note(
                        "Some Stage A implementations truncated at max_tokens — keep code concise and complete."
                    )
                for j, suite_s in enumerate(fast_useful):
                    # Only share genuinely discriminating blind tests (some valid cand passed AND some valid cand failed)
                    failed_errs = [
                        det[1 + j][1]
                        for det in fast_details
                        if det and det[0][0] and not det[1 + j][0]
                    ]
                    any_passed = any(det and det[0][0] and det[1 + j][0] for det in fast_details)
                    if any_passed and failed_errs:
                        bb.add_disputed_test(suite_s)
                        for ferr in failed_errs:
                            if ferr:
                                bb.add_error(ferr)

                # Strict lossless early-exit: >=4 valid atomic tests AND >=3 non-truncated fast candidates pass 100%!
                perfect_idx = [
                    i
                    for i, v in enumerate(fast_vecs)
                    if v and all(v) and not cand_trunc.get(candidates[i], False)
                ]
                if perfect_idx and (len(fast_useful) + len(stdio_public_ex)) >= 3:
                    _stage_a_has_perfect = True
                _aggr = os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
                _min_tests_hit = 3 if (_use_eco48_code or (_aggr and self.fast_cascade_exit and not self.strict_fast_hit)) else 4
                _min_solvers_hit = 2 if (_use_eco48_code or (_aggr and self.fast_cascade_exit and not self.strict_fast_hit)) else 3
                _prim_fast_rows = [
                    r for r in self.trace[t0_fast:]
                    if r.get("stage") == "fast_solver" and not r.get("specialist")
                ]
                _prim_fast_trunc = sum(1 for r in _prim_fast_rows if r.get("finish") == "length")
                _stage_a_high_trunc = bool(
                    self.adaptive_consensus
                    and len(_prim_fast_rows) >= 2
                    and _prim_fast_trunc * 2 >= len(_prim_fast_rows)
                    and not stdio_public_ex
                    and fast_nt <= 2
                )
                if _stage_a_high_trunc and perfect_idx:
                    self.trace.append(
                        dict(
                            stage="stage_a_high_trunc_escalate",
                            prim_trunc=_prim_fast_trunc,
                            prim_total=len(_prim_fast_rows),
                        )
                    )
                _spec_perfect_idx = [i for i in perfect_idx if candidates[i] in specialist_cands]
                _prim_perfect_idx = [i for i in perfect_idx if candidates[i] not in specialist_cands]
                _prefer_prim_sa = (os.environ.get("APEX_CROSS_FAMILY_PREFER", "specialist").strip().lower() == "primary") or (prim_family == spec_family)
                _stage_a_fam = fast_family if is_hybrid_code else prim_family
                _true_cross_family_sa = (_stage_a_fam != spec_family) or (not self.strict_fast_hit)
                if (not _stage_a_high_trunc) and _true_cross_family_sa and _spec_perfect_idx and _prim_perfect_idx and (len(fast_useful) + len(stdio_public_ex)) >= 3:
                    _pick_pool_sa = _prim_perfect_idx if _prefer_prim_sa else _spec_perfect_idx
                    best_s = max(_pick_pool_sa, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                    self.matrix.append(
                        dict(
                            stage="cross_family_fast_hit",
                            suites=fast_useful,
                            specialist_model=self.specialist_model,
                            candidates=list(candidates),
                            vectors=fast_vecs,
                            truncated=[cand_trunc.get(c, False) for c in candidates],
                            ranking=perfect_idx,
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Parallel Cross-Family Fast-Hit] {self.specialist_model} + Stage-A agreed on 100% of {len(fast_useful) + len(stdio_public_ex)} tests in Wave 1 (prefer={"primary" if _prefer_prim_sa else "specialist"}) -> instant close!\n"
                    )
                    return candidates[best_s]
                if perfect_idx:
                    _sa_best = max(perfect_idx, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                    self.dmtd.record_round(
                        (len(stdio_public_ex), len(fast_useful) + 1),
                        candidates[_sa_best],
                    )

                if (not _stage_a_high_trunc) and _spec_perfect_idx and (not _prefer_prim_sa) and self.parallel_specialist and _aggr and (len(fast_useful) + len(stdio_public_ex)) >= 4:
                    best_s = max(_spec_perfect_idx, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                    self.matrix.append(
                        dict(
                            stage="cross_family_specialist_verified",
                            suites=fast_useful,
                            specialist_model=self.specialist_model,
                            candidates=list(candidates),
                            vectors=fast_vecs,
                            truncated=[cand_trunc.get(c, False) for c in candidates],
                            ranking=perfect_idx,
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Cross-Family Specialist Verified] {self.specialist_model} passed 100% of {len(fast_useful) + len(stdio_public_ex)} independent blind tests in Wave 1 -> instant close!\n"
                    )
                    return candidates[best_s]
                _strict_ok = (not self.strict_fast_hit) or any(candidates[i] in cand_non_minimal for i in perfect_idx)
                _allow_same_fam_fast_close = (not is_hybrid_code) or (not self.strict_fast_hit) or (len(fast_useful) >= 4 and len(perfect_idx) >= 4)
                _perf_vote_cnt = sum(cand_votes.get(candidates[i], 1) for i in perfect_idx) if _use_eco48_code else len(perfect_idx)
                if (not _stage_a_high_trunc) and _allow_same_fam_fast_close and len(fast_useful) >= _min_tests_hit and _perf_vote_cnt >= _min_solvers_hit and _strict_ok:
                    best_f = max(perfect_idx, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                    self.matrix.append(
                        dict(
                            stage="cascade_fast_hit",
                            suites=fast_useful,
                            candidates=candidates,
                            vectors=fast_vecs,
                            truncated=[cand_trunc.get(c, False) for c in candidates],
                            ranking=perfect_idx,
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Cascade Fast-Hit] {len(perfect_idx)}/4 fast solvers passed all {len(fast_useful)} atomic tests -> instant close!\n"
                    )
                    return candidates[best_f]
                # T2: F2R + 3-feature Marginal-Gain early-close in code() Stage-A (for 2-repeat / 3-test consensus below 4-test threshold)
                if (
                    perfect_idx
                    and (not _stage_a_high_trunc)
                    and (self.f2r_enabled or self.marginal_gain_enabled)
                    and (len(fast_useful) + len(stdio_public_ex)) >= 3
                    and len(perfect_idx) >= 2
                    and (not self.strict_fast_hit or len({cand_family.get(candidates[i], prim_family) for i in perfect_idx}) >= 2)
                ):
                    _perf_fams = {cand_family.get(candidates[i], prim_family) for i in perfect_idx}
                    _f2r_c_hit, _ = f2r_should_stop(
                        {"perfect": len(perfect_idx)},
                        m_repeat=2,
                        require_cross_family=bool(self.strict_fast_hit),
                        cluster_families={"perfect": _perf_fams},
                    )
                    _non_perf = len(candidates) - len(perfect_idx)
                    _mg_margin_c = max(0, len(perfect_idx) - _non_perf)
                    _sa_toks = [
                        int((r.get("usage") or {}).get("completion_tokens") or 0)
                        for r in self.trace[t0_fast:]
                        if r.get("usage")
                    ]
                    _sa_mean_tok = (sum(_sa_toks) / len(_sa_toks)) if _sa_toks else 1200.0
                    _mg_c_cont, _mg_c_val = marginal_gain_should_continue(
                        len(candidates), _mg_margin_c, True, _sa_mean_tok
                    )
                    if (_f2r_c_hit and (not _mg_c_cont or len(_perf_fams) >= 2)) or self.dmtd.in_reserve_window():
                        _sa_best = max(perfect_idx, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                        self.matrix.append(
                            dict(
                                stage="f2r_marginal_gain_code_fast_hit",
                                suites=fast_useful,
                                candidates=list(candidates),
                                vectors=fast_vecs,
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=perfect_idx,
                                mg_per_ktok=_mg_c_val,
                            )
                        )
                        self.trace.append(
                            dict(
                                stage="f2r_marginal_gain_code_fast_hit",
                                perfect=len(perfect_idx),
                                total=len(candidates),
                                families=sorted(_perf_fams),
                                mg_per_ktok=_mg_c_val,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · F2R+MarginalGain] {len(perfect_idx)}/{len(candidates)} verified candidates "
                            f"passed 100% ({len(fast_useful) + len(stdio_public_ex)} tests, mg={_mg_c_val:.4f}) -> early close!\n"
                        )
                        return candidates[_sa_best]

                # STDIN/STDOUT fast-hit (1-sample fallback): verify fast_solvers and rank by _speed_tier!
                if not js and len(fast_useful) < 4 and len(stdio_public_ex) == 1:
                    stdio_ex = stdio_public_ex
                    async def _check_stdio(cand_src):
                        tot_ms = 0.0
                        for j_ex, (inp_s, exp_s) in enumerate(stdio_ex):
                            async with gate:
                                t_s0 = time.perf_counter()
                                proc = await asyncio.to_thread(
                                    apex_sandbox.execute, cand_src, node=None, timeout=4, input_text=inp_s
                                )
                                tot_ms += (time.perf_counter() - t_s0) * 1000.0
                            if proc.returncode != 0:
                                if proc.stderr:
                                    bb.add_error(proc.stderr)
                                return False, tot_ms
                            got_l = [ln.rstrip() for ln in proc.stdout.strip().splitlines()]
                            exp_l = [ln.rstrip() for ln in exp_s.strip().splitlines()]
                            if got_l != exp_l:
                                bb.add_stdio_mismatch(j_ex, exp_s, proc.stdout)
                                return False, tot_ms
                        return True, tot_ms

                    stdio_res = await asyncio.gather(*(_check_stdio(c) for c in candidates))
                    stdio_ok = [ok for ok, _ in stdio_res]
                    stdio_ms = [ms for _, ms in stdio_res]
                    stdio_perfect = [
                        i for i, ok in enumerate(stdio_ok) if ok and not cand_trunc.get(candidates[i], False)
                    ]
                    if stdio_perfect and (len(fast_useful) + len(stdio_ex)) >= 3:
                        _stage_a_has_perfect = True
                    if len(stdio_perfect) >= 3:
                        best_f = max(
                            stdio_perfect,
                            key=lambda i: (_speed_tier(stdio_ms[i]), cand_budget.get(candidates[i], 0), -stdio_ms[i], -i),
                        )
                        self.matrix.append(
                            dict(
                                stage="cascade_fast_hit",
                                suites=[f"stdio_example_{j}" for j in range(len(stdio_ex))],
                                candidates=candidates,
                                vectors=[(ok,) for ok in stdio_ok],
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=stdio_perfect,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · Cascade Fast-Hit STDIN] {len(stdio_perfect)}/{len(candidates)} fast solvers passed all {len(stdio_ex)} public I/O examples -> instant close!\n"
                        )
                        return candidates[best_f]

            # SpecVerify Clean-Bypass Escalation for Hybrid mode:
            # If the fast draft brain (Clover) failed to pass the strict mechanical Stage-A gate,
            # discard Clover's drafts before Stage B so Inkling solves cleanly without weak-draft contamination
            # (preserving verified Inkling blind tests and sandbox error facts in WaveBlackboard).
            if is_hybrid_code and candidates:
                _kept_spec = [(c, cand_trunc.get(c, False), cand_budget.get(c, 1280)) for c in candidates if c in specialist_cands]
                dropped_n = len(candidates) - len(_kept_spec)
                candidates.clear()
                cand_trunc.clear()
                cand_budget.clear()
                for _kc, _kt, _kb in _kept_spec:
                    candidates.append(_kc)
                    cand_trunc[_kc] = _kt
                    cand_budget[_kc] = _kb
                _stage_a_has_perfect = False
                self.trace.append(dict(stage="spec_verify_escalate", kind=kind, dropped_fast_drafts=dropped_n))
                await self._progress(
                    f"[ApexSwarm · SpecVerify Escalation] Discarded {dropped_n} unverified fast drafts -> running clean Inkling Stage B...\n"
                )

            # Cross-Family Specialist Sniper (Wave S1, sequential 0-contention before Stage B):
            # Launches 1 clean-room high-precision candidate on specialist_model (e.g. Qwen3.8-27B Q4/G64)
            # ONLY when >=1 Stage-A solver passed 100% of >=3 tests so cross_family_fast_hit can close immediately!
            # Otherwise Stage B runs first and the post-wave sniper runs once right after Stage B.
            if self.specialist_endpoint and self.specialist_model and (not _specialist_sniper_ran) and (not self.exclusive_swap) and _stage_a_has_perfect and candidates:
                _specialist_sniper_ran = True
                await self._progress(
                    f"[ApexSwarm · Specialist Sniper Wave S1] Launching 1 clean-room candidate on {self.specialist_model}...\n"
                )
                t0_spec = len(self.trace)
                spec_eff = self._specialist_effort(aggressive=_aggr_nt)
                spec_raw = await self.ask(
                    "solver",
                    "Implement the complete requested solution cleanly and thoroughly from scratch, adhering literally to every edge case in <problem>. Output ONLY the final executable code.",
                    8192,
                    0 if spec_eff == "none" else 768,
                    effort=spec_eff,
                    use_specialist=True,
                )
                spec_rows = [r for r in self.trace[t0_spec:] if r.get("specialist")]
                spec_trunc = bool(spec_rows and spec_rows[-1].get("finish") == "length")
                spec_code = extract_code_block(spec_raw, kind)
                if js and spec_code:
                    spec_code = re.sub(r"^\s*export\s+(?:default\s+)?", "", spec_code, flags=re.M)
                if spec_code:
                    s_vflags = await asyncio.gather(*(suite_is_valid(s) for s in suites))
                    s_useful = [s for s, keep in zip(suites, s_vflags) if keep]
                    s_checks = await asyncio.gather(*(check_detail(spec_code, s) for s in ["", *s_useful]))
                    s_stdio_ok = True
                    if stdio_public_ex:
                        s_stdio_res = await asyncio.gather(
                            *(check_stdio_example(spec_code, inp_s, exp_s) for inp_s, exp_s in stdio_public_ex)
                        )
                        s_stdio_ok = all(ok for ok, _, _ in s_stdio_res)
                    s_all_ok = (not spec_trunc) and s_stdio_ok and all(ok for ok, _ in s_checks)
                    # Check if any existing Stage-A candidate also passed 100% of these tests
                    prior_agree = False
                    if s_all_ok and candidates and (len(s_useful) + len(stdio_public_ex)) >= 3:
                        for pc in candidates:
                            if cand_trunc.get(pc, False):
                                continue
                            pc_checks = await asyncio.gather(*(check_detail(pc, s) for s in ["", *s_useful]))
                            if all(ok for ok, _ in pc_checks):
                                prior_agree = True
                                break
                    specialist_cands.add(spec_code)
                    cand_family[spec_code] = spec_family
                    if spec_code not in candidates:
                        candidates.append(spec_code)
                        cand_trunc[spec_code] = spec_trunc
                        cand_budget[spec_code] = 1280
                    else:
                        cand_trunc[spec_code] = cand_trunc[spec_code] and spec_trunc
                        cand_budget[spec_code] = max(cand_budget[spec_code], 1280)
                    _stage_a_fam_s1 = fast_family if is_hybrid_code else prim_family
                    _true_cross_s1 = (_stage_a_fam_s1 != spec_family) or (not self.strict_fast_hit)
                    if s_all_ok and prior_agree and _true_cross_s1:
                        _s1_vec = tuple(bool(ok) for ok, _ in s_checks)
                        self.matrix.append(
                            dict(
                                stage="cross_family_fast_hit",
                                suites=s_useful,
                                specialist_model=self.specialist_model,
                                candidates=list(candidates),
                                vectors=[_s1_vec for _ in candidates],
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=[len(candidates) - 1],
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · Cross-Family Fast-Hit] {self.specialist_model} + Stage-A agreed on 100% of {len(s_useful) + len(stdio_public_ex)} tests -> instant close!\n"
                        )
                        return spec_code

            if candidates:
                _sa_fallback = next((c for c in candidates if not cand_trunc.get(c, False)), candidates[0])
                self.dmtd.record_round(1, _sa_fallback)
            if self.dmtd.in_reserve_window() and candidates:
                self.trace.append(dict(stage="dmtd_skip_stage_b_code", elapsed_s=round(self.dmtd.elapsed_sec(), 1)))
                return next((c for c in candidates if not cand_trunc.get(c, False)), candidates[0])
            # Stage B: Escalate to deep full-k=8 solvers reusing the SAME warmed Zero-Copy Shared Prefix KV!
            deep_n = 3 if _use_eco48_code else max(4, nsol - len(fast_buds))
            extra_nt = 1 if _use_eco48_code else max(1, ntests - fast_nt)
            deep_ladder = (768, 1024, 1280) if _use_eco48_code else ((768, 896, 1024, 1152) if self.lanes <= 8 else (768, 1024, 1280, 1536))
            deep_buds = [deep_ladder[i % len(deep_ladder)] for i in range(deep_n)]
            bb_text = bb.render()
            n_clean = max(1, deep_n // 3) if (bb_text and deep_n >= 3) else 0
            n_informed = (deep_n - n_clean) if bb_text else 0
            # T3c: Cache-Safe Sparse Ring-Island Visibility (arXiv:2612.10221 + PHOTON Zone-4):
            # Keep `<blackboard>...</blackboard>` 100% byte-identical across informed lanes for Zero-Copy KV
            # prefix sharing, appending each lane's k=2 sparse neighborhood focus AFTER `</blackboard>`!
            _ring_obs: list[str] = [
                *[f"Avoid error: {e}" for e in bb.runtime_errors],
                *[f"Public I/O failure: {m}" for m in bb.stdio_mismatches],
                *[f"Disputed test (check spec): {d}" for d in bb.disputed_tests],
                *list(bb.notes),
            ]
            if self.sparse_ring_bb_enabled and bb_text and len(_ring_obs) >= 2 and deep_n >= 3:
                _ring_islands = build_sparse_ring_blackboards(_ring_obs, n_informed, k_neighbors=2, max_islands=2)
                lane_bbs = []
                for _li in range(deep_n):
                    if _li < n_informed:
                        _isl_idx = _li % 2
                        _focus_sub = [_ring_obs[(_isl_idx + _j) % len(_ring_obs)] for _j in range(min(2, len(_ring_obs)))]
                        lane_bbs.append(
                            bb_text
                            + f"\n[Sparse Ring Island {_isl_idx} Focus (k=2): prioritize independently -> "
                            + " ; ".join(_focus_sub)
                            + "]"
                        )
                    else:
                        lane_bbs.append("")
                _bb_mode = "sparse_ring_z4_k2"
            else:
                lane_bbs = [(bb_text if i < n_informed else "") for i in range(deep_n)]
                _bb_mode = "global"
            if bb_text:
                bb_rec = dict(
                    stage="blackboard",
                    kind=kind,
                    mode=_bb_mode,
                    informed=sum(1 for b_i in lane_bbs if b_i),
                    clean_room=sum(1 for b_i in lane_bbs if not b_i),
                    text=bb_text,
                )
                self.blackboards.append(bb_rec)
                self.trace.append(bb_rec)
            bb_note = f" + {_bb_mode} blackboard ({sum(1 for b_i in lane_bbs if b_i)}/{deep_n} informed)" if bb_text else ""
            await self._progress(
                f"[ApexSwarm · Cascade Stage B] Escalating {deep_n} deep full-k8 solvers + {extra_nt} tests over warmed prefix{bb_note}...\n"
            )
            t0_deep = len(self.trace)
            sol_tasks = [
                asyncio.create_task(
                    _make_solver_coro(
                        len(fast_buds) + i,
                        deep_buds[i],
                        False,
                        blackboard=lane_bbs[i],
                    )
                )
                for i in range(deep_n)
            ]
            test_tasks = [asyncio.create_task(_make_test_coro(fast_nt + i)) for i in range(extra_nt)]
            deep_sol_tasks = {sol_tasks[i] for i in range(deep_n) if deep_buds[i] >= 1024}
            sol_quorum = max(3, (deep_n * 7 + 9) // 10)
            test_quorum = extra_nt
            pending_sol = set(sol_tasks)
            pending_test = set(test_tasks)
            done_sol = done_deep = done_test = 0
            while (
                (pending_sol and (done_sol < sol_quorum or (deep_sol_tasks and done_deep < 1)))
                or (pending_test and done_test < test_quorum)
            ):
                _sb_to: float | None = None
                if self.dmtd_enabled and self.wall_deadline_sec > 0:
                    _rem_b = self.dmtd.remaining_sec()
                    if (done_sol >= 1 or candidates) and self.dmtd.in_reserve_window():
                        self.trace.append(dict(stage="dmtd_stage_b_cut", done_sol=done_sol, remaining_s=round(_rem_b, 1)))
                        break
                    _sb_to = max(1.0, _rem_b - max(8.0, self.wall_deadline_sec * 0.12))
                done, _ = await asyncio.wait(
                    pending_sol | pending_test,
                    timeout=_sb_to,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    self.trace.append(dict(stage="dmtd_stage_b_timeout_cut", done_sol=done_sol, elapsed_s=round(self.dmtd.elapsed_sec(), 1)))
                    break
                for t in done:
                    if t in pending_sol:
                        pending_sol.remove(t)
                        done_sol += 1
                        if t in deep_sol_tasks:
                            done_deep += 1
                    elif t in pending_test:
                        pending_test.remove(t)
                        done_test += 1
            rem_all = pending_sol | pending_test
            if rem_all:
                _, rem_all = await asyncio.wait(rem_all, timeout=5.0)
                for t in rem_all:
                    t.cancel()
                if rem_all:
                    await asyncio.gather(*rem_all, return_exceptions=True)

            def _tval(t):
                if t.cancelled():
                    return ""
                exc = t.exception()
                return "" if exc is not None else t.result()

            deep_rows = [r for r in self.trace[t0_deep:] if r.get("stage") == "solver"]
            _ingest_solvers([_tval(t) for t in sol_tasks], deep_buds, deep_rows, candidates, cand_trunc, cand_budget)
            suites = _expand_suites([_tval(t) for t in test_tasks], existing=suites)
        else:
            # Small-lane direct path (< 8 lanes)
            ladder = (192, 384, 768, 1280)
            buds = [ladder[i % len(ladder)] for i in range(nsol)]
            trace_start = len(self.trace)
            res = await asyncio.gather(
                *(_make_solver_coro(i, buds[i], False) for i in range(nsol)),
                *(_make_test_coro(i) for i in range(ntests)),
            )
            solver_rows = [r for r in self.trace[trace_start:] if r.get("stage") == "solver"]
            _ingest_solvers(res[:nsol], buds, solver_rows, candidates, cand_trunc, cand_budget)
            suites = _expand_suites(res[nsol:])

        _need_post_wave_spec = bool(self.specialist_endpoint and self.specialist_model and not _specialist_sniper_ran)
        if _need_post_wave_spec and self.exclusive_swap and candidates and suites:
            # On <= 48 GB exclusive-swap hardware, check if primary ALREADY reached clean 100% consensus
            # across >= 3 valid blind tests before paying a Metal weight swap (~14s round-trip).
            _pre_vflags = await asyncio.gather(*(suite_is_valid(s) for s in suites))
            _pre_useful = [s for s, keep in zip(suites, _pre_vflags) if keep]
            if (len(_pre_useful) + len(stdio_public_ex)) >= 2:
                async def _pre_all_ok(c_src: str) -> bool:
                    if cand_trunc.get(c_src, False):
                        return False
                    chk = await asyncio.gather(*(check_detail(c_src, s) for s in ["", *_pre_useful]))
                    if not all(ok for ok, _ in chk):
                        return False
                    if stdio_public_ex:
                        st_chk = await asyncio.gather(
                            *(check_stdio_example(c_src, inp_s, exp_s) for inp_s, exp_s in stdio_public_ex)
                        )
                        if not all(ok for ok, _, _ in st_chk):
                            return False
                    return True
                _pre_flags = await asyncio.gather(*(_pre_all_ok(c) for c in candidates))
                _pre_perf_cnt = sum(cand_votes.get(c, 1) for c, ok in zip(candidates, _pre_flags) if ok)
                if _pre_perf_cnt >= 2:
                    _need_post_wave_spec = False
                    _specialist_sniper_ran = True
                    self.trace.append(
                        dict(
                            stage="exclusive_swap_skip_consensus",
                            perfect_primary=_pre_perf_cnt,
                            valid_tests=len(_pre_useful) + len(stdio_public_ex),
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Exclusive-Swap Skip] {_pre_perf_cnt} primary candidates already passed 100% of "
                        f"{len(_pre_useful) + len(stdio_public_ex)} valid tests -> skipping specialist swap (0s overhead)!\n"
                    )

        if _need_post_wave_spec:
            _specialist_sniper_ran = True
            await self._progress(
                f"[ApexSwarm · Specialist Sniper] Launching 1 sequential clean-room 4-bit candidate on {self.specialist_model} (0 Metal contention)...\n"
            )
            t0_spec2 = len(self.trace)
            spec_eff2 = self._specialist_effort()
            spec_raw2 = await self.ask(
                "solver",
                "Implement the complete requested solution cleanly and thoroughly from scratch, adhering literally to every edge case in <problem>. Output ONLY the final executable code.",
                8192,
                0 if spec_eff2 == "none" else 896,
                effort=spec_eff2,
                use_specialist=True,
            )
            spec_rows2 = [r for r in self.trace[t0_spec2:] if r.get("specialist")]
            spec_trunc2 = bool(spec_rows2 and spec_rows2[-1].get("finish") == "length")
            spec_code2 = extract_code_block(spec_raw2, kind)
            if js and spec_code2:
                spec_code2 = re.sub(r"^\s*export\s+(?:default\s+)?", "", spec_code2, flags=re.M)
            if spec_code2:
                specialist_cands.add(spec_code2)
                if spec_code2 not in candidates:
                    candidates.append(spec_code2)
                    cand_trunc[spec_code2] = spec_trunc2
                    cand_budget[spec_code2] = 1280
                else:
                    cand_trunc[spec_code2] = cand_trunc[spec_code2] and spec_trunc2
                    cand_budget[spec_code2] = max(cand_budget[spec_code2], 1280)

        def _extract_or_raw_code(raw_text: str) -> str:
            extracted = extract_code_block(raw_text, kind)
            if js and extracted:
                extracted = re.sub(r"^\s*export\s+(?:default\s+)?", "", extracted, flags=re.M)
            if extracted:
                return extracted
            cleaned = (raw_text or "").strip()
            if not cleaned:
                return ""
            if not js and is_valid_python_syntax(cleaned) and any(k in cleaned for k in ("def ", "class ", "import ", "print(", "input(")):
                return cleaned
            if js and any(k in cleaned for k in ("function ", "const ", "let ", "class ", "=>")):
                return re.sub(r"^\s*export\s+(?:default\s+)?", "", cleaned, flags=re.M)
            return ""

        if not candidates:
            # Step 1: Collect longest captured reasoning trace from truncated solvers
            best_reason = ""
            for r in self.trace:
                if r.get("stage") in ("solver", "fast_solver") and r.get("reasoning"):
                    r_str = str(r["reasoning"])
                    if len(r_str) > len(best_reason):
                        best_reason = r_str
            # Step 2: Code Headroom Escalation (16,384 tokens UNCAPPED, bypassing 8192 cap!)
            # On Splash 1.7.3, Inkling opens its own <think> even with effort=none, so hard algorithmic
            # problems need >8192 tokens to finish reasoning and emit code cleanly.
            tried_headroom = False
            if best_reason:
                tried_headroom = True
                await self._progress(
                    "[ApexSwarm · Code Headroom + Thought-Harvest] Solvers hit 8K cap -> escalating uncapped 16K harvest lane with captured analysis...\n"
                )
                th_raw = await self.ask(
                    "headroom_harvest",
                    "You already derived the core algorithm in the partial reasoning trace below, but hit the token limit before emitting code. "
                    "Finish the final step concisely without restarting from scratch, and output ONLY the complete, clean, runnable final code:\n\n"
                    "<partial_analysis>\n" + best_reason[-6000:] + "\n</partial_analysis>",
                    24576,
                    512,
                    effort="none",
                )
                th_code = _extract_or_raw_code(th_raw)
                if th_code:
                    candidates.append(th_code)
                    cand_trunc[th_code] = False
                    cand_budget[th_code] = 1536
                    self.trace.append(dict(stage="thought_harvest_hit", kind=kind, reason_chars=len(best_reason)))
                else:
                    for r in reversed(self.trace):
                        if r.get("stage") == "headroom_harvest" and r.get("reasoning"):
                            if len(str(r["reasoning"])) > len(best_reason):
                                best_reason = str(r["reasoning"])
                            break
            if not candidates and not tried_headroom:
                await self._progress(
                    "[ApexSwarm · Code Headroom Escalation] Launching 1 uncapped 16K solver lane...\n"
                )
                hr_raw = await self.ask(
                    "headroom_solver",
                    "Implement the complete requested solution cleanly and concisely. Output ONLY the final executable code.",
                    24576,
                    1536,
                    effort="medium",
                )
                hr_code = _extract_or_raw_code(hr_raw)
                if hr_code:
                    candidates.append(hr_code)
                    cand_trunc[hr_code] = False
                    cand_budget[hr_code] = 1536
                    self.trace.append(dict(stage="code_headroom_hit", kind=kind))
                else:
                    for r in reversed(self.trace):
                        if r.get("stage") in ("headroom_solver", "headroom_harvest") and r.get("reasoning"):
                            if len(str(r["reasoning"])) > len(best_reason):
                                best_reason = str(r["reasoning"])
                            break
            # Step 3: Guaranteed zero-thinking transcriber on fast Kapitsa backend (strictly obeys reasoning_effort="none"!)
            if not candidates and self.fast_transcribe_endpoint and self.fast_transcribe_model:
                await self._progress(
                    "[ApexSwarm · Fast Transcriber] Transcribing captured Inkling analysis into executable code (reasoning_effort=none)...\n"
                )
                ft_prompt = (
                    "Transcribe the algorithm and solution from the analysis below into clean, complete, runnable code. "
                    "Output ONLY the final code block.\n\n<partial_analysis>\n" + best_reason[-5500:] + "\n</partial_analysis>"
                    if best_reason
                    else "Implement the complete requested solution directly and concisely. Output only the final code."
                )
                ft_raw = await self.ask("fast_harvest", ft_prompt, 4096, 0, effort="none")
                ft_code = _extract_or_raw_code(ft_raw)
                if ft_code:
                    candidates.append(ft_code)
                    cand_trunc[ft_code] = False
                    cand_budget[ft_code] = 192
                    self.trace.append(dict(stage="fast_harvest_hit", kind=kind))
        if not candidates:
            raise RuntimeError("All solver responses were empty")

        if self.photon_codet_enabled and not js:
            photon_suites = await self._maybe_photon_codet_suites(candidates, suites)
            if photon_suites:
                merged_suites = list(suites)
                for p_suite in photon_suites:
                    for part in split_python_test_suite(p_suite):
                        if part and part not in merged_suites:
                            suite_family.setdefault(part, "photon_uptrain")
                            merged_suites.append(part)
                suites = list(dict.fromkeys(s for s in merged_suites if s))[:20]

        valid_flags = await asyncio.gather(*(suite_is_valid(s) for s in suites))
        useful = [s for s, keep in zip(suites, valid_flags) if keep]

        # Mandatory protected checks: public STDIN/STDOUT examples from <problem> are ALWAYS evaluated
        # across every lane/stage (including 4L, Stage B, and final repair) and NEVER auto-dropped!
        def _format_stdio_label(j_ex: int, inp_s: str, exp_s: str) -> str:
            return f"# PUBLIC STDIN EXAMPLE #{j_ex + 1}\n# Input: {inp_s.strip()[:120]!r}\n# Expected stdout: {exp_s.strip()[:120]!r}"

        async def vector_timed(c):
            suite_res = await asyncio.gather(*(check_timed(c, s) for s in ["", *useful]))
            if stdio_public_ex:
                stdio_res = await asyncio.gather(
                    *(check_stdio_example(c, inp_s, exp_s) for inp_s, exp_s in stdio_public_ex)
                )
            else:
                stdio_res = []
            all_res = [*suite_res, *stdio_res]
            vec = tuple(ok for ok, _, _ in all_res)
            errs = [err for _, err, _ in all_res]
            total_ms = sum(ms for _, _, ms in all_res)
            return vec, errs, total_ms

        v_results = await asyncio.gather(*(vector_timed(c) for c in candidates))
        vectors = [r[0] for r in v_results]
        cand_errs = [r[1] for r in v_results]
        cand_ms = [r[2] for r in v_results]

        # Conditioned 0%-pass test audit: instead of blindly dropping every test that fails on 100%
        # of valid candidates, audit semantic AssertionError suites (2/2 VALID required) to rescue
        # legitimate bug-catchers exposing a bug shared across all candidates!
        # Public STDIN/STDOUT example slots at the tail of `vectors` are ALWAYS protected.
        n_stdio = len(stdio_public_ex)
        valid_cands_idx = [i for i, v in enumerate(vectors) if v and v[0]]
        rescued_suites: list[str] = []
        kept_suite_weights: list[float] = [1.0] * len(useful)
        if useful and valid_cands_idx:
            # Ensure specialist_cands carry orthogonal family labels even if ingested via post-wave sniper
            for sc in specialist_cands:
                cand_family[sc] = spec_family

            v4v_weights = [1.0] * len(useful)
            contested_idx: list[int] = []
            if self.v4v_guard_enabled:
                pass_mat = [
                    [1 if vectors[ci][1 + j] else 0 for j in range(len(useful))]
                    for ci in valid_cands_idx
                ]
                c_fams = [
                    spec_family if candidates[ci] in specialist_cands else cand_family.get(candidates[ci], prim_family)
                    for ci in valid_cands_idx
                ]
                s_fams = [suite_family.get(s, prim_family) for s in useful]
                v4v_weights, contested_idx = apex_verify_guards.v4v_suite_weights(pass_mat, c_fams, s_fams)

            passing_idx = [
                j
                for j in range(len(useful))
                if any(vectors[ci][1 + j] for ci in valid_cands_idx)
            ]
            all_fail_idx = [j for j in range(len(useful)) if j not in passing_idx]
            rescued_idx: list[int] = []
            if all_fail_idx:
                # V4V Cross-Family 0%-pass quarantine: when >=2 orthogonal model families and >=3 candidates
                # ALL fail an unpinned blind test (v4v_weights[j] == 0.0), quarantine it directly.
                v4v_zero_q = [j for j in all_fail_idx if self.v4v_guard_enabled and v4v_weights[j] == 0.0]
                if v4v_zero_q:
                    self.trace.append(dict(stage="v4v_zero_pass_quarantined", count=len(v4v_zero_q), indices=v4v_zero_q))
                auditable_zero = [j for j in all_fail_idx if j not in v4v_zero_q]
                _struct_err_re = re.compile(
                    r"(SyntaxError:\s*(?:invalid syntax|unterminated|unexpected EOF|was never closed|leading zeros)|"
                    r"NameError|ImportError|ModuleNotFoundError|AttributeError|"
                    r"time limit exceeded|missing \d+ required positional|takes \d+ positional argument|unexpected keyword argument)",
                    re.I,
                )
                audit_candidates: list[tuple[int, list[str]]] = []
                for j in auditable_zero:
                    errs_j = [_summarize_sandbox_error(cand_errs[ci][1 + j]) for ci in valid_cands_idx]
                    errs_j = [e for e in errs_j if e and not _struct_err_re.search(e)]
                    if not errs_j:
                        continue
                    audit_candidates.append((j, errs_j))
                if audit_candidates:
                    to_audit = audit_candidates[:2]
                    audit_flags = await asyncio.gather(
                        *(self.audit_test_suite(useful[j], errs_j) for j, errs_j in to_audit)
                    )
                    for (j, _), keep_valid in zip(to_audit, audit_flags):
                        if keep_valid:
                            rescued_idx.append(j)
                            rescued_suites.append(useful[j])
                            v4v_weights[j] = 1.0
                    if rescued_idx:
                        self.trace.append(
                            dict(stage="audit_test_rescued", count=len(rescued_idx), indices=rescued_idx)
                        )
                        await self._progress(
                            f"[ApexSwarm · Test Audit] Rescued {len(rescued_idx)} verified 0%-pass test(s) exposing a shared bug!\n"
                        )

            # V4V Contested-Suite Audit: audit minority blind tests that split otherwise-valid candidates
            # (e.g. a hyper-literal same-family blind test rejecting an orthogonal specialist or majority).
            quarantined_contested: set[int] = set()
            if self.v4v_guard_enabled and contested_idx:
                to_audit_c = contested_idx[:2]
                c_err_lists = [
                    [
                        _summarize_sandbox_error(cand_errs[ci][1 + j])
                        for ci in valid_cands_idx
                        if not vectors[ci][1 + j] and cand_errs[ci][1 + j]
                    ]
                    for j in to_audit_c
                ]
                c_flags = await asyncio.gather(
                    *(self.audit_test_suite(useful[j], errs_j, contested=True) for j, errs_j in zip(to_audit_c, c_err_lists))
                )
                for j, is_valid_c in zip(to_audit_c, c_flags):
                    if is_valid_c:
                        v4v_weights[j] = 1.0
                    else:
                        v4v_weights[j] = 0.0
                        quarantined_contested.add(j)
                if quarantined_contested:
                    self.trace.append(
                        dict(
                            stage="v4v_contested_quarantined",
                            count=len(quarantined_contested),
                            indices=sorted(quarantined_contested),
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · V4V Guard] Quarantined {len(quarantined_contested)} contested minority blind test(s)!\n"
                    )

            keep_idx = sorted((set(passing_idx) - quarantined_contested) | set(rescued_idx))
            if not keep_idx and passing_idx:
                keep_idx = passing_idx
            kept_suite_weights = [v4v_weights[j] for j in keep_idx]
            if len(keep_idx) < len(useful):
                n_old_useful = len(useful)
                useful = [useful[j] for j in keep_idx]
                vectors = [
                    tuple([v[0], *(v[1 + j] for j in keep_idx), *(v[1 + n_old_useful :] if n_stdio else ())])
                    for v in vectors
                ]

        groups = Counter(vectors)
        trunc_flags = [cand_trunc.get(c, False) for c in candidates]
        budget_scores = [cand_budget.get(c, 0) for c in candidates]

        w2_cvar: list[float] = [0.0 for _ in candidates]
        w2_quant_used = 0
        if _is_quant_sim and os.environ.get("APEX_V4_W2_CVAR", "").strip() == "1" and _saved_q_harnesses and candidates and not js:
            async def _eval_w2_qharness(c_src: str, h_src: str) -> float | None:
                full_q_src = c_src + "\n\n" + h_src
                async with gate:
                    proc = await asyncio.to_thread(apex_sandbox.execute, full_q_src, node=None, timeout=5)
                if proc.returncode != 0:
                    return None
                m_sc = re.search(r"APEX_QUANT_SCORES:\s*(\[[^\]]+\])", proc.stdout)
                if not m_sc:
                    return None
                try:
                    arr = json.loads(m_sc.group(1))
                    if isinstance(arr, list) and arr:
                        return apex_v4_arena.compute_maximin_cvar_score([float(x) for x in arr])
                except Exception:
                    pass
                return None

            for _hs in _saved_q_harnesses:
                h_scores = await asyncio.gather(*(_eval_w2_qharness(c, _hs) for c in candidates))
                valid_vals = [v for v in h_scores if v is not None and v > -1e8]
                if len(valid_vals) >= 2 and (max(valid_vals) - min(valid_vals) > 1e-6 or max(valid_vals) > 0):
                    w2_quant_used += 1
                    vmin, vmax = min(valid_vals), max(valid_vals)
                    span = max(1e-6, vmax - vmin)
                    for ci, sc in enumerate(h_scores):
                        if sc is not None and sc > -1e8:
                            w2_cvar[ci] += (sc - vmin) / span
                        else:
                            w2_cvar[ci] -= 0.5

        cand_hygiene_issues = [
            [] if (js or not self.ast_hygiene_enabled) else apex_verify_guards.check_python_hygiene(c)
            for c in candidates
        ]
        cand_hygiene_clean = [len(iss) == 0 for iss in cand_hygiene_issues]
        cand_no_fatal_static = [not apex_verify_guards.has_fatal_python_hygiene(iss) for iss in cand_hygiene_issues]

        def _rank_key(i: int):
            # Prioritize: syntax valid -> non-truncated -> no fatal static regex error -> safe imports (v4) -> public stdio passes -> V4V weighted passes -> total passes -> Wave-2 CVaR -> deep budget -> consensus -> speed tier -> AST hygiene -> Surprisal (100%-passing AST-clean only)
            v = vectors[i]
            stdio_passes = sum(v[-n_stdio:]) if n_stdio else 0
            safe_ok = not cand_unsafe_imp.get(candidates[i], False)
            n_u = len(useful)
            w_suite = (
                round(sum(w for ok, w in zip(v[1 : 1 + n_u], kept_suite_weights) if ok), 4)
                if (self.v4v_guard_enabled and n_u > 0 and len(kept_suite_weights) == n_u)
                else float(sum(v[1 : 1 + n_u]))
            )
            surp_tb = (
                round(cand_surprisal.get(candidates[i], 0.0), 4)
                if (self.logprobs_conf_enabled and v and all(v) and not trunc_flags[i] and cand_hygiene_clean[i])
                else 0.0
            )
            return (
                v[0],
                not trunc_flags[i],
                cand_no_fatal_static[i],
                safe_ok,
                stdio_passes,
                w_suite,
                sum(v),
                round(w2_cvar[i], 4) if w2_quant_used > 0 else 0.0,
                budget_scores[i] >= 1024,
                (
                    round(
                        sum(
                            max(1.0, judgefolio_family_weight(cand_family.get(candidates[k], self.model)))
                            if candidates[k] in specialist_cands
                            else judgefolio_family_weight(cand_family.get(candidates[k], self.model))
                            for k in range(len(candidates))
                            if vectors[k] == v and not trunc_flags[k]
                        ),
                        4,
                    )
                    if (self.judgefolio_enabled and len(set(cand_family.values())) >= 2)
                    else float(groups[v])
                ),
                groups[v],
                _speed_tier(cand_ms[i]),
                cand_hygiene_clean[i],
                surp_tb,
            )

        ranked = sorted(range(len(candidates)), key=_rank_key, reverse=True)
        best = ranked[0]

        # Behavioral Differential Probe (CodeForge v7): when >=2 distinct valid candidates tie on
        # the top pass vector, probe observed outputs WITHOUT asserts to uncover hidden disagreements!
        diff_info: dict | None = None
        diff_diverged = False
        diff_other_idx: int | None = None
        top_tied = [
            i for i in ranked
            if vectors[i] == vectors[best] and vectors[i][0] and not trunc_flags[i]
        ]
        if len(top_tied) >= 2:
            probe_sentinel = "APEX_PROBE_DONE"
            probe_end = f"console.log('{probe_sentinel}')" if js else f"print('{probe_sentinel}')"
            raw_probe = await self.ask(
                "diff_probe",
                f"Write a short, assertion-free {lang} behavioral probe (under 30 lines) APPENDED after the "
                "candidate implementation. Call the required API on 6-10 diverse concrete and edge-case inputs "
                "(including empty/boundary/tie/nested/ordering cases) and print each observed result on its own line "
                + ("using console.log(JSON.stringify(...))" if js else "using print(repr(...))")
                + ". Wrap each call in try/except so one error does not abort later cases. NO assert statements, "
                "NO expected answers, NO solution implementation. Output code only.",
                2560,
                128,
            )
            probe_code = extract_code_block(raw_probe, kind)
            if probe_code and (js or is_valid_python_syntax(probe_code)):
                async def _run_probe(cand_src: str) -> tuple[bool, str]:
                    src = cand_src + "\n\n" + probe_code + "\n" + probe_end
                    if not js and "from __future__ import annotations" not in cand_src:
                        src = "from __future__ import annotations\n" + src
                    async with gate:
                        proc = await asyncio.to_thread(apex_sandbox.execute, src, node=node, timeout=5)
                    ok_p = proc.returncode == 0 and proc.stdout.rstrip().endswith(probe_sentinel)
                    if not ok_p:
                        return False, ""
                    body_out = proc.stdout.rstrip()[: -len(probe_sentinel)]
                    return True, _normalize_probe_output(body_out)

                probe_targets = top_tied[:4]
                probe_res = await asyncio.gather(*(_run_probe(candidates[i]) for i in probe_targets))
                valid_probe_outs = [
                    (i, out_s) for i, (ok_p, out_s) in zip(probe_targets, probe_res) if ok_p and out_s
                ]
                distinct_outs: dict[str, int] = {}
                for ci, out_s in valid_probe_outs:
                    distinct_outs.setdefault(out_s, ci)
                if len(distinct_outs) >= 2:
                    items_d = list(distinct_outs.items())
                    (out_a, idx_a), (out_b, idx_b) = items_d[0], items_d[1]
                    ref_verdict = await self.referee_diff(
                        candidates[idx_a], candidates[idx_b], probe_code, out_a, out_b
                    )
                    diff_info = dict(
                        probe=probe_code[:1600],
                        pair=[idx_a, idx_b],
                        outputs={str(idx_a): out_a[:800], str(idx_b): out_b[:800]},
                        referee=ref_verdict,
                    )
                    self.trace.append(dict(stage="diff_probe_divergence", **diff_info))
                    await self._progress(
                        f"[ApexSwarm · DiffProbe] Exposed hidden behavioral divergence between tied candidates ({idx_a} vs {idx_b}) -> referee={ref_verdict}\n"
                    )
                    if ref_verdict == "A":
                        best = idx_a
                        diff_other_idx = idx_b
                    elif ref_verdict == "B":
                        best = idx_b
                        diff_other_idx = idx_a
                    else:
                        best = idx_a
                        diff_other_idx = idx_b
                        diff_diverged = True

        matrix_entry = dict(
            suites=useful,
            candidates=candidates,
            vectors=vectors,
            elapsed_ms=cand_ms,
            truncated=trunc_flags,
            ranking=ranked,
            rescued_suites=list(rescued_suites),
            stdio_examples=stdio_public_ex,
            diff_diverged=diff_diverged,
        )
        if diff_info is not None:
            matrix_entry["diff_probe"] = diff_info
        self.matrix.append(matrix_entry)

        # Only early-exit without discriminator/review when >=3 valid tests, a deep (>=768) candidate
        # agrees on 100% pass (including ALL public STDIN/STDOUT examples!), AND no unresolved diff_probe divergence or rescued shared-bug test exists!
        deep_agrees = any(
            vectors[i] == vectors[best] and budget_scores[i] >= 768 and not trunc_flags[i]
            for i in range(len(candidates))
        )
        _brute_fuzz_ran = False

        async def _maybe_sound_brute_fuzz(cur_best_idx: int, extra_candidates: list[str] | None = None) -> str | None:
            nonlocal _brute_fuzz_ran
            if _brute_fuzz_ran or js or (not self.enable_brute_fuzz) or len(stdio_public_ex) < 2 or not candidates:
                return None
            _brute_fuzz_ran = True
            fuzz_raw = await self.ask(
                "brute_fuzzer",
                apex_brute_fuzzer.build_brute_fuzzer_prompt(self.p.prompt, stdio_public_ex),
                2560,
                512,
            )
            fuzz_src = extract_code_block(fuzz_raw, "python")
            if not fuzz_src:
                return None
            oracle = await asyncio.to_thread(
                apex_brute_fuzzer.run_sound_brute_oracle, fuzz_src, stdio_public_ex
            )
            self.trace.append(
                dict(
                    stage="brute_oracle",
                    sound=oracle.sound,
                    samples_passed=oracle.samples_passed,
                    samples_total=oracle.samples_total,
                    pairs=len(oracle.oracle_pairs),
                    error=oracle.error[:200],
                )
            )
            if not (oracle.sound and oracle.oracle_pairs):
                return None
            pool_codes: list[tuple[str, float]] = [(candidates[cur_best_idx], cand_ms[cur_best_idx])]
            for extra_c in (extra_candidates or []):
                if extra_c and all(extra_c != pc for pc, _ in pool_codes):
                    pool_codes.append((extra_c, cand_ms[cur_best_idx]))
            for idx in range(len(candidates)):
                if len(pool_codes) >= 4:
                    break
                if (
                    idx != cur_best_idx
                    and not trunc_flags[idx]
                    and (not n_stdio or sum(vectors[idx][-n_stdio:]) == n_stdio)
                    and all(candidates[idx] != pc for pc, _ in pool_codes)
                ):
                    pool_codes.append((candidates[idx], cand_ms[idx]))
            fuzz_results = await asyncio.gather(
                *(
                    asyncio.to_thread(
                        apex_brute_fuzzer.eval_candidate_on_oracle_pairs,
                        code_c,
                        oracle.oracle_pairs,
                    )
                    for code_c, _ in pool_codes
                )
            )
            best_pos, best_f_res = max(
                enumerate(fuzz_results),
                key=lambda item: (item[1].passed, _speed_tier(pool_codes[item[0]][1]), -item[1].runtime_ms),
            )
            best_f_code = pool_codes[best_pos][0]
            if best_pos != 0 and best_f_res.passed > fuzz_results[0].passed:
                self.trace.append(
                    dict(
                        stage="brute_fuzz_promote_sibling",
                        old_passed=fuzz_results[0].passed,
                        new_passed=best_f_res.passed,
                        total=best_f_res.total,
                    )
                )
                await self._progress(
                    f"[ApexSwarm · Sound Brute Fuzzer] Promoted sibling ({best_f_res.passed}/{best_f_res.total} vs {fuzz_results[0].passed}/{best_f_res.total}).\n"
                )
                return best_f_code
            # T3b: Hedge Cumulative Counterexample Bank (arXiv:2612.10817) — accumulate every CE and verify 0 regressions!
            for _inp_s, _exp_s in stdio_public_ex:
                self.ce_bank.add_stdio_ce(_inp_s, _exp_s)
            if (not best_f_res.perfect) and best_f_res.minimal_ce is not None:
                cur_code = best_f_code
                cur_res = best_f_res
                for _ce_round in range(2):
                    if cur_res.perfect or cur_res.minimal_ce is None or self.dmtd.in_reserve_window():
                        break
                    _ce_inp = getattr(cur_res.minimal_ce, "input_text", None) or getattr(cur_res.minimal_ce, "inp", "")
                    _ce_exp = getattr(cur_res.minimal_ce, "expected", "")
                    if _ce_inp and _ce_exp:
                        self.ce_bank.add_stdio_ce(str(_ce_inp), str(_ce_exp))
                    ce_prompt = apex_brute_fuzzer.build_counterexample_repair_prompt(
                        self.p.prompt, cur_code, cur_res.minimal_ce, mode="surgical"
                    )
                    if self.ce_bank.count() > 1:
                        ce_prompt += (
                            f"\n\n[HEDGE CUMULATIVE CE BANK] Your repair will be checked against ALL "
                            f"{self.ce_bank.count()} stored counterexamples & public I/O cases — do NOT regress any prior case."
                        )
                    ce_raw = await self.ask(
                        "ce_repair",
                        ce_prompt,
                        4096,
                        768,
                        use_specialist=bool(self.specialist_endpoint and self.specialist_model) and (_ce_round == 0),
                    )
                    ce_src = extract_code_block(ce_raw, "python")
                    if not (ce_src and is_valid_python_syntax(ce_src)):
                        break
                    ce_vec, _, _ = await vector_timed(ce_src)
                    ce_stdio_ok = (not n_stdio) or (sum(ce_vec[-n_stdio:]) == n_stdio)
                    if not ce_stdio_ok:
                        break
                    ce_bank_ok, ce_bank_tot, _ = await asyncio.to_thread(self.ce_bank.verify_sync, ce_src)
                    ce_fuzz = await asyncio.to_thread(
                        apex_brute_fuzzer.eval_candidate_on_oracle_pairs,
                        ce_src,
                        oracle.oracle_pairs,
                    )
                    self.trace.append(
                        dict(
                            stage="brute_fuzz_ce_repair",
                            round=_ce_round + 1,
                            old_passed=cur_res.passed,
                            new_passed=ce_fuzz.passed,
                            total=ce_fuzz.total,
                            ce_bank_passed=ce_bank_ok,
                            ce_bank_total=ce_bank_tot,
                        )
                    )
                    if ce_fuzz.passed > cur_res.passed and (ce_bank_tot == 0 or ce_bank_ok == ce_bank_tot):
                        cur_code = ce_src
                        cur_res = ce_fuzz
                        self.dmtd.record_round((ce_fuzz.passed, ce_bank_ok), cur_code)
                    else:
                        if self.dmtd.record_round((cur_res.passed, ce_bank_ok), cur_code) == "commit":
                            break
                if cur_code != best_f_code:
                    await self._progress(
                        f"[ApexSwarm · Sound Brute Fuzzer + Hedge CE Bank] Counterexample repair rescued solution "
                        f"({best_f_res.passed}->{cur_res.passed}/{cur_res.total}, bank={self.ce_bank.count()}).\n"
                    )
                    return cur_code
            return None

        _cov_fuzz_ran = False

        async def _maybe_cov_guided_fuzz(
            cur_best_idx: int,
            *,
            candidate_override: str | None = None,
        ) -> str | None:
            """T3a: SWE-Fuzz coverage-guided targeted test generation + V4V-gated ce_repair (arXiv:2612.11350)."""
            nonlocal _cov_fuzz_ran
            if (
                _cov_fuzz_ran
                or js
                or (not self.cov_fuzz_enabled)
                or (not candidates and not candidate_override)
                or self.dmtd.in_reserve_window()
            ):
                return None
            cand_src = candidate_override if candidate_override else candidates[cur_best_idx]
            if len(cand_src.splitlines()) < 18:
                return None
            _cov_fuzz_ran = True
            cov = await asyncio.to_thread(
                apex_sandbox.execute_with_coverage,
                cand_src,
                useful,
                timeout=5,
                input_texts=[inp for inp, _ in stdio_public_ex] if stdio_public_ex else None,
            )
            uncov = cov.get("uncovered_lines") or []
            cov_ratio = float(cov.get("coverage_ratio", 1.0))
            self.trace.append(
                dict(
                    stage="swe_fuzz_coverage",
                    coverage_ratio=cov_ratio,
                    uncovered_count=len(uncov),
                    executable_count=len(cov.get("executable_lines") or []),
                )
            )
            if (cov_ratio >= 0.95 or len(uncov) < 2) and len(useful) >= 2:
                return None
            uncov_block = "\n".join(f"  L{ln}: {txt}" for ln, txt in uncov[:10])
            cov_prompt = (
                "Write ONLY 1 concise standalone Python 3 assert test snippet (<35 lines, no prose) "
                "grounded strictly in <problem> that exercises ALL listed grammar/API features and the UNTESTED "
                "branches below of the current candidate to expose any runtime or logic bug:\n"
                f"Uncovered lines (coverage={cov_ratio * 100:.1f}%):\n{uncov_block or '(sparse existing tests)'}\n\n"
                f"Candidate excerpt:\n```python\n{cand_src[:3500]}\n```"
            )
            raw_cov_test = await self.ask("blind_test", cov_prompt, 1280, 256)
            cov_suite = extract_code_block(raw_cov_test, "python")
            if not cov_suite or not await suite_is_valid(cov_suite):
                return None
            cand_ok, cand_err = await check_detail(cand_src, cov_suite)
            if cand_ok:
                self.folio.add_lemma("swe_fuzz_pass", cov_suite.splitlines()[0][:120])
                return None
            # Current candidate FAILED cov_suite -> check siblings and audit with V4V before acting!
            cov_results = await asyncio.gather(*(check(c_src, cov_suite) for c_src in candidates[:6]))
            err_brief = _summarize_sandbox_error(cand_err) or "failed on current top candidate"
            # Guard against broken test calling wrong API name / missing import when nobody passes
            if not any(cov_results) and re.search(
                r"(NameError|ImportError|ModuleNotFoundError|time limit exceeded|missing \d+ required positional|takes \d+ positional argument|unexpected keyword argument)",
                err_brief,
                re.I,
            ):
                return None
            # Require V4V audit whenever v4v_guard is enabled OR nobody passed (shared bug repair)
            if self.v4v_guard_enabled or not any(cov_results):
                ok_audit = await self.audit_test_suite(cov_suite, [err_brief], contested=True)
                if not ok_audit:
                    self.folio.add_nogood("cov_suite_rejected", "v4v_rejected_cov_suite", ["cov_fuzz"])
                    return None
            self.ce_bank.add_suite_ce(cov_suite)
            passing_siblings = [
                i for i in range(min(len(candidates), len(cov_results)))
                if cov_results[i] and (candidate_override is not None or i != cur_best_idx) and not trunc_flags[i]
                and (not n_stdio or sum(vectors[i][-n_stdio:]) == n_stdio)
                and sum(vectors[i]) >= sum(vectors[cur_best_idx]) - 1
            ]
            if passing_siblings:
                winner_i = max(passing_siblings, key=lambda idx_s: (sum(vectors[idx_s]), _speed_tier(cand_ms[idx_s])))
                self.trace.append(
                    dict(
                        stage="swe_fuzz_promote_sibling",
                        old_idx=cur_best_idx,
                        new_idx=winner_i,
                        coverage_ratio=cov_ratio,
                    )
                )
                await self._progress(
                    f"[ApexSwarm · SWE-Fuzz Coverage] Uncovered-branch test ({cov_ratio * 100:.0f}% cov) exposed bug -> promoted sibling #{winner_i}.\n"
                )
                return candidates[winner_i]
            # No sibling passed the V4V-verified bug-exposing test -> run 1 targeted Hedge ce_repair!
            _rep_spec = bool(self.specialist_endpoint and self.specialist_model)
            _rep_eff = self._specialist_effort() if _rep_spec else "medium"
            rep_prompt = (
                "The current Python implementation FAILED a verified specification test. Fix the root cause cleanly "
                "without breaking any existing behavior, and output ONLY the complete runnable Python code.\n\n"
                f"Failing test:\n```python\n{cov_suite[:1600]}\n```\n"
                f"Error:\n{err_brief[:500]}\n\n"
                f"Current implementation:\n```python\n{cand_src[:14000]}\n```"
            )
            rep_raw = await self.ask(
                "ce_repair",
                rep_prompt,
                8192 if _rep_spec else 6144,
                0 if _rep_eff == "none" else 768,
                effort=_rep_eff,
                use_specialist=_rep_spec,
            )
            rep_code = _sanitize_cand(extract_code_block(rep_raw, "python"))
            if rep_code and rep_code != cand_src:
                rep_ok_cov, _ = await check_detail(rep_code, cov_suite)
                if rep_ok_cov:
                    rep_vec, _, _ = await vector_timed(rep_code)
                    _req_stdio = sum(vectors[cur_best_idx][-n_stdio:]) if n_stdio else 0
                    _rep_stdio = sum(rep_vec[-n_stdio:]) if n_stdio else 0
                    _hedge_ok = True
                    if self.ce_bank.count() > 0:
                        _hp, _ht, _ = await asyncio.to_thread(self.ce_bank.verify_sync, rep_code, timeout=4)
                        _hedge_ok = (_hp == _ht)
                    if rep_vec and rep_vec[0] and _rep_stdio >= _req_stdio and sum(rep_vec) >= sum(vectors[cur_best_idx]) and _hedge_ok:
                        self.trace.append(
                            dict(
                                stage="swe_fuzz_ce_repair_promoted",
                                coverage_ratio=cov_ratio,
                                err_brief=err_brief[:160],
                                used_specialist=_rep_spec,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · SWE-Fuzz CE-Repair] Repaired exposed bug ({err_brief[:90]}) passing 100% of verified suites!\n"
                        )
                        return rep_code
            return None

        async def _maybe_sim_verify_gate(cur_best_idx: int, cur_code: str) -> str:
            """Behavioral micro-simulator gate + trace-injected escalation + 0-token AST micro-polish."""
            if js or self.dmtd.in_reserve_window():
                return cur_code
            try:
                from inkling_lab import sim_verify as _sim_verify
            except Exception:
                return cur_code
            if not _sim_verify.is_sim_verify_enabled():
                return cur_code
            _arch, _ = _sim_verify.classify_prompt_archetype(self.p.prompt)
            if _arch == _sim_verify.PromptArchetype.GENERAL:
                return cur_code

            _req_stdio = sum(vectors[cur_best_idx][-n_stdio:]) if n_stdio else 0
            _req_total = sum(vectors[cur_best_idx])

            async def _ask_sim(sim_prompt: str, angle_idx: int) -> str:
                if angle_idx == 1 and self.specialist_endpoint and self.specialist_model:
                    return await asyncio.wait_for(
                        self.ask(
                            "sim_verify_gen",
                            sim_prompt,
                            1800,
                            0,
                            effort="none",
                            use_specialist=True,
                        ),
                        timeout=25.0,
                    )
                use_fast = bool(angle_idx == 0 and self.fast_endpoint and self.fast_model)
                return await asyncio.wait_for(
                    self.ask(
                        "sim_verify_gen",
                        sim_prompt,
                        1800,
                        0,
                        effort="minimal",
                        use_fast=use_fast,
                    ),
                    timeout=25.0,
                )

            _sim_rep_state = {"round": 0, "rescue_used": 0}
            _orth_env_raw = os.environ.get("APEX_ORTHOGONAL_RESCUE_MODEL")
            if _orth_env_raw is None:
                _is_cloud_stack = any(
                    h in (str(self.model or "") + " " + str(self.specialist_model or "")).lower()
                    for h in ("muse", "beam-", "deepseek-v4")
                )
                _orth_rescue_model = "glm-5-3-flash-2" if (_is_cloud_stack and self.parallel_specialist) else ""
            else:
                _orth_rescue_model = "" if _orth_env_raw.strip().lower() in ("0", "false", "no", "off", "none") else _orth_env_raw.strip()
            _orth_rescue_url = str(os.environ.get("APEX_ORTHOGONAL_RESCUE_URL") or "").strip()

            async def _ask_repair(rep_prompt: str) -> str:
                _sim_rep_state["round"] += 1
                _is_pivot = (
                    _sim_rep_state["round"] >= 2
                    or "STRUCTURAL MECHANISM PIVOT" in rep_prompt
                )
                # Bounded 1-call orthogonal reasoning rescue (e.g. kimi-k3 on Cloud or gemma-4 on Local):
                # Triggers STRICTLY ONCE on Round 2+ mechanism pivot when Round 1 failed to close the oracle gap!
                _use_orth_rescue = bool(
                    _is_pivot
                    and _orth_rescue_model
                    and _sim_rep_state["rescue_used"] == 0
                )
                # Round 1: fast/specialist surgical repair; Round 2+ pivot: orthogonal rescue (if configured) or primary deep reasoning!
                _use_spec = bool(
                    (not _is_pivot)
                    and _arch != _sim_verify.PromptArchetype.DISTRIBUTED_PROTOCOL
                    and self.specialist_endpoint
                    and self.specialist_model
                )
                _rep_max = 8192 if _is_pivot else (6144 if self.parallel_specialist else 5120)
                _rep_bud = 1536 if _is_pivot else 512
                _rep_eff = "medium" if _is_pivot else ("none" if _use_spec else "low")
                _rep_to = 75.0 if _is_pivot else 55.0
                _rep_model_ov = None
                _rep_ep_ov = None
                _rep_extra = None
                _orth_route = resolve_orthogonal_rescue_route(
                    round_idx=_sim_rep_state["round"],
                    rep_prompt=rep_prompt,
                    rescue_used=_sim_rep_state["rescue_used"],
                    rescue_model=_orth_rescue_model,
                    rescue_url=_orth_rescue_url,
                    fallback_endpoint=self.specialist_endpoint or self.endpoint,
                    max_tokens=int(os.environ.get("APEX_ORTHOGONAL_RESCUE_MAX_TOKENS", "16384") or "16384"),
                    timeout_s=float(os.environ.get("APEX_ORTHOGONAL_RESCUE_TIMEOUT", "165.0") or "165.0"),
                )
                if _orth_route is not None:
                    _sim_rep_state["rescue_used"] = 1
                    _rep_model_ov = _orth_route["model_override"]
                    _rep_ep_ov = _orth_route["endpoint_override"]
                    _rep_max = _orth_route["max_tokens"]
                    _rep_to = _orth_route["timeout_s"]
                    _rep_eff = _orth_route["effort"]
                    _rep_extra = _orth_route["extra_req"]
                    self.trace.append(
                        dict(
                            stage="sim_verify_orthogonal_rescue",
                            round=_sim_rep_state["round"],
                            rescue_model=_orth_rescue_model,
                            rescue_endpoint=_rep_ep_ov,
                        )
                    )
                    if self._progress is not None:
                        await self._progress(
                            f"[ApexSwarm · Orthogonal Rescue] Escalating Round {_sim_rep_state['round']} pivot to {_orth_rescue_model} (bounded 1-call)...\n"
                        )
                _rep_prompt_clean = (
                    rep_prompt
                    + "\nStrict sandbox constraint: use pure deterministic Python stdlib only; NEVER emit `from __future__ import ...`, `os`, `sys`, or `time`."
                    if (self.v4_enabled and not js)
                    else rep_prompt
                )
                _raw_rep = await asyncio.wait_for(
                    self.ask(
                        "sim_verify_repair",
                        _rep_prompt_clean,
                        _rep_max,
                        _rep_bud,
                        effort=_rep_eff,
                        use_specialist=_use_spec,
                        model_override=_rep_model_ov,
                        endpoint_override=_rep_ep_ov,
                        extra_req=_rep_extra,
                    ),
                    timeout=_rep_to,
                )
                if _raw_rep and self.v4_enabled and not js:
                    _rc = extract_code_block(_raw_rep, kind)
                    if _rc:
                        return "```python\n" + _sanitize_cand(_rc) + "\n```"
                return _raw_rep

            async def _verify_static(cand_src: str) -> bool:
                vec, _, _ = await vector_timed(cand_src)
                if not vec or not vec[0]:
                    return False
                _c_stdio = sum(vec[-n_stdio:]) if n_stdio else 0
                if _c_stdio < _req_stdio or sum(vec) < _req_total:
                    return False
                if self.ce_bank.count() > 0:
                    _hp, _ht, _ = await asyncio.to_thread(self.ce_bank.verify_sync, cand_src, timeout=4)
                    if _hp != _ht:
                        return False
                return True

            try:
                outcome = await _sim_verify.run_sim_verify_gate(
                    prompt=self.p.prompt,
                    candidates=candidates,
                    cur_best_idx=cur_best_idx,
                    cur_code=cur_code,
                    ask_sim_fn=_ask_sim,
                    ask_repair_fn=_ask_repair,
                    verify_static_fn=_verify_static,
                    executor=apex_sandbox.execute,
                    on_progress=self._progress,
                    max_repair_rounds=2 if _orth_rescue_model else 3,
                    wall_budget_s=(150.0 if _orth_rescue_model else (135.0 if self.parallel_specialist else 90.0)),
                )
            except Exception as _sim_exc:
                self.trace.append(dict(stage="sim_verify_error", error=str(_sim_exc)[:180]))
                return cur_code

            if outcome.activated and outcome.verified_sims > 0:
                self.trace.append(
                    dict(
                        stage="sim_verify_gate",
                        archetype=outcome.archetype,
                        verified_sims=outcome.verified_sims,
                        initial_score=outcome.initial_score,
                        final_score=outcome.final_score,
                        action=outcome.action,
                        rounds_run=getattr(outcome, "rounds_run", 0),
                        stop_reason=getattr(outcome, "stop_reason", ""),
                    )
                )
                if outcome.selected_code:
                    if (
                        outcome.final_score > outcome.initial_score + 0.05
                        and os.environ.get("APEX_PLAYBOOKS", "1").strip().lower() not in ("0", "false", "no", "off")
                    ):
                        _pb_pid = str(os.environ.get("APEX_PLAYBOOK_PROJECT_ID") or "").strip()
                        if _pb_pid:
                            try:
                                from inkling_lab import playbook_evolution as _pbe
                                _ev = _pbe.FailureEvidence.from_sim_verify(
                                    archetype=outcome.archetype,
                                    summary=f"{outcome.action}: {outcome.initial_score:.2f} -> {outcome.final_score:.2f}",
                                    counterexample_trace=str(getattr(outcome, "stop_reason", "")),
                                )
                                _pbe.PlaybookStore().record_verified_lesson(
                                    _pb_pid,
                                    _ev,
                                    fix_summary=f"SimVerify multi-round repair ({outcome.rounds_run} rounds) resolved {outcome.archetype} defect ({outcome.initial_score:.2f}->{outcome.final_score:.2f})",
                                    passed_oracle=True,
                                )
                            except Exception:
                                pass
                    await self._progress(
                        f"[ApexSwarm · SimVerify ({outcome.archetype})] {outcome.action} (rounds={getattr(outcome, 'rounds_run', 0)}): "
                        f"behavioral score {outcome.initial_score:.2f} -> {outcome.final_score:.2f}!\n"
                    )
                    return _sanitize_cand(outcome.selected_code)
            return cur_code

        top_agree_idxs = [
            i for i in range(len(candidates)) if vectors[i] == vectors[best] and not trunc_flags[i]
        ]
        cross_family_agrees = bool(
            specialist_cands
            and len(top_agree_idxs) >= 2
            and any(candidates[i] in specialist_cands for i in top_agree_idxs)
            and any(candidates[i] not in specialist_cands for i in top_agree_idxs)
        )
        self.dmtd.record_round(
            (sum(vectors[best][-n_stdio:]) if n_stdio else 0, sum(vectors[best])),
            candidates[best],
        )
        if self.dmtd.in_reserve_window() and not trunc_flags[best]:
            self.trace.append(dict(stage="dmtd_reserve_early_commit", kind=kind, elapsed_s=round(self.dmtd.elapsed_sec(), 1)))
            return candidates[best]
        if (
            (len(useful) + n_stdio) >= 2
            and (
                ((len(useful) + n_stdio) >= 3 and groups[vectors[best]] >= 3)
                or cross_family_agrees
            )
            and all(vectors[best])
            and not trunc_flags[best]
            and deep_agrees
            and not diff_diverged
            and not rescued_suites
        ):
            fuzz_pick = await _maybe_sound_brute_fuzz(best)
            if fuzz_pick is not None:
                return await _maybe_sim_verify_gate(best, fuzz_pick)
            cov_pick = await _maybe_cov_guided_fuzz(best)
            return await _maybe_sim_verify_gate(best, cov_pick if cov_pick is not None else candidates[best])

        if len(candidates) > 1 or rescued_suites or (n_stdio and not all(vectors[best][-n_stdio:])):
            other = None
            if len(candidates) > 1:
                other = (
                    diff_other_idx
                    if diff_other_idx is not None and diff_other_idx != best
                    else next((i for i in ranked[1:] if vectors[i] != vectors[best]), ranked[1])
                )
            def probe_note(a, b):
                if diff_info is None or {a, b} != set(diff_info["pair"]):
                    return ""
                out_map = diff_info["outputs"]
                verdict = diff_info["referee"]
                if a != diff_info["pair"][0] and verdict in ("A", "B"):
                    verdict = "A" if verdict == "B" else "B"
                return (
                    "\nObserved behavioral divergence on probe:\n"
                    f"Probe:\n{diff_info['probe'][:1000]}\n"
                    f"Candidate A output:\n{out_map[str(a)][:500]}\n"
                    f"Candidate B output:\n{out_map[str(b)][:500]}\n"
                    f"Referee verdict: {verdict}\n"
                )
            if len(candidates) > 1 and other is not None:
                # This test writer sees both parents (clipped to prevent prompt bloat) + any concrete diff_probe counterexample.
                discriminant = await self.ask(
                    "discriminator",
                    f"Write one concise runnable {lang} regression test (under 35 lines) for the "
                    "original API that distinguishes the following candidates. Derive expected result from the "
                    "spec. The test will be appended to each solution. Code only.\nA:\n"
                    + candidates[best][:12000]
                    + "\nB:\n"
                    + candidates[other][:12000]
                    + probe_note(best, other),
                    3072,
                    128,
                )
                extra = extract_code_block(discriminant, kind)
                if extra and await suite_is_valid(extra):
                    extra_res = await asyncio.gather(*(check_timed(c, extra) for c in candidates))
                    extra_passes = [ok for ok, _, _ in extra_res]
                    if any(extra_passes[i] for i in range(len(candidates)) if vectors[i][0]):
                        useful.append(extra)
                        if n_stdio:
                            vectors = [
                                tuple([*v[:-n_stdio], ep, *v[-n_stdio:]])
                                for v, ep in zip(vectors, extra_passes)
                            ]
                        else:
                            vectors = [tuple([*v, ep]) for v, ep in zip(vectors, extra_passes)]
                        cand_ms = [m + r[2] for m, r in zip(cand_ms, extra_res)]
                        groups = Counter(vectors)
                        ranked = sorted(range(len(candidates)), key=_rank_key, reverse=True)
                        best = ranked[0]

            parents = [best, *(i for i in ranked if i != best)][:2]
            if diff_info is not None and best in diff_info["pair"]:
                probe_peer = next(i for i in diff_info["pair"] if i != best)
                parents = [best, probe_peer]
            diff_note = probe_note(best, parents[1]) if len(parents) > 1 else ""
            n_u = len(useful)
            failures = [s for s, ok in zip(useful, vectors[best][1 : 1 + n_u]) if not ok]
            if n_stdio:
                for j_ex, (inp_s, exp_s) in enumerate(stdio_public_ex):
                    if not vectors[best][1 + n_u + j_ex]:
                        failures.insert(0, _format_stdio_label(j_ex, inp_s, exp_s))
            for rs in rescued_suites:
                if rs not in failures:
                    failures.insert(0, rs)
            fail_block = "\n".join(failures)[:2800]

            # Parallel Diverse Repair (or Sequential Cross-Family Repair when specialist is active to avoid Metal contention):
            # (1) surgical synthesis seeing top parents + (2) clean-room rewrite WITHOUT leader code!
            repair_start = len(self.trace)
            _surg_prompt = (
                "Synthesize a concise, complete, bug-free implementation (no truncation, no verbose comments) using the contract and these "
                "alternative implementations. Verified failing/disputed tests must be checked strictly against <problem>. Output only complete code.\n"
                + "\n\n".join(candidates[i][:7500] for i in parents)
                + "\nDisputed/failing tests:\n"
                + fail_block
                + diff_note
            )
            _clean_prompt = (
                "Write a clean, concise, independent bug-free implementation FROM SCRATCH adhering literally to <problem> "
                "(do not repeat common bugs). Pay special attention to the failing/disputed tests and observed edge cases below. "
                "Output only complete code.\n"
                + ("Failing/disputed tests to satisfy (verify against <problem>):\n" + fail_block if fail_block else "")
                + diff_note
            )
            if self.specialist_endpoint and self.specialist_model:
                _rep_eff = self._specialist_effort()
                _clean_coro = self.ask(
                    "repair_clean_room",
                    _clean_prompt,
                    8192 if self.parallel_specialist else 5632,
                    0 if _rep_eff == "none" else 768,
                    effort=_rep_eff,
                    use_specialist=True,
                )
                if self.parallel_specialist:
                    raw_surgical, raw_clean = await asyncio.gather(
                        self.ask("repair", _surg_prompt, 8192, 640),
                        _clean_coro,
                    )
                else:
                    raw_surgical = await self.ask("repair", _surg_prompt, 5632, 640)
                    raw_clean = await _clean_coro
            else:
                raw_surgical, raw_clean = await asyncio.gather(
                    self.ask("repair", _surg_prompt, 5632, 640),
                    self.ask("repair_clean_room", _clean_prompt, 5632, 640),
                )
            rep_rows = self.trace[repair_start:]
            surg_rows = [r for r in rep_rows if r.get("stage") == "repair"]
            clean_rows = [r for r in rep_rows if r.get("stage") == "repair_clean_room"]
            children_info: list[tuple[str, bool]] = []
            for raw_c, rows_c in ((raw_surgical, surg_rows), (raw_clean, clean_rows)):
                c_src = extract_code_block(raw_c, kind)
                if js and c_src:
                    c_src = re.sub(r"^\s*export\s+(?:default\s+)?", "", c_src, flags=re.M)
                elif c_src:
                    c_src = _sanitize_cand(c_src)
                c_trunc = bool(rows_c and rows_c[0].get("finish") == "length")
                if c_src:
                    children_info.append((c_src, c_trunc))

            if children_info:
                c_evals = await asyncio.gather(*(vector_timed(c_src) for c_src, _ in children_info))
                c_srcs = [c_src for c_src, _ in children_info]
                c_truncs = [c_trunc for _, c_trunc in children_info]
                c_vecs = [ev[0] for ev in c_evals]
                c_mss = [ev[2] for ev in c_evals]
                self.matrix.append(
                    dict(
                        suites=useful,
                        candidates=candidates + c_srcs,
                        vectors=[*vectors, *c_vecs],
                        elapsed_ms=[*cand_ms, *c_mss],
                        truncated=[*trunc_flags, *c_truncs],
                        rescued_suites=list(rescued_suites),
                        stdio_examples=stdio_public_ex,
                        diff_diverged=diff_diverged,
                    )
                )
                valid_children = [
                    (c_srcs[k], c_vecs[k], c_mss[k])
                    for k in range(len(c_srcs))
                    if c_vecs[k] and c_vecs[k][0] and not c_truncs[k]
                ]
                if valid_children:
                    valid_children.sort(
                        key=lambda item: (
                            sum(item[1][-n_stdio:]) if n_stdio else 0,
                            sum(item[1]),
                            _speed_tier(item[2]),
                        ),
                        reverse=True,
                    )
                    best_child, best_cv, best_cms = valid_children[0]
                    best_stdio_c = sum(best_cv[-n_stdio:]) if n_stdio else 0
                    best_stdio_b = sum(vectors[best][-n_stdio:]) if n_stdio else 0
                    if trunc_flags[best] or (best_stdio_c, sum(best_cv)) > (best_stdio_b, sum(vectors[best])):
                        fuzz_pick = await _maybe_sound_brute_fuzz(best, extra_candidates=[best_child])
                        if fuzz_pick is not None:
                            return await _maybe_sim_verify_gate(best, fuzz_pick)
                        cov_pick = await _maybe_cov_guided_fuzz(best, candidate_override=best_child)
                        return await _maybe_sim_verify_gate(best, cov_pick if cov_pick is not None else best_child)
                    if (best_stdio_c, sum(best_cv)) == (best_stdio_b, sum(vectors[best])) and best_child != candidates[best]:
                        fuzz_pick = await _maybe_sound_brute_fuzz(best, extra_candidates=[best_child])
                        if fuzz_pick is not None:
                            return await _maybe_sim_verify_gate(best, fuzz_pick)
                        judged = await self.judge(candidates[best], best_child)
                        cov_pick = await _maybe_cov_guided_fuzz(best, candidate_override=judged)
                        return await _maybe_sim_verify_gate(best, cov_pick if cov_pick is not None else judged)

        cov_pick = await _maybe_cov_guided_fuzz(best)
        if cov_pick is not None:
            return await _maybe_sim_verify_gate(best, cov_pick)
        fuzz_pick = await _maybe_sound_brute_fuzz(best)
        return await _maybe_sim_verify_gate(best, fuzz_pick if fuzz_pick is not None else candidates[best])

    async def patch(self, plans):
        if _env_flag("APEX_PATCH_SWARM", True) and apex_patch_swarm is not None:
            _patch_out = await apex_patch_swarm.run_surgical_patch_swarm(self, plans)
            _fixed_out, _hdr_changed = reconcile_multifile_patch_headers(self.p.prompt, _patch_out)
            if _hdr_changed:
                self.trace.append(dict(stage="contract_header_reconciled", format="bare_FILE"))
            return _fixed_out
        base_code, base_kind = extract_embedded_source(self.p.prompt)
        if not base_code and self.frontier_salvage:
            unfenced_py = _extract_unfenced_embedded_python(self.p.prompt)
            if unfenced_py:
                base_code, base_kind = unfenced_py, "python"
        js = base_kind == "js"
        lang = "JavaScript" if js else "Python"
        n_patch = min(8, max(4, self.lanes // 2))
        n_tests = min(6, max(3, self.lanes // 4)) if base_code else 0
        ladder = (256, 512, 1024, 1536)

        patch_jobs = [
            self.ask(
                "patch",
                "Audit the code in <problem> thoroughly and produce ALL required exact SEARCH/REPLACE blocks. "
                "Plan: " + plans[i % len(plans)]
                + "\nCheck: " + ANGLES[i % len(ANGLES)],
                4608,
                ladder[i % len(ladder)],
            )
            for i in range(n_patch)
        ]
        test_jobs = [
            self.ask(
                "blind_test",
                f"Write a concise executable {lang} behavioral test snippet (under 50 lines) APPENDED directly after the "
                "fixed module from <problem>. Test edge cases, concurrency/state invariants, and subtle bugs described "
                "by the specification. Use "
                + ("require('node:assert/strict')" if js else "top-level assert statements")
                + f". Focus: {ANGLES[(2 * i + 1) % len(ANGLES)]}. Output code only.",
                1600,
                192,
            )
            for i in range(n_tests)
        ]
        await self._progress(
            f"[ApexSwarm · Wave 2] Generating {n_patch} candidate patches + {n_tests} sandbox tests in parallel...\n"
        )
        extra_patch_jobs = []
        if self.specialist_endpoint and self.specialist_model and not self.exclusive_swap:
            spec_p_eff = "none" if "qwen" in str(self.specialist_model).lower() else "medium"
            extra_patch_jobs.append(
                self.ask(
                    "patch",
                    "Produce clean minimal SEARCH/REPLACE blocks fixing every bug in <problem>. Check all boundary and concurrency invariants.",
                    4608,
                    0 if spec_p_eff == "none" else 512,
                    effort=spec_p_eff,
                    use_specialist=True,
                )
            )
        if self.accent_endpoint and self.accent_model:
            extra_patch_jobs.append(
                self.ask(
                    "patch",
                    "Produce clean minimal SEARCH/REPLACE blocks fixing every bug in <problem>. Double-check subtle state transitions.",
                    4608,
                    512,
                    effort="medium",
                    use_accent=True,
                )
            )
        results = await asyncio.gather(*patch_jobs, *extra_patch_jobs, *test_jobs)
        n_total_patch = n_patch + len(extra_patch_jobs)
        raw_patches = list(dict.fromkeys(x for x in results[:n_total_patch] if x and x.strip()))
        raw_suites = list(
            dict.fromkeys(extract_code_block(x, base_kind or "python") for x in results[n_total_patch:] if x)
        )
        if not raw_patches:
            raise RuntimeError("All patch responses were empty")

        if base_code and (not js or self.node):
            applied_items = []
            for ptxt in raw_patches:
                patched, ok_cnt, fail_cnt = apply_search_replace(base_code, ptxt)
                if ok_cnt > 0 and fail_cnt <= 1 and (js or is_valid_python_syntax(patched)):
                    applied_items.append((ptxt, patched, ok_cnt, fail_cnt))
            if applied_items:
                node = self.node if js else None
                sentinel = "APEX_PATCH_TEST_OK"
                end = f"console.log('{sentinel}')" if js else f"print('{sentinel}')"
                gate = asyncio.Semaphore(4)

                async def check_detail(mod_src, suite):
                    src = mod_src + "\n\n" + suite + "\n" + end
                    if not js and "from __future__ import annotations" not in mod_src:
                        src = "from __future__ import annotations\n" + src
                    async with gate:
                        proc = await asyncio.to_thread(apex_sandbox.execute, src, node=node)
                    return (proc.returncode == 0 and proc.stdout.rstrip().endswith(sentinel)), proc.stderr

                async def suite_ok(s):
                    if not s or not s.strip():
                        return False
                    if not js and not is_valid_python_syntax(s):
                        return False
                    ok_base, err_base = await check_detail(base_code, s)
                    if "SyntaxError" in err_base:
                        return False
                    # Keep suites that either catch a bug in base_code OR verify non-regression!
                    return True

                s_flags = await asyncio.gather(*(suite_ok(s) for s in raw_suites))
                useful = [s for s, keep in zip(raw_suites, s_flags) if keep]

                async def vec(mod_src):
                    res = await asyncio.gather(*(check_detail(mod_src, s) for s in ["", *useful]))
                    return tuple(ok for ok, _ in res)

                vectors = await asyncio.gather(*(vec(mod) for _, mod, _, _ in applied_items))
                valid_vecs = [v for v in vectors if v and v[0]]
                if useful and valid_vecs:
                    # Drop broken suites that fail on 100% of patched modules AND base_code
                    base_res = await asyncio.gather(*(check_detail(base_code, s) for s in useful))
                    keep_idx = [
                        j
                        for j in range(len(useful))
                        if any(v[1 + j] for v in valid_vecs)
                    ]
                    useful = [useful[j] for j in keep_idx]
                    # Weight suites that fail on buggy base_code (bug-catchers!) 2x vs regression checks 1x!
                    bug_catcher = [not base_res[j][0] for j in keep_idx]
                    vectors = [tuple([v[0], *(v[1 + j] for j in keep_idx)]) for v in vectors]
                else:
                    bug_catcher = [False] * len(useful)

                def score(i):
                    v = vectors[i]
                    _, _, ok_cnt, fail_cnt = applied_items[i]
                    weighted = sum((2 if bc else 1) for ok, bc in zip(v[1:], bug_catcher) if ok)
                    return (v[0], weighted, sum(v[1:]), fail_cnt == 0, min(ok_cnt, 6), Counter(vectors)[v])

                ranked = sorted(range(len(applied_items)), key=score, reverse=True)
                self.matrix.append(
                    dict(
                        stage="patch_sandbox",
                        suites=useful,
                        bug_catchers=bug_catcher,
                        candidates=[p for p, _, _, _ in applied_items],
                        vectors=vectors,
                        ranking=ranked,
                    )
                )
                top_score = score(ranked[0])[:5]
                tied = [i for i in ranked if score(i)[:5] == top_score]
                if len(tied) == 1:
                    return applied_items[tied[0]][0]
                return await self.tournament([applied_items[i][0] for i in tied[:4]])

        if len(raw_patches) > 4 and extra_patch_jobs:
            spec_raws = [x for x in results[n_patch:n_total_patch] if x and x.strip()]
            top_fallback = list(dict.fromkeys([*raw_patches[:3], *spec_raws, *raw_patches[3:]]))[:4]
            return await self.tournament(top_fallback)
        return await self.tournament(raw_patches[:4])

    async def _run_longctx_structured(self, profile):
        prim_caps = await self._probe_caps(self.endpoint, self.model)
        prim_ctx = int(os.environ.get("APEX_MAX_CONTEXT") or "0") or int(prim_caps.get("context_length") or 65536)
        spec_ctx = int(os.environ.get("APEX_SPECIALIST_MAX_CONTEXT") or "0")
        has_spec = bool(self.specialist_endpoint and self.specialist_model)
        if has_spec and spec_ctx <= 0:
            spec_caps = await self._probe_caps(self.specialist_endpoint, self.specialist_model)
            spec_ctx = int(spec_caps.get("context_length") or 24576)
        if spec_ctx <= 0:
            spec_ctx = 24576

        async def _primary_fn(p_txt: str, lane_idx: int, angle: str, min_effort: str) -> str:
            op = (
                f"Analysis angle: {angle}\n"
                "Audit every relevant module, config, and boundary rule verbatim before answering. "
                "Verify every arithmetic step carefully. Output ONLY the final valid JSON object."
            )
            eff_use = min_effort if min_effort in ("low", "medium", "high", "xhigh") else "medium"
            return await self.ask(
                "direct_candidate",
                op,
                6144,
                1024,
                effort=eff_use,
                prompt_override=p_txt,
            )

        async def _specialist_fn(sliced_p: str, angle: str) -> str:
            op = (
                f"Analysis angle: {angle}\n"
                "Independently verify every file name, symbol, red herring, boundary condition, and arithmetic step "
                "against the verbatim source slice above. Output ONLY the final valid JSON object."
            )
            spec_eff = "medium" if "qwen" in str(self.specialist_model or "").lower() else self._specialist_effort(aggressive=True)
            return await self.ask(
                "solver",
                op,
                4096,
                1024,
                effort=spec_eff,
                use_specialist=True,
                prompt_override=sliced_p,
            )

        async def _synth_fn(sys_p: str, usr_p: str) -> str:
            # Direct call: usr_p already carries the verbatim multi-hop slice + programmatic audit diagnostics!
            return await self.ask(
                "longctx_synth",
                "",
                4096,
                768,
                direct=True,
                effort="medium",
                prompt_override=usr_p,
                system_override=sys_p,
            )

        async def _warm_fn() -> bool:
            await self.warm_prefix()
            return True

        res = await apex_longctx_swarm.run_long_context_audit_swarm(
            self.p.prompt,
            contract=self.p.contract,
            primary_fn=_primary_fn,
            specialist_fn=(_specialist_fn if (has_spec and not (self.exclusive_swap and prim_ctx >= 49152)) else None),
            synth_fn=_synth_fn,
            warm_prefix_fn=_warm_fn,
            primary_max_context=prim_ctx,
            specialist_max_context=spec_ctx,
            requested_lanes=min(self.lanes, 4),
            sandbox_executor=apex_sandbox.execute,
            on_progress=self._progress,
        )
        if isinstance(res.trace, list):
            for tr in res.trace:
                if isinstance(tr, dict):
                    self.trace.append(tr)
        self.trace.append(
            dict(
                stage="longctx_audit_swarm",
                est_tokens=profile.est_tokens,
                segments=profile.segment_count,
                used_synthesis=res.used_synthesis,
                monotonic_fallback=res.monotonic_fallback,
                finish="stop",
            )
        )
        final_txt = (res.final_answer or "").strip()
        parsed = extract_json_object(final_txt)
        if isinstance(parsed, dict):
            return json.dumps(parsed, sort_keys=True, ensure_ascii=False)
        return final_txt

    async def draft(self):
        if (
            self.p.kind == "json"
            and apex_longctx_swarm is not None
            and apex_longctx_swarm.is_longctx_swarm_enabled()
        ):
            _lc_prof = apex_longctx_swarm.detect_long_context_audit(self.p.prompt, contract=self.p.contract)
            if _lc_prof.is_structured_audit:
                await self._progress(
                    f"[ApexSwarm · LongCtx Audit] Detected ~{_lc_prof.est_tokens:,} tok ({_lc_prof.segment_count} segments); running KV-safe evidence-grounded audit swarm...\n"
                )
                return await self._run_longctx_structured(_lc_prof)
        _fast_is_strong = bool(
            self.fast_endpoint
            and self.fast_model
            and not re.search(r"(?<![a-z0-9])(?:0\.5b|1\.5b|3b|4b|7b|8b|9b)(?![a-z0-9])", (self.fast_model or "").lower())
        )
        _skip_upfront_plans = (
            (self.p.kind == "json" and _fast_is_strong and len(self.p.prompt) < 40000)
            or (
                self.p.kind in ("python", "js")
                and _fast_is_strong
                and (not self.parallel_specialist)
                and (not self.exclusive_swap)
                and bool(self.specialist_endpoint and self.specialist_model)
            )
        )
        if _skip_upfront_plans:
            plans = [
                "Direct exact implementation from first principles with strict boundary handling.",
                "Independent verification approach checking invariants, ordering, and edge cases.",
                "Clean self-contained algorithm with assertions on corner cases.",
            ]
        else:
            await self._progress(f"[ApexSwarm · Wave 1] Generating orthogonal plans ({self.lanes} lanes, kind={self.p.kind})...\n")
            plans = await self.plans()
        if self.p.kind == "json":
            return await self.structured(plans)
        if self.p.kind == "patch":
            return await self.patch(plans)
        await self._progress(f"[ApexSwarm · Wave 2] Running {self.lanes} solver + blind-test lanes in parallel...\n")
        return await self.code(plans)

    async def solve(self):
        if self.lanes >= 6 and apex_component_swarm.should_use_component_swarm(self.p.prompt, self.p.kind):
            comp_swarm = apex_component_swarm.ComponentSwarm(
                endpoint=self.endpoint,
                model=self.model,
                session=self.session,
                lanes=min(self.lanes, 10),
                on_progress=self.on_progress,
                skip_monolith_fallback=True,
            )
            comp_res = await comp_swarm.solve_detailed(self.p.prompt)
            self.trace.append(
                dict(
                    stage="component_swarm",
                    decomposable=comp_res.decomposable,
                    components=comp_res.components,
                    repaired_component=comp_res.repaired_component,
                    usage=comp_res.usage,
                    wall_sec=comp_res.wall_sec,
                    finish="stop",
                )
            )
            if comp_res.decomposable and comp_res.code.strip() and ("NotImplementedError" not in comp_res.code or "NotImplementedError" in self.p.prompt):
                self.matrix.append(dict(stage="component_swarm", stats=comp_res.wave_stats))
                _comp_out = comp_res.code
                if self.v4_enabled and self.p.kind in ("py", "python"):
                    _comp_out, _ = apex_v4_arena.sanitize_python_candidate(_comp_out, self.p.prompt)
                return _comp_out
        try:
            draft = await self.draft()
        except (asyncio.TimeoutError, TimeoutError):
            if self.dmtd.best_candidate:
                self.trace.append(
                    dict(stage="dmtd_timeout_salvage_commit", elapsed_s=round(self.dmtd.elapsed_sec(), 1))
                )
                return self.dmtd.best_candidate
            raise
        if draft:
            self.dmtd.record_round(1, draft)
        if self.p.kind == "patch" and draft:
            draft, _hdr_ch2 = reconcile_multifile_patch_headers(self.p.prompt, draft)
            if _hdr_ch2:
                self.trace.append(dict(stage="contract_header_reconciled", format="bare_FILE", at="solve"))
        if self.dmtd.in_reserve_window():
            self.trace.append(
                dict(
                    stage="dmtd_skip_review_commit",
                    elapsed_s=round(self.dmtd.elapsed_sec(), 1),
                    remaining_s=round(self.dmtd.remaining_sec(), 1),
                )
            )
            reviewed_out = draft
        elif self.p.kind in ("py", "python") and any(
            m.get("stage") == "v4_quantitative_arena" for m in self.matrix
        ) and (
            _is_blind_unknown_dynamics_prompt(self.p.prompt)
            or (not self.parallel_specialist)
        ):
            # On blind unknown-physics numerical controllers, V4 Quantitative Arena already verified & selected the
            # best orthogonal policy; skip Wave-3 prose rewrite so adaptive numerical constants are never degraded!
            # (Spec-complete DISTRIBUTED_PROTOCOL tasks still run Wave-3 formal contract review!)
            reviewed_out = draft
        elif (
            any(m.get("stage") in ("tribrain_wave1_fast_hit", "tribrain_wave2_fast_hit") for m in self.matrix)
            or (
                self.p.kind == "json"
                and any(r.get("stage") in ("fast_pair_hit", "fast_pair_cross_family_hit") for r in self.trace)
            )
        ):
            # Already verified by >=2 orthogonal model families or >=2 distinct-AST sandbox executions -> skip redundant Wave-3 Inkling review!
            self.trace.append(dict(stage="tribrain_skip_redundant_review", kind=self.p.kind))
            reviewed_out = draft
        else:
            await self._progress("[ApexSwarm · Wave 3] Running execution-grounded contract review...\n")
            try:
                reviewed_out = await apex_review.review(self, draft)
            except (asyncio.TimeoutError, TimeoutError):
                self.trace.append(dict(stage="dmtd_review_timeout_commit", elapsed_s=round(self.dmtd.elapsed_sec(), 1)))
                reviewed_out = draft
        if self.p.kind == "patch" and reviewed_out:
            reviewed_out, _hdr_ch3 = reconcile_multifile_patch_headers(self.p.prompt, reviewed_out)
            if _hdr_ch3:
                self.trace.append(dict(stage="contract_header_reconciled", format="bare_FILE", at="post_review"))
        if self.p.kind in ("py", "python") and reviewed_out:
            reviewed_out, _ = apex_v4_arena.sanitize_python_candidate(reviewed_out, self.p.prompt)
        return reviewed_out


async def solve_prompt(args, prompt):
    contracts = {
        "json": "Return only a JSON object as specified.",
        "python": "Return only self-contained Python 3 code using the standard library.",
        "js": "Return only self-contained JavaScript for Node.js.",
        "patch": "Return exact SEARCH/REPLACE blocks using <<<<<<< SEARCH, =======, and >>>>>>> REPLACE.",
    }
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=900)
    ) as session:
        swarm = Swarm(
            session,
            args.endpoint,
            args.model,
            Problem(contracts[args.format], prompt),
            args.lanes,
        )
        answer = await swarm.solve()
        if args.trace:
            args.trace.write_text(
                json.dumps(dict(trace=swarm.trace, matrix=swarm.matrix), indent=2)
            )
        if not answer.strip():
            raise RuntimeError("Swarm produced an empty answer")
        print(answer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", nargs="?", type=Path, help="Problem specification (defaults to stdin)"
    )
    parser.add_argument(
        "--format", choices=("json", "python", "js", "patch"), default="json"
    )
    parser.add_argument("--model", default="inkling-apex-0325")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18936")
    parser.add_argument(
        "--lanes", type=int, default=20, choices=range(4, 65), metavar="4..64"
    )
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    prompt = args.file.read_text() if args.file else sys.stdin.read()
    if not prompt.strip():
        parser.error("Provide a nonempty problem specification")
    asyncio.run(solve_prompt(args, prompt))
