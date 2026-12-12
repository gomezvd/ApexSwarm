"""Tri-Brain Differential Behavioral Consensus Cascade for ApexSwarm v6.1 Lab.

Replaces fragile monolithic hand-calculated blind-test gating with two-stage
cross-family differential verification across co-resident orthogonal model families
(Fast MoE Qwen4-35B -> Clean-Room Dense Qwen3.8-27B -> Deep Reasoner Inkling-2-Mini):

  1. Prunes 0%-pass generated blind suites (never public STDIN examples) so a single
     hand-calculation slip in an LLM-authored test cannot veto unanimously correct code.
  2. Executes independent assertion-free Behavioral Stress Probes (authored by two
     distinct families, zero hand-calculated expected values) in `apex_sandbox`.
  3. Closes early ONLY when >=2 distinct model families produce 100% byte-identical
     outputs across all stress-probe cases (with >=60% non-error values and zero
     internal SyntaxError/NameError/AttributeError crashes) AND pass 100% of all
     non-degenerate suites + public I/O examples.
  4. On any divergence or crash, extracts the exact minimal disagreeing case lines
     and escalates cleanly to Wave 2 (Inkling-2-Mini deep reasoner).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
import re
from typing import Any, Callable, Sequence


def is_tribrain_cascade_enabled() -> bool:
    """Default ON in ApexSwarm v6.1 Lab (opt-out via APEX_TRIBRAIN_CASCADE=0)."""
    return os.environ.get("APEX_TRIBRAIN_CASCADE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def build_stress_probe_prompt(lang: str, is_js: bool) -> str:
    """Prompt for a compact, assertion-free behavioral stress probe (zero hand-calc errors)."""
    printer = "console.log('CASE ' + i + ': ' + JSON.stringify(val))" if is_js else "print(f'CASE {i}: {val!r}')"
    err_printer = (
        "console.log('CASE ' + i + ': ERR:' + (e && e.name ? e.name : 'Error'))"
        if is_js
        else "print(f'CASE {i}: ERR:{type(e).__name__}')"
    )
    return (
        f"Write a compact, assertion-free {lang} behavioral stress probe (25-45 lines max) APPENDED after the "
        "candidate implementation (in the same scope; NEVER import the solution file or redefine its classes/functions). "
        "Exercise EVERY public function/class/operator/syntax feature mentioned in <problem> on 10-14 diverse concrete, "
        "boundary, empty, tie-breaking, stateful, and invalid inputs. "
        "Wrap EVERY test case `i` in its own try/except (try/catch): on normal return execute "
        f"`{printer}`; on exception execute `{err_printer}` (exception type name ONLY, never exception message text). "
        "NO assert statements, NO expected values, NO solution implementation, NO randomness/time.time(). Output code only."
    )


@dataclass(frozen=True)
class CrossFamilyDecision:
    can_close: bool
    winner_idx: int
    partner_idx: int
    families_agreed: tuple[str, ...]
    tests_total: int
    distinct_test_families: int
    reason: str


@dataclass(frozen=True)
class DifferentialConsensusResult:
    can_close: bool
    winner_idx: int
    partner_idx: int
    families_agreed: tuple[str, ...]
    probes_matched: int
    total_non_error_cases: int
    active_suites_passed: int
    divergence_note: str
    reason: str


def filter_non_degenerate_suites(
    vectors: Sequence[tuple[bool, ...]],
    n_suites: int,
) -> list[int]:
    """Return indices [0..n_suites-1] of generated blind suites passed by >=1 candidate.

    A blind suite passed by 0% of candidates across multiple distinct model families is
    overwhelmingly a hand-calculation or API-assumption error in the test itself.
    Public STDIN/STDOUT examples are NEVER passed through this filter.
    """
    keep: list[int] = []
    for s_idx in range(n_suites):
        col_pos = 1 + s_idx  # index 0 is syntax/compile check
        if any(col_pos < len(v) and v[0] and v[col_pos] for v in vectors):
            keep.append(s_idx)
    return keep


def evaluate_cross_family_agreement(
    *,
    candidates: Sequence[str],
    vectors: Sequence[tuple[bool, ...]],
    trunc_flags: Sequence[bool],
    cand_families: Sequence[str],
    cand_ms: Sequence[float],
    suite_families: Sequence[str],
    n_stdio: int,
    speed_tier_fn: Callable[[float], int],
    safe_flags: Sequence[bool] | None = None,
    require_min_tests: int = 3,
    require_cross_family_tests: bool = True,
    family_priority: tuple[str, ...] = ("inkling", "qwen", "qwen4"),
) -> CrossFamilyDecision:
    """Determine whether >=2 distinct model families passed 100% of independent active tests."""
    n_cands = len(candidates)
    n_suites = len(suite_families)
    active_suite_idxs = filter_non_degenerate_suites(vectors, n_suites) if n_suites else []
    active_suite_fams = [suite_families[i] for i in active_suite_idxs]
    tests_total = len(active_suite_idxs) + int(n_stdio)
    distinct_test_fams = len({f for f in active_suite_fams if f})
    if n_cands < 2 or tests_total < require_min_tests:
        return CrossFamilyDecision(
            False, -1, -1, (), tests_total, distinct_test_fams, "insufficient_tests_or_candidates"
        )

    perfect_idxs: list[int] = []
    for i in range(n_cands):
        v = vectors[i] if i < len(vectors) else ()
        if not v or not v[0]:
            continue
        if i < len(trunc_flags) and trunc_flags[i]:
            continue
        if safe_flags is not None and i < len(safe_flags) and not safe_flags[i]:
            continue
        # Must pass 100% of active suites AND 100% of public STDIN examples
        suites_ok = all(v[1 + s_idx] for s_idx in active_suite_idxs if (1 + s_idx) < len(v))
        stdio_ok = all(v[-int(n_stdio):]) if n_stdio else True
        if suites_ok and stdio_ok:
            perfect_idxs.append(i)

    if len(perfect_idxs) < 2:
        return CrossFamilyDecision(
            False, -1, -1, (), tests_total, distinct_test_fams, "fewer_than_two_perfect_candidates"
        )

    by_family: dict[str, list[int]] = {}
    for idx in perfect_idxs:
        fam = cand_families[idx] if idx < len(cand_families) else "unknown"
        by_family.setdefault(fam, []).append(idx)

    if len(by_family) < 2:
        return CrossFamilyDecision(
            False, -1, -1, tuple(sorted(by_family)), tests_total, distinct_test_fams, "single_family_only"
        )

    if require_cross_family_tests:
        has_independent_tests = (distinct_test_fams >= 2) or (int(n_stdio) >= 2)
        if not has_independent_tests:
            return CrossFamilyDecision(
                False,
                -1,
                -1,
                tuple(sorted(by_family)),
                tests_total,
                distinct_test_fams,
                "single_family_tests_only",
            )

    def _fam_rank(fam: str) -> int:
        try:
            return len(family_priority) - family_priority.index(fam)
        except ValueError:
            return 0

    def _cand_key(idx: int) -> tuple[int, int, float, int]:
        ms = cand_ms[idx] if idx < len(cand_ms) else 9999.0
        fam = cand_families[idx] if idx < len(cand_families) else "unknown"
        return (speed_tier_fn(ms), _fam_rank(fam), -ms, -idx)

    best_per_family = {fam: max(idxs, key=_cand_key) for fam, idxs in by_family.items()}
    ordered_reps = sorted(best_per_family.values(), key=_cand_key, reverse=True)
    return CrossFamilyDecision(
        True,
        ordered_reps[0],
        ordered_reps[1],
        tuple(sorted(by_family.keys())),
        tests_total,
        distinct_test_fams,
        "cross_family_100pct_pass",
    )


_FATAL_PROBE_ERR_RE = re.compile(r"ERR:(?:NameError|AttributeError|ImportError|ModuleNotFoundError|UnboundLocalError|IndentationError)")


def _probe_output_quality(out_text: str) -> tuple[int, int, int]:
    """Return `(total_lines, non_error_lines, fatal_crash_lines)` for normalized probe output."""
    lines = [ln.strip() for ln in (out_text or "").splitlines() if ln.strip()]
    if not lines:
        return 0, 0, 0
    err_lines = sum(1 for ln in lines if "ERR:" in ln or "Error" in ln)
    fatal_lines = sum(1 for ln in lines if _FATAL_PROBE_ERR_RE.search(ln))
    return len(lines), len(lines) - err_lines, fatal_lines


async def run_behavioral_equivalence_probe(
    cand_a: str,
    cand_b: str,
    probe_code: str,
    *,
    is_js: bool,
    node_bin: str | None,
    sandbox_exec: Callable[..., Any],
    gate: asyncio.Semaphore,
    normalize_fn: Callable[[str], str],
    timeout: int = 5,
) -> tuple[bool | None, str, str, str]:
    """Run an assertion-free behavioral probe on two distinct-family candidates."""
    if cand_a.strip() == cand_b.strip():
        return True, "", "", "identical_source"
    if not probe_code or not probe_code.strip():
        return None, "", "", "empty_probe"

    sentinel = "APEX_TRIBRAIN_PROBE_OK"
    end_stmt = f"console.log('{sentinel}')" if is_js else f"print('{sentinel}')"

    async def _exec_one(src: str) -> tuple[bool, str, str]:
        full = src + "\n\n" + probe_code + "\n" + end_stmt
        if (not is_js) and ("from __future__ import annotations" not in src):
            full = "from __future__ import annotations\n" + full
        async with gate:
            proc = await asyncio.to_thread(sandbox_exec, full, node=node_bin, timeout=timeout)
        stdout = (proc.stdout or "").rstrip()
        stderr = (proc.stderr or "").strip()
        if proc.returncode != 0 or not stdout.endswith(sentinel):
            return False, "", stderr[-300:]
        body = stdout[: -len(sentinel)]
        return True, normalize_fn(body), ""

    (ok_a, out_a, err_a), (ok_b, out_b, err_b) = await asyncio.gather(
        _exec_one(cand_a), _exec_one(cand_b)
    )
    if ok_a and ok_b:
        if not out_a and not out_b:
            return None, "", "", "probe_empty_output"
        if out_a == out_b:
            return True, out_a, out_b, "behavioral_match"
        return (
            False,
            out_a,
            out_b,
            f"Behavioral probe diverged across families.\nA output:\n{out_a[:600]}\nB output:\n{out_b[:600]}",
        )
    if ok_a != ok_b:
        which = "B" if ok_a else "A"
        err_s = err_b if ok_a else err_a
        return False, out_a, out_b, f"Candidate {which} crashed on behavioral probe: {err_s[:240]}"
    return None, "", "", f"probe_failed_both: {(err_a or err_b)[:200]}"


async def evaluate_differential_behavioral_consensus(
    *,
    candidates: Sequence[str],
    vectors: Sequence[tuple[bool, ...]],
    trunc_flags: Sequence[bool],
    cand_families: Sequence[str],
    cand_ms: Sequence[float],
    n_suites: int,
    n_stdio: int,
    probes: Sequence[str],
    is_js: bool,
    node_bin: str | None,
    sandbox_exec: Callable[..., Any],
    gate: asyncio.Semaphore,
    normalize_fn: Callable[[str], str],
    speed_tier_fn: Callable[[float], int],
    safe_flags: Sequence[bool] | None = None,
    family_priority: tuple[str, ...] = ("inkling", "qwen", "qwen4"),
    min_non_error_cases: int = 5,
    timeout: int = 5,
) -> DifferentialConsensusResult:
    """Evaluate all eligible candidates across independent assertion-free stress probes.

    Closes early when >=2 distinct model families:
      1) compile cleanly, are non-truncated, safe-import, and pass 100% of public STDIN
         examples + 100% of all non-degenerate (>=1 pass) blind test suites, AND
      2) produce 100% byte-identical normalized outputs across ALL valid stress probes
         with >= `min_non_error_cases` non-error observed outputs and zero fatal crashes!
    """
    n_cands = len(candidates)
    if n_cands < 2 or not probes:
        return DifferentialConsensusResult(
            False, -1, -1, (), 0, 0, 0, "", "insufficient_candidates_or_probes"
        )

    active_suite_idxs = filter_non_degenerate_suites(vectors, n_suites) if n_suites else []

    expected_vec_len = 1 + int(n_suites) + int(n_stdio)
    eligible: list[int] = []
    for i in range(n_cands):
        v = vectors[i] if i < len(vectors) else ()
        if not v or len(v) < expected_vec_len or not v[0]:
            continue
        if i < len(trunc_flags) and trunc_flags[i]:
            continue
        if safe_flags is not None and i < len(safe_flags) and not safe_flags[i]:
            continue
        suites_ok = all(v[1 + s_idx] for s_idx in active_suite_idxs)
        stdio_ok = all(v[-int(n_stdio):]) if n_stdio else True
        if suites_ok and stdio_ok:
            eligible.append(i)

    eligible_fams = {cand_families[i] for i in eligible if i < len(cand_families)}
    if len(eligible) < 2 or len(eligible_fams) < 2:
        return DifferentialConsensusResult(
            False,
            -1,
            -1,
            tuple(sorted(eligible_fams)),
            0,
            0,
            len(active_suite_idxs),
            "",
            "fewer_than_two_eligible_families",
        )

    sentinel = "APEX_TRIBRAIN_DIFF_OK"
    end_stmt = f"console.log('{sentinel}')" if is_js else f"print('{sentinel}')"

    async def _run_probe_on(cand_src: str, p_code: str) -> tuple[bool, str, str]:
        full = cand_src + "\n\n" + p_code + "\n" + end_stmt
        if (not is_js) and ("from __future__ import annotations" not in cand_src):
            full = "from __future__ import annotations\n" + full
        async with gate:
            proc = await asyncio.to_thread(sandbox_exec, full, node=node_bin, timeout=timeout)
        stdout = (proc.stdout or "").rstrip()
        stderr = (proc.stderr or "").strip()
        if proc.returncode != 0 or not stdout.endswith(sentinel):
            return False, "", stderr[-260:]
        return True, normalize_fn(stdout[: -len(sentinel)]), ""

    # Run every probe across all eligible candidates
    probe_outputs_by_cand: dict[int, list[str]] = {i: [] for i in eligible}
    valid_probes = 0
    total_non_err_best = 0
    crash_diags: list[str] = []

    for p_idx, p_code in enumerate(probes):
        if not p_code or not p_code.strip():
            continue
        res_list = await asyncio.gather(*(_run_probe_on(candidates[i], p_code) for i in eligible))
        # A probe is valid if >=1 candidate executes it cleanly with >=3 non-error lines and 0 fatal probe errors
        good_runs = []
        for idx_c, (ok_r, out_r, err_r) in zip(eligible, res_list):
            tot_l, non_err_l, fatal_l = _probe_output_quality(out_r) if ok_r else (0, 0, 0)
            if ok_r and tot_l >= 3 and non_err_l >= max(2, int(tot_l * 0.55)) and fatal_l == 0:
                good_runs.append((idx_c, out_r, non_err_l))
            elif (not ok_r) and err_r and len(crash_diags) < 2:
                crash_diags.append(f"probe#{p_idx} cand[{idx_c}]({cand_families[idx_c]}) err: {err_r[:180]}")
        if not good_runs:
            continue
        valid_probes += 1
        total_non_err_best += max(ne for _, _, ne in good_runs)
        out_map = {idx_c: out_r for idx_c, out_r, _ in good_runs}
        for idx_c in eligible:
            probe_outputs_by_cand[idx_c].append(out_map.get(idx_c, f"__PROBE_FAIL_{idx_c}__"))

    if valid_probes == 0 or total_non_err_best < min_non_error_cases:
        return DifferentialConsensusResult(
            False,
            -1,
            -1,
            tuple(sorted(eligible_fams)),
            valid_probes,
            total_non_err_best,
            len(active_suite_idxs),
            " | ".join(crash_diags),
            "insufficient_valid_probe_coverage",
        )

    # Cluster eligible candidates by exact concatenated behavioral signature across ALL valid probes
    clusters: dict[tuple[str, ...], list[int]] = {}
    for idx_c in eligible:
        sig = tuple(probe_outputs_by_cand[idx_c])
        if any(s.startswith("__PROBE_FAIL_") for s in sig):
            continue
        clusters.setdefault(sig, []).append(idx_c)

    def _fam_rank(fam: str) -> int:
        try:
            return len(family_priority) - family_priority.index(fam)
        except ValueError:
            return 0

    def _cand_key(idx: int) -> tuple[int, int, float, int]:
        ms = cand_ms[idx] if idx < len(cand_ms) else 9999.0
        fam = cand_families[idx] if idx < len(cand_families) else "unknown"
        return (speed_tier_fn(ms), _fam_rank(fam), -ms, -idx)

    # Find cross-family agreeing clusters (>=2 distinct families matching 100% on ALL valid stress probes!)
    cross_clusters: list[tuple[tuple[str, ...], list[int], set[str]]] = []
    for sig, idxs in clusters.items():
        fams = {cand_families[i] for i in idxs}
        if len(fams) >= 2:
            cross_clusters.append((sig, idxs, fams))

    # Only close if there is a UNIQUE cross-family consensus cluster (zero ambiguity!)
    if len(cross_clusters) == 1:
        win_sig, win_idxs, win_fams = cross_clusters[0]
        # Require zero syntax errors in agreed probe outputs!
        agreed_text = "\n".join(win_sig)
        win_non_err = sum(_probe_output_quality(s)[1] for s in win_sig)
        if "ERR:SyntaxError" in agreed_text:
            return DifferentialConsensusResult(
                False,
                -1,
                -1,
                tuple(sorted(win_fams)),
                valid_probes,
                win_non_err,
                len(active_suite_idxs),
                f"Both families hit ERR:SyntaxError on probe:\n{agreed_text[:400]}",
                "agreed_syntax_error_blocked",
            )
        # Require sufficient non-error probe coverage ON THE WINNING CLUSTER ITSELF (not an unrelated cluster!)
        if win_non_err < min_non_error_cases:
            return DifferentialConsensusResult(
                False,
                -1,
                -1,
                tuple(sorted(win_fams)),
                valid_probes,
                win_non_err,
                len(active_suite_idxs),
                f"Winning cluster probe coverage too low ({win_non_err} < {min_non_error_cases})",
                "winning_cluster_low_probe_coverage",
            )
        by_fam: dict[str, list[int]] = {}
        for idx_c in win_idxs:
            by_fam.setdefault(cand_families[idx_c], []).append(idx_c)
        best_per_fam = [max(idxs, key=_cand_key) for idxs in by_fam.values()]
        best_per_fam.sort(key=_cand_key, reverse=True)
        return DifferentialConsensusResult(
            True,
            best_per_fam[0],
            best_per_fam[1],
            tuple(sorted(win_fams)),
            valid_probes,
            win_non_err,
            len(active_suite_idxs),
            "",
            "differential_behavioral_consensus",
        )

    # Build minimal divergence diagnostic for Wave 2 (Inkling-2-Mini)
    div_lines: list[str] = list(crash_diags)
    if len(clusters) >= 2:
        sigs = list(clusters.items())[:2]
        a_lines = "\n".join(sigs[0][0]).splitlines()
        b_lines = "\n".join(sigs[1][0]).splitlines()
        fa = cand_families[sigs[0][1][0]]
        fb = cand_families[sigs[1][1][0]]
        for la, lb in zip(a_lines, b_lines):
            if la != lb:
                div_lines.append(f"Divergence ({fa} vs {fb}): {la[:110]} != {lb[:110]}")
                if len(div_lines) >= 4:
                    break

    return DifferentialConsensusResult(
        False,
        -1,
        -1,
        tuple(sorted(eligible_fams)),
        valid_probes,
        total_non_err_best,
        len(active_suite_idxs),
        " ; ".join(div_lines),
        "behavioral_divergence",
    )
