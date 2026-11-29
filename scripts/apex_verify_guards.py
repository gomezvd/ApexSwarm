#!/usr/bin/env python3
"""Verification micro-guards and paired statistical promotion gates for ApexSwarm.

Provides:
  1. Dynamic sandbox scientific-package probing (`get_sandbox_package_guidance`)
     so Python/PAL prompts never crash on unavailable imports.
  2. Bounded-range & format validation gate (`extract_int_bounds`,
     `check_answer_format_gate`) to reject out-of-range integers, NaN/None,
     rambling prose, or accidental multi-number stdout dumps before voting.
  3. Unanchored 50-digit `mpmath`/`numpy` numerical verification prompt builder
     (`build_mpmath_numeric_prompt`) for nonlinear/geometry Olympiad tasks.
  4. Exact paired 2x2 contingency, Wilson 95% CI, exact two-sided McNemar
     p-value, and dual-regime promotion/rollback gate (`evaluate_promotion_gate`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Optional

# ---------------------------------------------------------------------------
# 1. Dynamic Sandbox Package Awareness
# ---------------------------------------------------------------------------

SCIENTIFIC_PACKAGES: tuple[str, ...] = (
    "sympy",
    "z3",
    "numpy",
    "mpmath",
    "scipy",
    "shapely",
    "cvxpy",
    "networkx",
)

_CACHED_PKG_GUIDANCE: Optional[str] = None
_CACHED_PKG_PROBE: Optional[tuple[list[str], list[str]]] = None


def probe_sandbox_packages(force_refresh: bool = False) -> tuple[list[str], list[str]]:
    """Return ``(available, missing)`` scientific packages in the active Python env."""
    global _CACHED_PKG_PROBE
    if _CACHED_PKG_PROBE is not None and not force_refresh:
        return list(_CACHED_PKG_PROBE[0]), list(_CACHED_PKG_PROBE[1])
    avail: list[str] = []
    missing: list[str] = []
    for pkg in SCIENTIFIC_PACKAGES:
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError, ModuleNotFoundError):
            spec = None
        if spec is not None:
            avail.append(pkg)
        else:
            missing.append(pkg)
    _CACHED_PKG_PROBE = (avail, missing)
    return list(avail), list(missing)


def get_sandbox_package_guidance(force_refresh: bool = False) -> str:
    """Build a concise prompt-ready listing of available vs missing sandbox packages."""
    global _CACHED_PKG_GUIDANCE
    if _CACHED_PKG_GUIDANCE is not None and not force_refresh:
        return _CACHED_PKG_GUIDANCE
    avail, missing = probe_sandbox_packages(force_refresh=force_refresh)
    msg = "Available Python packages: stdlib (fractions, itertools, math, decimal, random)"
    if avail:
        msg += ", " + ", ".join(avail)
    if missing:
        msg += f". NOT installed (do NOT import): {', '.join(missing)}"
    _CACHED_PKG_GUIDANCE = msg
    return msg


# ---------------------------------------------------------------------------
# 2. Bounded-Range & Format Validation Gate (Zero-Anchoring)
# ---------------------------------------------------------------------------

_INT_RANGE_RE = re.compile(
    r"(?:"
    r"(?:between|from|entre)\s+(-?\d+)\s+(?:and|to|y)\s+(-?\d+)"
    r"|(-?\d+)\s*(?:<=|≤)\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:<=|≤)\s*(-?\d+)"
    r"|in\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]"
    r")",
    re.IGNORECASE,
)

_REMAINDER_MOD_RE = re.compile(
    r"(?:"
    r"remainder\s+(?:when|upon|after)\s+[^.\n]{0,60}?(?:divided\s+by|dividing\s+by)\s+(\d+)"
    r"|resto\s+al\s+dividir\s+[^.\n]{0,40}?(?:por|entre)\s+(\d+)"
    r"|\bmod(?:ulo)?\s+(\d+)"
    r")",
    re.IGNORECASE,
)

_INT_EXPECTED_RE = re.compile(
    r"\b(?:exact\s+integer|positive\s+integer|non-?negative\s+integer|integer\s+answer|"
    r"remainder\s+when|divided\s+by\s+\d+|mod(?:ulo)?\s+\d+|entero\s+exacto|resto\s+al\s+dividir)\b",
    re.IGNORECASE,
)

_COUNT_INT_RE = re.compile(
    r"\b(?:how\s+many|number\s+of\s+(?:ways|pairs|triples|tuples|solutions|strings|paths|subsets|integers)|"
    r"cu[aá]ntos|n[uú]mero\s+de\s+(?:formas|pares|soluciones))\b",
    re.IGNORECASE,
)

_NON_INT_PROMPT_RE = re.compile(
    r"\b(?:probability|expected\s+value|expectation|rational|fraction|decimal|percent|"
    r"p\s*/\s*q|m\s*/\s*n|rounded\s+to|sqrt|pi|probabilidad|valor\s+esperado|fracci[oó]n)\b",
    re.IGNORECASE,
)

_MULTI_NUM_GARBAGE_RE = re.compile(
    r"^-?\d+(?:\.\d+)?(?:\s+-?\d+(?:\.\d+)?){1,12}$"
)

_MULTI_VALUE_PROMPT_RE = re.compile(
    r"\b(?:space-?separated|comma-?separated|list\s+all|all\s+values|tuple|pair\s+of|"
    r"coordinates|ordered\s+pair|separated\s+by\s+spaces)\b",
    re.IGNORECASE,
)

_PLACEHOLDER_STRINGS = frozenset({
    "...", "todo", "tbd", "none", "null", "nan", "inf", "-inf", "+inf",
    "answer", "your_answer", "<answer>", "???",
})


def extract_int_bounds(problem: str) -> Optional[tuple[int, int]]:
    """Extract explicit inclusive integer bounds ``(lo, hi)`` stated in ``problem``."""
    if not problem:
        return None
    lo: Optional[int] = None
    hi: Optional[int] = None

    for m in _INT_RANGE_RE.finditer(problem):
        vals = [g for g in m.groups() if g is not None]
        if len(vals) == 2:
            a, b = int(vals[0]), int(vals[1])
            if a <= b:
                lo = a if lo is None else max(lo, a)
                hi = b if hi is None else min(hi, b)

    for m in _REMAINDER_MOD_RE.finditer(problem):
        vals = [g for g in m.groups() if g is not None]
        if vals:
            mod = int(vals[0])
            if mod >= 2:
                lo = 0 if lo is None else max(lo, 0)
                hi = (mod - 1) if hi is None else min(hi, mod - 1)

    if lo is not None and hi is not None and lo <= hi:
        return (lo, hi)
    return None


def _is_non_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, float):
        return math.isnan(val) or math.isinf(val)
    return False


def check_answer_format_gate(problem: str, answer: Any) -> str:
    """Validate ``answer`` against prompt format and explicit bounds.

    Returns an empty string ``""`` when valid, or a concise non-anchoring
    rejection reason suitable for TIR self-repair feedback.
    """
    if answer is None:
        return "empty/null answer"

    if _is_non_finite_number(answer):
        return f"invalid non-finite value {answer!r}"

    # Structured dict payload (common in ApexSwarm JSON-answering tasks)
    if isinstance(answer, dict):
        if not answer:
            return "empty JSON object"
        for k, v in answer.items():
            if _is_non_finite_number(v):
                return f"field {k!r} has non-finite value {v!r}"
            if isinstance(v, str) and v.strip().lower() in _PLACEHOLDER_STRINGS:
                return f"field {k!r} has placeholder/invalid value {v!r}"
        if len(answer) == 1 and "answer" in answer:
            return check_answer_format_gate(problem, answer["answer"])
        return ""

    if isinstance(answer, (list, tuple)):
        if not answer:
            return "empty list answer"
        for item in answer:
            if _is_non_finite_number(item):
                return f"list contains non-finite value {item!r}"
        return ""

    if isinstance(answer, bool):
        return ""

    cleaned = str(answer).strip()
    if not cleaned:
        return "empty answer"
    if cleaned.lower() in _PLACEHOLDER_STRINGS:
        return f"invalid placeholder/non-finite value {cleaned!r}"

    if len(cleaned) > 120 and " " in cleaned and not re.fullmatch(r"-?\d+(?:/\d+)?", cleaned):
        return "output looks like rambling prose instead of a concise exact value"

    if _MULTI_NUM_GARBAGE_RE.fullmatch(cleaned) and not _MULTI_VALUE_PROMPT_RE.search(problem or ""):
        return f"multi-number stdout dump {cleaned!r}; print a single exact value"

    expects_int = bool(
        problem
        and (
            _INT_EXPECTED_RE.search(problem)
            or (_COUNT_INT_RE.search(problem) and not _NON_INT_PROMPT_RE.search(problem))
        )
    )
    if expects_int:
        if re.fullmatch(r"-?\d+", cleaned):
            v = int(cleaned)
        else:
            return f"expected an exact integer, got {cleaned!r}"
        bounds = extract_int_bounds(problem)
        if bounds is not None:
            lo, hi = bounds
            if v < lo or v > hi:
                return f"integer {v} is outside the required range [{lo}, {hi}]"

    return ""


# ---------------------------------------------------------------------------
# 3. Unanchored 50-Digit mpmath/numpy Numerical Verification Prompt Builder
# ---------------------------------------------------------------------------

def build_mpmath_numeric_prompt(problem: str, schema_hint: str = "") -> str:
    """Build an unanchored 50-digit numerical verification prompt for nonlinear/geometry tasks."""
    pkg_hint = get_sandbox_package_guidance()
    extra_schema = f"\nOUTPUT SCHEMA:\n{schema_hint.strip()}\n" if schema_hint.strip() else ""
    return (
        "SOLVE INDEPENDENTLY USING HIGH-PRECISION NUMERICAL COMPUTATION (50-DIGIT MPMATH / NUMPY).\n"
        f"{pkg_hint}\n"
        "Strategy:\n"
        "1. Do NOT rely on slow symbolic `sympy.solve` for nonlinear, geometric, trigonometric, or optimization equations.\n"
        "2. Use `mpmath` with `mp.dps = 50` (e.g., `mp.findroot`, `mp.quad`, `mp.nsum`, `mp.identify`) or `numpy`/`scipy.optimize` "
        "to compute the answer to >=30 significant digits, then snap to exact rational/radical/integer form and verify by direct substitution.\n"
        "3. Include `assert` checks verifying every equation/constraint in the problem to < 1e-25 residual.\n"
        f"{extra_schema}\n"
        f"PROBLEM:\n{problem.strip()}\n"
    )


# ---------------------------------------------------------------------------
# 4. Exact Paired McNemar + Wilson 95% CI Promotion Gate
# ---------------------------------------------------------------------------

_WILSON_Z_95: float = NormalDist().inv_cdf(0.975)


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval clamped to [0.0, 1.0]."""
    if n <= 0:
        return (0.0, 0.0)
    z2 = _WILSON_Z_95 * _WILSON_Z_95
    p = k / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (_WILSON_Z_95 * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (n01 fixed, n10 broken)."""
    m = n01 + n10
    if m == 0:
        return 1.0
    k = min(n01, n10)
    two_tail = 2 * sum(math.comb(m, i) for i in range(k + 1))
    denom = 1 << m
    return 1.0 if two_tail >= denom else two_tail / denom


def paired_contingency(
    baseline: Mapping[str, bool],
    treatment: Mapping[str, bool],
) -> dict[str, int]:
    """Compute paired 2x2 contingency counts over shared problem IDs."""
    shared = sorted(set(baseline.keys()) & set(treatment.keys()))
    n11 = n01 = n10 = n00 = 0
    for pid in shared:
        b = bool(baseline[pid])
        t = bool(treatment[pid])
        if b and t:
            n11 += 1
        elif (not b) and t:
            n01 += 1
        elif b and (not t):
            n10 += 1
        else:
            n00 += 1
    return {
        "n": len(shared),
        "n11": n11,
        "n01": n01,
        "n10": n10,
        "n00": n00,
        "baseline_passed": n11 + n10,
        "treatment_passed": n11 + n01,
    }


@dataclass
class GateConfig:
    min_primary_net_gain: int = 1
    max_primary_regressions: int = 1
    require_significant_or_zero_regressions: bool = True
    alpha: float = 0.05
    min_secondary_net_gain: int = 0
    max_secondary_regressions: int = 0
    max_anchor_drop_pct: float = 1.0


@dataclass
class RegimeStats:
    name: str
    n: int
    base_passed: int
    cand_passed: int
    base_pct: float
    cand_pct: float
    delta_pct: float
    base_ci_95: tuple[float, float]
    cand_ci_95: tuple[float, float]
    n11: int
    n01_fixed: int
    n10_broken: int
    n00: int
    mcnemar_exact_p: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["base_ci_95"] = list(self.base_ci_95)
        d["cand_ci_95"] = list(self.cand_ci_95)
        return d


@dataclass
class GateDecision:
    accepted: bool
    reasons: list[str]
    primary: RegimeStats
    secondary: Optional[RegimeStats] = None
    anchor_delta_pct: Optional[float] = None
    composite_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "reasons": list(self.reasons),
            "primary": self.primary.to_dict(),
            "secondary": self.secondary.to_dict() if self.secondary is not None else None,
            "anchor_delta_pct": self.anchor_delta_pct,
            "composite_score": round(self.composite_score, 4),
        }


def compute_regime_stats(
    name: str,
    base_outcomes: Mapping[str, bool],
    cand_outcomes: Mapping[str, bool],
) -> RegimeStats:
    tab = paired_contingency(base_outcomes, cand_outcomes)
    n = tab["n"]
    if n == 0:
        raise ValueError(f"Regime {name!r} has zero shared problem IDs between baseline and candidate.")
    bp = tab["baseline_passed"]
    cp = tab["treatment_passed"]
    blo, bhi = wilson_ci_95(bp, n)
    clo, chi = wilson_ci_95(cp, n)
    p_val = mcnemar_exact_p(tab["n01"], tab["n10"])
    return RegimeStats(
        name=name,
        n=n,
        base_passed=bp,
        cand_passed=cp,
        base_pct=round(100.0 * bp / n, 2),
        cand_pct=round(100.0 * cp / n, 2),
        delta_pct=round(100.0 * (cp - bp) / n, 2),
        base_ci_95=(round(100.0 * blo, 2), round(100.0 * bhi, 2)),
        cand_ci_95=(round(100.0 * clo, 2), round(100.0 * chi, 2)),
        n11=tab["n11"],
        n01_fixed=tab["n01"],
        n10_broken=tab["n10"],
        n00=tab["n00"],
        mcnemar_exact_p=round(p_val, 6),
    )


def evaluate_promotion_gate(
    *,
    base_primary: Mapping[str, bool],
    cand_primary: Mapping[str, bool],
    base_secondary: Optional[Mapping[str, bool]] = None,
    cand_secondary: Optional[Mapping[str, bool]] = None,
    base_anchor_pct: Optional[float] = None,
    cand_anchor_pct: Optional[float] = None,
    config: Optional[GateConfig] = None,
    primary_name: str = "primary",
    secondary_name: str = "secondary",
) -> GateDecision:
    """Statistically gate a candidate change using exact paired McNemar & non-regression rules."""
    cfg = config or GateConfig()
    p_stats = compute_regime_stats(primary_name, base_primary, cand_primary)
    s_stats: Optional[RegimeStats] = None
    if base_secondary is not None and cand_secondary is not None:
        s_stats = compute_regime_stats(secondary_name, base_secondary, cand_secondary)

    reasons: list[str] = []
    accepted = True

    p_net = p_stats.n01_fixed - p_stats.n10_broken
    if p_net < cfg.min_primary_net_gain:
        accepted = False
        reasons.append(
            f"{primary_name} net gain {p_net:+d} < required {cfg.min_primary_net_gain:+d} "
            f"(+{p_stats.n01_fixed}/-{p_stats.n10_broken})"
        )
    if p_stats.n10_broken > cfg.max_primary_regressions:
        accepted = False
        reasons.append(
            f"{primary_name} regressions {p_stats.n10_broken} > max {cfg.max_primary_regressions}"
        )
    if cfg.require_significant_or_zero_regressions:
        if p_stats.n10_broken > 0 and p_stats.mcnemar_exact_p > cfg.alpha:
            accepted = False
            reasons.append(
                f"{primary_name} gain not statistically significant "
                f"(p={p_stats.mcnemar_exact_p:.4f} > {cfg.alpha}) with {p_stats.n10_broken} regression(s)"
            )

    if s_stats is not None:
        s_net = s_stats.n01_fixed - s_stats.n10_broken
        if s_net < cfg.min_secondary_net_gain:
            accepted = False
            reasons.append(
                f"{secondary_name} regressed ({s_net:+d} < min {cfg.min_secondary_net_gain:+d}, "
                f"+{s_stats.n01_fixed}/-{s_stats.n10_broken})"
            )
        if s_stats.n10_broken > cfg.max_secondary_regressions:
            accepted = False
            reasons.append(
                f"{secondary_name} regressions {s_stats.n10_broken} > max {cfg.max_secondary_regressions}"
            )

    anchor_delta: Optional[float] = None
    if base_anchor_pct is not None and cand_anchor_pct is not None:
        anchor_delta = round(float(cand_anchor_pct) - float(base_anchor_pct), 2)
        if anchor_delta < -abs(cfg.max_anchor_drop_pct):
            accepted = False
            reasons.append(
                f"anchor benchmark dropped {anchor_delta:+.2f} pp (limit -{abs(cfg.max_anchor_drop_pct):.2f} pp)"
            )

    composite = p_stats.delta_pct - 2.0 * (100.0 * p_stats.n10_broken / p_stats.n)
    if s_stats is not None:
        composite += 0.75 * s_stats.delta_pct - 2.5 * (100.0 * s_stats.n10_broken / s_stats.n)
    if anchor_delta is not None and anchor_delta < 0:
        composite += anchor_delta

    if accepted:
        note = (
            f"ACCEPTED: {primary_name} {p_stats.base_pct:.1f}%->{p_stats.cand_pct:.1f}% "
            f"(+{p_stats.n01_fixed}/-{p_stats.n10_broken}, p={p_stats.mcnemar_exact_p:.4f})"
        )
        if s_stats is not None:
            note += (
                f" | {secondary_name} {s_stats.base_pct:.1f}%->{s_stats.cand_pct:.1f}% "
                f"(+{s_stats.n01_fixed}/-{s_stats.n10_broken})"
            )
        reasons.append(note)

    return GateDecision(
        accepted=accepted,
        reasons=reasons,
        primary=p_stats,
        secondary=s_stats,
        anchor_delta_pct=anchor_delta,
        composite_score=round(composite, 4),
    )


def load_outcomes_json(path: Path, arm: Optional[str] = None) -> dict[str, bool]:
    """Load ``{problem_id: passed_bool}`` from ApexSwarm or generic eval JSON files."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        results = data.get("results", data.get("tasks", data.get("problems")))
        if isinstance(results, dict):
            if arm is not None:
                if arm not in results:
                    raise ValueError(f"Arm {arm!r} not in {sorted(results.keys())}")
                rows = list(results[arm])
            elif len(results) == 1:
                rows = list(next(iter(results.values())))
            else:
                if all(isinstance(v, (bool, dict)) for v in results.values()):
                    return {
                        str(k): (
                            bool(v)
                            if isinstance(v, bool)
                            else bool(v.get("passed", v.get("correct", v.get("ok", False))))
                        )
                        for k, v in results.items()
                    }
                raise ValueError(f"Multi-arm JSON requires --arm (available: {sorted(results.keys())})")
        elif isinstance(results, list):
            rows = [r for r in results if arm is None or r.get("arm") == arm]
        elif all(isinstance(v, bool) for v in data.values()):
            return {str(k): bool(v) for k, v in data.items()}
        else:
            raise ValueError(f"Unrecognized eval JSON structure in {path}")

    out: dict[str, bool] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        pid = row.get("pid", row.get("id", row.get("task_id", row.get("name", str(idx)))))
        passed = row.get("passed", row.get("correct", row.get("ok", False)))
        if not isinstance(passed, bool) and "score" in row:
            passed = float(row["score"]) >= 1.0
        out[str(pid)] = bool(passed)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Paired McNemar + Wilson CI promotion gate for ApexSwarm evals.")
    parser.add_argument("--base", type=Path, required=True, help="Baseline eval JSON path")
    parser.add_argument("--cand", type=Path, required=True, help="Candidate eval JSON path")
    parser.add_argument("--base-arm", default=None, help="Optional arm name in baseline JSON")
    parser.add_argument("--cand-arm", default=None, help="Optional arm name in candidate JSON")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-net", type=int, default=1)
    parser.add_argument("--max-regressions", type=int, default=1)
    parser.add_argument("--json", action="store_true", help="Output JSON decision")
    args = parser.parse_args(argv)

    base_map = load_outcomes_json(args.base, arm=args.base_arm)
    cand_map = load_outcomes_json(args.cand, arm=args.cand_arm)
    decision = evaluate_promotion_gate(
        base_primary=base_map,
        cand_primary=cand_map,
        config=GateConfig(
            min_primary_net_gain=args.min_net,
            max_primary_regressions=args.max_regressions,
            alpha=args.alpha,
        ),
    )
    if args.json:
        print(json.dumps(decision.to_dict(), indent=2))
    else:
        p = decision.primary
        verdict = "ACCEPT" if decision.accepted else "REJECT"
        print(
            f"[{verdict}] "
            f"base={p.base_passed}/{p.n} ({p.base_pct:.1f}% {p.base_ci_95}) -> "
            f"cand={p.cand_passed}/{p.n} ({p.cand_pct:.1f}% {p.cand_ci_95}) "
            f"| +{p.n01_fixed}/-{p.n10_broken} | McNemar p={p.mcnemar_exact_p:.4f}"
        )
        for r in decision.reasons:
            print(f"  - {r}")
    return 0 if decision.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
