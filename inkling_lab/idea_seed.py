"""Idea-Seeded Multi-Family Orthogonal Wave-1 Seeder for ApexSwarm.

Breaks the correlated-failure ceiling where single-family PlanSearch emits multiple
cosmetic variants of the same broken algorithm (e.g. self-collapsing EMA throttlers,
zero-probe POMDP policies, or livelocking consensus timers).

Design principles (100% domain-agnostic, zero task hardcoding):
  1. Structural Problem Archetype Detection (`detect_problem_archetype`):
     Reuses and refines `inkling_lab.sim_verify.classify_prompt_archetype` into 6
     actionable algorithmic families:
       - `closed_loop_control`
       - `distributed_consensus`
       - `online_pomdp_probe`
       - `stateful_spec_engine`
       - `combinatorial_algo`
       - `standard`
  2. Zero-Latency Orthogonal Mechanism Seed Bank (`build_orthogonal_mechanism_seeds`):
     Provides genuinely distinct algorithmic paradigms + non-negotiable mathematical
     invariants + explicit anti-patterns for each archetype.
  3. Optional Multi-Family Parallel Hypothesis Generator (`generate_multi_family_seeds`):
     Queries distinct model families in parallel for novel problem-specific mechanism
     hypotheses, deduplicates correlated/overlapping ideas using structural
     token/keyword Jaccard orthogonality, and backfills remaining Wave-1 lanes from
     the deterministic orthogonal bank.
  4. Non-Destructive Solver Prompt Injection (`inject_seed_into_solver_prompt`):
     Conditions each Wave-1 solver lane onto its assigned mechanism without clobbering
     trailing output-format or code-only directives.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
import json
import re
from typing import Any, Awaitable, Callable, Mapping, Sequence

try:
    from inkling_lab import sim_verify as _sim_verify
except Exception:  # pragma: no cover - fallback when imported standalone
    _sim_verify = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Problem Archetype Taxonomy & Detection
# ---------------------------------------------------------------------------


class ProblemArchetype(str, Enum):
    CLOSED_LOOP_CONTROL = "closed_loop_control"
    DISTRIBUTED_CONSENSUS = "distributed_consensus"
    ONLINE_POMDP_PROBE = "online_pomdp_probe"
    STATEFUL_SPEC_ENGINE = "stateful_spec_engine"
    COMBINATORIAL_ALGO = "combinatorial_algo"
    STANDARD = "standard"


@dataclass(frozen=True)
class ArchetypeDetection:
    archetype: ProblemArchetype
    cues: tuple[str, ...]
    sim_verify_archetype: str


_DISTRIBUTED_CONSENSUS_CUES = (
    r"\bbyzantine\b",
    r"\bbft\b",
    r"\braft\b",
    r"\bpaxos\b",
    r"\bquorum\b",
    r"\bview[_\s-]?change\b",
    r"\bappend[_\s-]?entries\b",
    r"\brequest[_\s-]?vote\b",
    r"\bleader\s+election\b",
    r"\bequivocat",
    r"\bconsensus\b",
    r"\breplicated\s+(?:log|kv|state)\b",
    r"\bquorum\s+certificate\b|\bqc\b",
    r"\bpartition\b.*\b(?:leader|node|replica|quorum|heal)\b",
)

_ONLINE_POMDP_CUES = (
    r"\bpomdp\b",
    r"\bpartial(?:ly)?\s+observ",
    r"\buncalibrated\s+sensor",
    r"\bactive\s+prob",
    r"\bprobe\s+budget\b|\bbudgeted\s+prob",
    r"\bvalue\s+of\s+information\b|\bvoi\b",
    r"\binformation\s+gain\b",
    r"\bbandit\b|\bmulti[-_\s]?armed\b",
    r"\bthompson\s+sampling\b|\bucb\b",
    r"\bexploration\b.*\bexploitation\b",
    r"\bbelief\s+state\b|\bbayesian\s+posterior\b",
    r"\bsensor\s+(?:calibration|sensitivity|specificity|noise|reliability)\b",
    r"\bhidden\s+state\b.*\b(?:probe|query|inspect|observe)\b",
    r"\bsequential\s+(?:testing|probing|inspection|decision)\b",
)

_STRONG_POMDP_SINGLETONS = (
    r"\bpomdp\b",
    r"\buncalibrated\s+sensor",
    r"\bvalue\s+of\s+information\b",
    r"\bprobe\s+budget\b",
    r"\bthompson\s+sampling\b",
)

_CLOSED_LOOP_CONTROL_CUES = (
    r"\bclosed[_\s-]?loop\b",
    r"\bfeedback\s+loop\b",
    r"\bhysteresis\b",
    r"\btipping\s+point\b",
    r"\bearly[_\s-]?warning\b",
    r"\bdrift\s+detect",
    r"\banomaly\s+detect",
    r"\bthrottl",
    r"\bbackpressure\b",
    r"\bcongestion\s+control\b",
    r"\bcircuit[_\s-]?breaker\b",
    r"\brate[_\s-]?limit(?:er)?\b",
    r"\btoken[_\s-]?bucket\b",
    r"\bsliding[_\s-]?window\b",
    r"\bpid\s+controller\b",
    r"\badaptive\s+(?:controller|policy|scheduler|throttl|admission)\b",
    r"\bcascade\s+control\b|\bload\s+shedding\b",
    r"\bstep\s*\(|\bon[_\s-]?step\b|\bobserve\s*\(",
)

_STATEFUL_SPEC_CUES = (
    r"\bstate[_\s-]?machine\b",
    r"\bdiscrete[_\s-]?event\b",
    r"\bevent[_\s-]?loop\b",
    r"\border[_\s-]?book\b",
    r"\bmatching[_\s-]?engine\b",
    r"\bworkflow[_\s-]?engine\b",
    r"\bscheduler\b",
    r"\binterpreter\b|\bvirtual\s+machine\b|\bbytecode\b",
    r"\bsql\s+engine\b|\bquery\s+engine\b|\bdatabase\s+engine\b",
    r"\btransaction(?:al)?\b.*\b(?:commit|rollback|mvcc|isolation)\b",
    r"\bparser\b.*\b(?:ast|evaluat|grammar|lexer|token)\b",
    r"\bregex\s+engine\b|\bautomaton\b",
    r"\bsimulat(?:e|ion|or)\b",
    r"\bprotocol\b.*\b(?:codec|frame|handshake|state)\b",
)

_COMBINATORIAL_ALGO_CUES = (
    r"\bdynamic\s+programming\b|\bdp\s+table\b|\bbitmask\b",
    r"\bshortest\s+path\b|\bdijkstra\b|\bbellman\b|\bfloyd\b",
    r"\bmax(?:imum)?\s+flow\b|\bmin(?:imum)?\s+cut\b|\bbipartite\s+matching\b",
    r"\bsegment\s+tree\b|\bfenwick\b|\bbinary\s+indexed\s+tree\b",
    r"\bsuffix\s+(?:array|automaton|tree)\b|\baho[-_\s]?corasick\b|\bkmp\b",
    r"\bcombinatorial\b|\bpermutation\b|\bsubset\s+sum\b|\bknapsack\b",
    r"\bbranch\s+and\s+bound\b|\bbacktrack|\bsat\s+solver\b|\bcsp\b",
    r"\bconvex\s+hull\b|\bsweep\s+line\b|\bvoronoi\b|\bdelaunay\b",
    r"\bmodulo\s+10\^?9\s*\+\s*7\b|\bmod\s+998244353\b|\bmodular\s+inverse\b",
    r"\bminimum\s+spanning\s+tree\b|\bstrongly\s+connected\b|\btopological\s+sort\b",
    r"\bgame\s+theory\b|\bsprague[-_\s]?grundy\b|\bminimax\b|\boptimal\s+play\b",
    r"\bgraph\b.*\b(?:vertices|edges|weighted|directed|undirected|cycle|tree)\b",
    r"\b1\s*<=\s*[nm]\s*<=\s*10\^?[456]\b|\bo\([nv]\s*log\s*[nv]\)",
)


def _match_cues(low_text: str, patterns: Sequence[str]) -> tuple[str, ...]:
    return tuple(p for p in patterns if re.search(p, low_text, re.S))


def detect_problem_archetype_detail(prompt: str) -> ArchetypeDetection:
    """Classify a prompt into one of the 6 structural Wave-1 seeding archetypes."""
    low = (prompt or "").lower()
    sv_arch_val = "general"
    sv_cues: tuple[str, ...] = ()
    if _sim_verify is not None:
        sv_arch, sv_cues = _sim_verify.classify_prompt_archetype(prompt or "")
        sv_arch_val = sv_arch.value

    if len(low.strip()) < 24:
        return ArchetypeDetection(ProblemArchetype.STANDARD, (), sv_arch_val)

    dist_hits = _match_cues(low, _DISTRIBUTED_CONSENSUS_CUES)
    if sv_arch_val == "distributed_protocol" or len(dist_hits) >= 2:
        return ArchetypeDetection(
            ProblemArchetype.DISTRIBUTED_CONSENSUS,
            tuple(dict.fromkeys(dist_hits + sv_cues)),
            sv_arch_val,
        )

    pomdp_hits = _match_cues(low, _ONLINE_POMDP_CUES)
    strong_pomdp = _match_cues(low, _STRONG_POMDP_SINGLETONS)
    if len(pomdp_hits) >= 2 or (
        len(strong_pomdp) >= 1
        and re.search(r"\b(?:budget|probe|sensor|belief|bandit|decide|action|policy)\b", low)
    ):
        return ArchetypeDetection(
            ProblemArchetype.ONLINE_POMDP_PROBE,
            tuple(dict.fromkeys(pomdp_hits + strong_pomdp)),
            sv_arch_val,
        )

    ctrl_hits = _match_cues(low, _CLOSED_LOOP_CONTROL_CUES)
    if sv_arch_val == "closed_loop_controller" or len(ctrl_hits) >= 2:
        return ArchetypeDetection(
            ProblemArchetype.CLOSED_LOOP_CONTROL,
            tuple(dict.fromkeys(ctrl_hits + sv_cues)),
            sv_arch_val,
        )

    spec_hits = _match_cues(low, _STATEFUL_SPEC_CUES)
    if sv_arch_val == "stateful_simulation" or len(spec_hits) >= 2:
        return ArchetypeDetection(
            ProblemArchetype.STATEFUL_SPEC_ENGINE,
            tuple(dict.fromkeys(spec_hits + sv_cues)),
            sv_arch_val,
        )

    comb_hits = _match_cues(low, _COMBINATORIAL_ALGO_CUES)
    if len(comb_hits) >= 2:
        return ArchetypeDetection(
            ProblemArchetype.COMBINATORIAL_ALGO,
            comb_hits,
            sv_arch_val,
        )

    return ArchetypeDetection(ProblemArchetype.STANDARD, (), sv_arch_val)


def detect_problem_archetype(prompt: str) -> ProblemArchetype:
    """Return the canonical `ProblemArchetype` (subclass of `str`) for `prompt`."""
    return detect_problem_archetype_detail(prompt).archetype


def _normalize_archetype(archetype: ProblemArchetype | str | None, prompt: str) -> ProblemArchetype:
    if archetype is None:
        return detect_problem_archetype(prompt)
    if isinstance(archetype, ProblemArchetype):
        return archetype
    raw = str(archetype).strip().lower()
    # Accept sim_verify aliases cleanly as well
    alias_map = {
        "distributed_protocol": ProblemArchetype.DISTRIBUTED_CONSENSUS,
        "closed_loop_controller": ProblemArchetype.CLOSED_LOOP_CONTROL,
        "stateful_simulation": ProblemArchetype.STATEFUL_SPEC_ENGINE,
        "general": ProblemArchetype.STANDARD,
    }
    if raw in alias_map:
        return alias_map[raw]
    try:
        return ProblemArchetype(raw)
    except ValueError:
        return ProblemArchetype.STANDARD


# ---------------------------------------------------------------------------
# 2. MechanismSeed Data Model & Structural Jaccard Orthogonality Engine
# ---------------------------------------------------------------------------


_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
        "only", "must", "never", "always", "every", "each", "when", "where", "while",
        "without", "using", "based", "explicit", "strict", "clean", "exact", "pure",
        "state", "system", "model", "policy", "algorithm", "solution", "code", "python",
        "implement", "implementation", "problem", "input", "output", "value", "values",
        "step", "steps", "data", "handle", "avoid", "ensure", "guarantee", "prevent",
        "before", "after", "during", "across", "rather", "than", "also", "both", "all",
        "any", "not", "can", "will", "should", "may", "are", "was", "were", "has", "have",
        "its", "their", "your", "our", "via", "per", "one", "two", "more", "less", "high",
        "low", "new", "old", "non", "zero", "true", "false", "none",
    }
)
_TOKEN_RE = re.compile(r"[a-z][a-z0-9_]{2,}")


def extract_structural_tokens(text: str) -> frozenset[str]:
    """Extract normalized algorithmic/structural keywords for orthogonality scoring."""
    tokens: set[str] = set()
    for raw in _TOKEN_RE.findall((text or "").lower()):
        parts = [raw] + ([p for p in raw.split("_") if len(p) >= 3] if "_" in raw else [])
        for tok in parts:
            if tok not in _STOPWORDS and len(tok) >= 3:
                tokens.add(tok)
    return frozenset(tokens)


@dataclass(frozen=True)
class MechanismSeed:
    seed_id: str
    archetype: str
    paradigm_name: str
    core_mechanism: str
    invariants: tuple[str, ...]
    anti_patterns: tuple[str, ...]
    source: str = "deterministic_bank"
    signature_tokens: tuple[str, ...] = ()

    def structural_tokens(self) -> frozenset[str]:
        if self.signature_tokens:
            return frozenset(t.lower() for t in self.signature_tokens if t) | extract_structural_tokens(
                f"{self.paradigm_name} {self.core_mechanism}"
            )
        return extract_structural_tokens(
            f"{self.paradigm_name} {self.core_mechanism} " + " ".join(self.invariants)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed_id": self.seed_id,
            "archetype": self.archetype,
            "paradigm_name": self.paradigm_name,
            "core_mechanism": self.core_mechanism,
            "invariants": list(self.invariants),
            "anti_patterns": list(self.anti_patterns),
            "source": self.source,
        }


def jaccard_similarity(a: set[str] | frozenset[str], b: set[str] | frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def orthogonality_score(seed_a: MechanismSeed, seed_b: MechanismSeed) -> float:
    """Return structural orthogonality in [0.0, 1.0] (1.0 = completely disjoint mechanisms)."""
    return 1.0 - jaccard_similarity(seed_a.structural_tokens(), seed_b.structural_tokens())


def pairwise_orthogonality(seeds: Sequence[MechanismSeed]) -> float:
    """Minimum pairwise orthogonality across a set of seeds (1.0 if <2 seeds)."""
    if len(seeds) < 2:
        return 1.0
    min_orth = 1.0
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            min_orth = min(min_orth, orthogonality_score(seeds[i], seeds[j]))
    return round(min_orth, 4)


def select_orthogonal_seeds(
    candidates: Sequence[MechanismSeed],
    *,
    n_seeds: int = 3,
    max_jaccard: float = 0.45,
    allow_relaxed_backfill: bool = False,
) -> list[MechanismSeed]:
    """Select up to `n_seeds` maximally orthogonal seeds, rejecting correlated duplicates.

    Uses greedy farthest-point sampling under structural token Jaccard similarity:
    any candidate with `jaccard(cand, s) > max_jaccard` for an already-selected seed `s`
    is filtered out unless `allow_relaxed_backfill=True` and fewer than `n_seeds` pass.
    """
    if n_seeds <= 0 or not candidates:
        return []
    tok_cache = [c.structural_tokens() for c in candidates]
    selected_idxs: list[int] = [0]

    while len(selected_idxs) < n_seeds:
        best_idx: int | None = None
        best_min_orth = -1.0
        for i in range(len(candidates)):
            if i in selected_idxs:
                continue
            sims = [jaccard_similarity(tok_cache[i], tok_cache[j]) for j in selected_idxs]
            max_sim = max(sims)
            if max_sim > max_jaccard:
                continue
            min_orth = 1.0 - max_sim
            if min_orth > best_min_orth:
                best_min_orth = min_orth
                best_idx = i
        if best_idx is None:
            break
        selected_idxs.append(best_idx)

    if allow_relaxed_backfill and len(selected_idxs) < min(n_seeds, len(candidates)):
        while len(selected_idxs) < min(n_seeds, len(candidates)):
            best_idx = None
            best_min_orth = -1.0
            for i in range(len(candidates)):
                if i in selected_idxs:
                    continue
                max_sim = max(jaccard_similarity(tok_cache[i], tok_cache[j]) for j in selected_idxs)
                min_orth = 1.0 - max_sim
                if min_orth > best_min_orth:
                    best_min_orth = min_orth
                    best_idx = i
            if best_idx is None:
                break
            selected_idxs.append(best_idx)

    return [candidates[i] for i in selected_idxs]


# ---------------------------------------------------------------------------
# 3. Deterministic Zero-Latency Orthogonal Mechanism Seed Bank
# ---------------------------------------------------------------------------


_SEED_BANK: dict[ProblemArchetype, tuple[MechanismSeed, ...]] = {
    ProblemArchetype.CLOSED_LOOP_CONTROL: (
        MechanismSeed(
            seed_id="clc_decoupled_observer",
            archetype=ProblemArchetype.CLOSED_LOOP_CONTROL.value,
            paradigm_name="Decoupled Plant-Observer + Feedforward Admission Control",
            core_mechanism=(
                "Strictly separate latent plant health/capacity estimation from the actuator's own "
                "throttled output (never feed clipped served load back into the baseline capacity EMA). "
                "Track exogenous health indicators directly with dual-timescale smoothing (fast hazard "
                "sensor + slow healthy baseline) and compute control setpoints from observed plant headroom."
            ),
            invariants=(
                "Zero self-induced feedback collapse: under nominal healthy signals, throughput/cap MUST remain near full capacity.",
                "Maintain a strictly positive recovery slope whenever stress clears; never pin permanently at the floor.",
                "Bound per-tick actuation slew rate so transient single-tick glitches cannot destabilize capacity.",
            ),
            anti_patterns=(
                "Feeding throttled output `served` directly back into `eff_cap = EMA(served)` causing exponential collapse.",
                "Using a single symmetric threshold that oscillates or cuts capacity on healthy noise.",
            ),
            signature_tokens=("observer", "feedforward", "decoupled", "headroom", "timescale", "slew"),
        ),
        MechanismSeed(
            seed_id="clc_hysteresis_aimd_fsm",
            archetype=ProblemArchetype.CLOSED_LOOP_CONTROL.value,
            paradigm_name="Hysteresis Regime FSM + Asymmetric AIMD Recovery",
            core_mechanism=(
                "Encode operating regimes as an explicit finite-state machine (NOMINAL -> CAUTION -> "
                "SHED -> RECOVERY) guarded by asymmetric enter/exit hysteresis bands and consecutive "
                "persistence counters. Apply multiplicative backoff only on confirmed overload and "
                "additive/proportional probe-ramp during recovery."
            ),
            invariants=(
                "Asymmetric deadband: exit-from-stress threshold is strictly calmer than enter-stress threshold.",
                "Persistence filter prevents 1-tick spikes from triggering shed transitions.",
                "Monotonic recovery guarantee once consecutive healthy ticks exceed cooldown.",
            ),
            anti_patterns=(
                "Identical enter/exit thresholds causing bang-bang chatter.",
                "Immediate drastic throttling on a single noisy sample without persistence confirmation.",
            ),
            signature_tokens=("hysteresis", "aimd", "fsm", "regime", "backoff", "cooldown", "deadband"),
        ),
        MechanismSeed(
            seed_id="clc_robust_cusum_detector",
            archetype=ProblemArchetype.CLOSED_LOOP_CONTROL.value,
            paradigm_name="Robust Residual CUSUM / Median-MAD Drift Isolator",
            core_mechanism=(
                "Normalize incoming telemetry against a robust rolling median and MAD (or trimmed "
                "residual baseline) with explicit step-change/deploy re-baselining, then accumulate "
                "one-sided Page-Hinkley / CUSUM statistics to distinguish persistent degradation "
                "slopes from benign level shifts or stationary variance."
            ),
            invariants=(
                "Scale-invariant z-scoring immune to absolute magnitude changes across workloads.",
                "Zero false alarms on stationary healthy traces or abrupt benign step/deploy shifts.",
                "Positive lead-time detection before catastrophic tipping or failure thresholds.",
            ),
            anti_patterns=(
                "Tight raw standard-deviation margins that fire false positives on healthy regimes.",
                "Confusing one-time step jumps (deploys) with sustained monotonic drift/leaks.",
            ),
            signature_tokens=("cusum", "median", "mad", "changepoint", "residual", "drift", "rebaseline"),
        ),
        MechanismSeed(
            seed_id="clc_lyapunov_barrier_mpc",
            archetype=ProblemArchetype.CLOSED_LOOP_CONTROL.value,
            paradigm_name="Short-Horizon Predictive Rollout + Control Barrier Filter",
            core_mechanism=(
                "Fit a local O(1) recursive linear trend over recent state variables, roll out "
                "candidate actions over a 2-to-4 tick lookahead horizon, and select the highest-utility "
                "action that satisfies a discrete Control Barrier / Lyapunov safety inequality."
            ),
            invariants=(
                "Forward invariance of the safe region whenever a feasible safe action exists.",
                "Deterministic closed-form O(1) candidate evaluation per step.",
                "Smooth utility-safety tradeoff without abrupt floor cliffs.",
            ),
            anti_patterns=(
                "Purely reactive zero-lookahead control that reacts only after tipping lock-in.",
                "Unbounded integral accumulator windup after prolonged saturation.",
            ),
            signature_tokens=("lyapunov", "barrier", "lookahead", "predictive", "rollout", "trend"),
        ),
    ),
    ProblemArchetype.ONLINE_POMDP_PROBE: (
        MechanismSeed(
            seed_id="pomdp_bayesian_voi_floor",
            archetype=ProblemArchetype.ONLINE_POMDP_PROBE.value,
            paradigm_name="Bayesian Belief Filter + Value-of-Information (VOI) with Calibration Floor",
            core_mechanism=(
                "Maintain explicit posterior distributions over both latent item/world state and "
                "each sensor's Beta-Bernoulli confusion rates (sensitivity, false-positive rate). "
                "Compute expected Value of Information `E[max_a U(a|y)] - max_a E[U(a)]` minus probe "
                "cost, augmented by a mandatory active-calibration floor whenever sensor separation "
                "uncertainty is uncalibrated."
            ),
            invariants=(
                "NEVER skip probing due to symmetric cold-start priors (e.g. `sens == fp == 0.5` MUST trigger calibration probes, never zero-probe deadlock).",
                "Strict budget accounting: total probe cost never exceeds remaining budget.",
                "Every episode/item terminates with an explicit valid terminal decision.",
            ),
            anti_patterns=(
                "Guarding probes with `if abs(sens - fp) < eps: continue` on symmetric Beta(2,2) priors -> 0 probes ever executed.",
                "Trusting uncalibrated noisy sensors as ground truth without posterior likelihood updates.",
            ),
            signature_tokens=("bayesian", "voi", "posterior", "confusion", "calibration", "likelihood"),
        ),
        MechanismSeed(
            seed_id="pomdp_ucb_thompson_explorer",
            archetype=ProblemArchetype.ONLINE_POMDP_PROBE.value,
            paradigm_name="Optimistic UCB / Mutual-Information Exploration Scheduler",
            core_mechanism=(
                "Score each probe using an Upper Confidence Bound on its expected mutual information "
                "(KL divergence / entropy reduction upper bound derived from empirical Beta counts) "
                "so unmeasured sensors carry optimistic exploration bonus early and naturally decay "
                "toward pure exploitation once reliably calibrated."
            ),
            invariants=(
                "Optimism under uncertainty guarantees strictly positive early probing on every unknown sensor.",
                "Laplace-smoothed counts prevent division-by-zero or zero-probability posterior collapse.",
                "Budget feasibility enforced before issuing any probe.",
            ),
            anti_patterns=(
                "Greedy point-estimate exploitation before gathering minimum sensor samples.",
                "Allowing posterior probabilities to snap to exact 0.0 or 1.0 on noisy observations.",
            ),
            signature_tokens=("ucb", "thompson", "mutual", "entropy", "kl", "optimistic", "laplace"),
        ),
        MechanismSeed(
            seed_id="pomdp_lagrangian_shadow_price",
            archetype=ProblemArchetype.ONLINE_POMDP_PROBE.value,
            paradigm_name="Online Lagrangian Shadow-Price / Whittle-Index Budget Allocator",
            core_mechanism=(
                "Manage the global probe budget via an online dual shadow price `lambda` updated by "
                "projected subgradient descent against target burn rate (`remaining_budget / remaining_horizon`). "
                "Probe iff `(expected_marginal_gain + exploration_bonus) / probe_cost > lambda`, with "
                "asymmetric error-cost weighting for terminal actions."
            ),
            invariants=(
                "Adaptive shadow price prevents both budget starvation (spending 0%) and premature exhaustion (burning 100% in first 10% of episodes).",
                "Handles heterogeneous probe costs and asymmetric false-positive/false-negative penalties.",
                "Hard budget guard strictly prevents overspend.",
            ),
            anti_patterns=(
                "Static fixed threshold that either never probes or exhausts budget immediately.",
                "Ignoring remaining horizon length when deciding marginal probe worth.",
            ),
            signature_tokens=("lagrangian", "whittle", "shadow", "subgradient", "dual", "burn"),
        ),
        MechanismSeed(
            seed_id="pomdp_two_phase_sprt",
            archetype=ProblemArchetype.ONLINE_POMDP_PROBE.value,
            paradigm_name="Two-Phase Explore-Then-Commit + Sequential Probability Ratio Stopping",
            core_mechanism=(
                "Reserve an explicit bounded fraction of the probe budget for structured initial "
                "sensor calibration (measuring empirical accuracy across sensors), then run "
                "log-likelihood Sequential Probability Ratio Testing (SPRT) with upper/lower "
                "confidence stopping thresholds per item."
            ),
            invariants=(
                "Guaranteed minimum calibration sample count before committing to sensor ranking.",
                "Log-odds accumulation avoids floating-point underflow across sequential probes.",
                "Guaranteed stopping within per-item probe limit and global budget.",
            ),
            anti_patterns=(
                "Unbounded probing loops without terminal stopping fallback.",
                "Unscaled product of raw probabilities underflowing to 0.0.",
            ),
            signature_tokens=("sprt", "logodds", "explore", "commit", "stopping", "reserve"),
        ),
    ),
    ProblemArchetype.DISTRIBUTED_CONSENSUS: (
        MechanismSeed(
            seed_id="dc_monotonic_quorum_sm",
            archetype=ProblemArchetype.DISTRIBUTED_CONSENSUS.value,
            paradigm_name="Strict Monotonic Term/View + Unified Validation-Gate State Machine",
            core_mechanism=(
                "Model each replica as a pure transition machine over `(term/view, role, voted_for, "
                "locked_qc, decided, quorum_maps)` where EVERY inbound message passes a single defensive "
                "validation gate (schema/non-None checks, valid sender membership, quorum size >= threshold, "
                "monotonic term/view guard) BEFORE any state mutation."
            ),
            invariants=(
                "Strict term/view monotonicity: never regress to a lower term/view or double-vote in the same epoch.",
                "Quorum intersection (`> N/2` crash-fault, `>= 2f+1` BFT) verified on unique valid sender IDs.",
                "View-change / election timeout strictly exceeds full protocol round-trip latency (`timeout >= 3 * rtt`).",
            ),
            anti_patterns=(
                "Setting 1-tick view-change timeouts shorter than 3-tick BFT RTT -> perpetual view-jump livelock.",
                "Throwing uncaught exceptions when validating `None` or forged `locked_value` fields.",
            ),
            signature_tokens=("monotonic", "validation", "gate", "quorum", "epoch", "rtt", "membership"),
        ),
        MechanismSeed(
            seed_id="dc_locked_qc_hotstuff",
            archetype=ProblemArchetype.DISTRIBUTED_CONSENSUS.value,
            paradigm_name="Two-Phase Locked-QC Safety + Pacemaker Liveness & Catch-Up Sync",
            core_mechanism=(
                "Decouple BFT safety (highest verified PrepareQC / LockedQC rule + per-`(view, phase, sender)` "
                "equivocation deduplication) from liveness (pacemaker with bounded exponential backoff, "
                "deterministic primary rotation, immediate new-leader PROPOSE on view-change quorum, and "
                "direct CommitQC/Decide proof forwarding for lagging replicas)."
            ),
            invariants=(
                "Agreement: no two honest nodes ever decide conflicting values under <= f Byzantine faults.",
                "View-change completion MUST immediately trigger the new primary's proposal (never stall silently).",
                "Lagging or healed-partition nodes decide immediately upon receiving a valid commit certificate.",
            ),
            anti_patterns=(
                "Returning `[]` from view-change quorum handler without emitting leader PROPOSE -> SAFE_STALLED.",
                "Accepting unverified or under-quorum QCs or letting colluding senders vote twice in one quorum.",
            ),
            signature_tokens=("hotstuff", "pacemaker", "locked", "equivocation", "catchup", "certificate"),
        ),
        MechanismSeed(
            seed_id="dc_index_raft_replication",
            archetype=ProblemArchetype.DISTRIBUTED_CONSENSUS.value,
            paradigm_name="Index-Driven Raft Log Replication + Staggered Election & Read-Barrier",
            core_mechanism=(
                "Drive log replication strictly via per-follower `next_index`/`match_index`, authoritative "
                "current-term majority commit advancement, deterministic staggered election timeouts "
                "strictly slower than leader heartbeat cadence, and quorum read-index confirmation so "
                "partitioned stale leaders never serve linearizable reads."
            ),
            invariants=(
                "At most one leader per term; minority partition can neither commit writes nor serve stale linearizable reads.",
                "Commit index advances ONLY for entries replicated to a strict majority from the leader's current term.",
                "Staggered per-node election timeouts prevent synchronized split-vote elections.",
            ),
            anti_patterns=(
                "Identical deterministic election timeouts across all nodes causing perpetual split votes (0 leaders).",
                "Serving local KV state on a partitioned former leader without quorum confirmation.",
            ),
            signature_tokens=("raft", "nextindex", "matchindex", "heartbeat", "staggered", "linearizable", "barrier"),
        ),
        MechanismSeed(
            seed_id="dc_idempotent_dedup_retransmit",
            archetype=ProblemArchetype.DISTRIBUTED_CONSENSUS.value,
            paradigm_name="Idempotent Set-Indexed Message Deduplication + Periodic Retransmit",
            core_mechanism=(
                "Guarantee tolerance to packet loss, duplication, and reordering by indexing all protocol "
                "evidence in idempotent sets keyed by `(epoch, phase, sender)` and scheduling bounded "
                "periodic retransmission of uncommitted proposals/votes until quorum completion."
            ),
            invariants=(
                "Duplicate message delivery is strictly idempotent and never inflates quorum counts.",
                "Out-of-order messages buffer cleanly without corrupting phase state.",
                "Dropped packets recover automatically on subsequent ticks without manual intervention.",
            ),
            anti_patterns=(
                "Counting list length of received votes without deduplicating sender IDs.",
                "Fire-and-forget single transmission with no retransmit under packet loss.",
            ),
            signature_tokens=("idempotent", "dedup", "retransmit", "reorder", "buffer", "packet"),
        ),
    ),
    ProblemArchetype.STATEFUL_SPEC_ENGINE: (
        MechanismSeed(
            seed_id="sse_canonical_transactional",
            archetype=ProblemArchetype.STATEFUL_SPEC_ENGINE.value,
            paradigm_name="Normalized Canonical Store + Validate-Before-Mutate Transactions",
            core_mechanism=(
                "Maintain a single normalized source of truth (avoiding redundant derived caches that drift), "
                "validate all preconditions upfront before mutating any state so rejected operations have "
                "zero side effects, and compute projections cleanly from canonical records."
            ),
            invariants=(
                "Atomicity: invalid/rejected operations leave internal state bit-identical.",
                "Deterministic tie-breaking across all queries and iterations.",
                "Exact boundary behavior on empty stores, duplicates, and deletion of missing keys.",
            ),
            anti_patterns=(
                "Mutating primary tables halfway through an operation before checking a failing constraint.",
                "Maintaining unsynchronized secondary caches that return stale results after updates.",
            ),
            signature_tokens=("canonical", "transactional", "atomic", "rollback", "normalized", "precondition"),
        ),
        MechanismSeed(
            seed_id="sse_transition_heap_queue",
            archetype=ProblemArchetype.STATEFUL_SPEC_ENGINE.value,
            paradigm_name="Declarative Transition Table + Monotonic-Seq Min-Heap Event Queue",
            core_mechanism=(
                "Represent legal lifecycle transitions in an explicit transition table and schedule "
                "time/priority events via a `heapq` min-heap keyed by `(timestamp, priority, monotonic_seq)` "
                "with lazy cancellation markers for deterministic O(log N) event dispatch."
            ),
            invariants=(
                "Strict total ordering via monotonic sequence numbers eliminates non-deterministic ties.",
                "Illegal state transitions fail explicitly according to spec rather than corrupting state.",
                "O(log N) scheduling scales cleanly without O(N^2) polling loops.",
            ),
            anti_patterns=(
                "Spaghetti nested `if/elif` chains missing cross-state cancellation/expiry transitions.",
                "Iterating unordered sets when tie-breaking order matters.",
            ),
            signature_tokens=("heapq", "transition", "declarative", "monotonic", "priority", "cancellation"),
        ),
        MechanismSeed(
            seed_id="sse_ir_pipeline",
            archetype=ProblemArchetype.STATEFUL_SPEC_ENGINE.value,
            paradigm_name="Layered Lex-Parse-IR-Eval Architecture with Isolated Environments",
            core_mechanism=(
                "Strictly decouple syntax parsing into explicit immutable AST/IR nodes, run a dedicated "
                "validation/planning pass over the IR, and execute against an explicitly scoped runtime "
                "environment so grammar corner cases never tangle with execution semantics."
            ),
            invariants=(
                "Clean separation of parse/syntax errors vs runtime/semantic errors.",
                "Full compositional support for nested/recursive expressions and scoping rules.",
                "Zero shared mutable defaults or leaked global state across instances.",
            ),
            anti_patterns=(
                "Fragile ad-hoc regex splitting on nested syntax/parentheses/quotes.",
                "Mixing parsing mutations directly with evaluation side effects.",
            ),
            signature_tokens=("lexer", "parser", "ast", "ir", "grammar", "scoped", "compositional"),
        ),
        MechanismSeed(
            seed_id="sse_indexed_epoch_tombstone",
            archetype=ProblemArchetype.STATEFUL_SPEC_ENGINE.value,
            paradigm_name="Dual-Indexed Structure with Epoch-Versioned Lazy Invalidation",
            core_mechanism=(
                "Pair primary hash storage with ordered index structures using monotonic version epochs "
                "and tombstones to guarantee exact lookup/range semantics with amortized O(log N) updates."
            ),
            invariants=(
                "Stale index entries are discarded immediately upon epoch mismatch.",
                "Exact consistency between point lookups, range scans, and aggregate counts.",
            ),
            anti_patterns=(
                "Linear O(N) scans inside hot mutation/query paths causing sandbox timeouts.",
            ),
            signature_tokens=("tombstone", "epoch", "indexed", "amortized", "range", "versioned"),
        ),
    ),
    ProblemArchetype.COMBINATORIAL_ALGO: (
        MechanismSeed(
            seed_id="comb_bottom_up_dp",
            archetype=ProblemArchetype.COMBINATORIAL_ALGO.value,
            paradigm_name="Exact Bottom-Up Dynamic Programming with Minimal State Compression",
            core_mechanism=(
                "Define a provably sufficient minimal DP state space with explicit base cases, "
                "bottom-up topological transition order, and rolling-array/bitmask compression to "
                "eliminate recursion overhead and guarantee exact optimality."
            ),
            invariants=(
                "100% exact optimality (never approximate greedy on non-matroid subproblems).",
                "Iterative bottom-up transitions prevent Python recursion-depth errors.",
                "Exact integer/modular arithmetic with verified empty/singleton base cases.",
            ),
            anti_patterns=(
                "Exponential unmemoized recursion or floating-point rounding on exact integer objectives.",
                "Off-by-one initialization on sentinel +/-infinity states.",
            ),
            signature_tokens=("dp", "bitmask", "rolling", "topological", "memoization", "subproblem"),
        ),
        MechanismSeed(
            seed_id="comb_graph_flow_reduction",
            archetype=ProblemArchetype.COMBINATORIAL_ALGO.value,
            paradigm_name="Graph / Network-Flow / Shortest-Path Structural Reduction",
            core_mechanism=(
                "Reduce constraints into an explicit graph formulation (Dijkstra, 0-1 BFS, Dinic max-flow, "
                "Tarjan SCC, or DSU) using compact adjacency lists and iterative stack/queue traversal "
                "for guaranteed polynomial worst-case complexity."
            ),
            invariants=(
                "Terminates cleanly on cyclic, disconnected, multi-edge, and zero-weight graphs.",
                "Iterative traversal avoids stack overflow on deep linear chains.",
                "Strict worst-case complexity within O((V+E) log V) or polynomial flow bounds.",
            ),
            anti_patterns=(
                "Assuming input graph is connected, simple, or a tree without checking.",
                "Recursive DFS on N=10^5 chain graphs causing RecursionError.",
            ),
            signature_tokens=("dijkstra", "dinic", "flow", "scc", "dsu", "bfs", "adjacency"),
        ),
        MechanismSeed(
            seed_id="comb_parametric_search_dnc",
            archetype=ProblemArchetype.COMBINATORIAL_ALGO.value,
            paradigm_name="Binary-Search-on-Answer + Sweep-Line / Fenwick Feasibility Oracle",
            core_mechanism=(
                "Convert the optimization objective into a monotonic boolean predicate `feasible(mid)` "
                "solved in O(N) or O(N log N) via sweep-line, two-pointers, or Fenwick/segment tree, "
                "wrapped in an exact integer binary search with proven loop termination."
            ),
            invariants=(
                "Feasibility predicate is strictly monotonic over the search interval.",
                "Exact integer bounds `[lo, hi]` with `mid = (lo + hi) // 2` prevent infinite loops.",
                "Total runtime strictly bounded by O(N log N log M).",
            ),
            anti_patterns=(
                "Applying binary search to a non-monotonic or multimodal objective.",
                "Quadratic O(N^2) feasibility check inside binary search.",
            ),
            signature_tokens=("binary", "monotonic", "feasible", "sweepline", "fenwick", "parametric"),
        ),
        MechanismSeed(
            seed_id="comb_algebraic_matroid_greedy",
            archetype=ProblemArchetype.COMBINATORIAL_ALGO.value,
            paradigm_name="Algebraic Invariant / Prefix-Difference + Exchange-Proof Heap Greedy",
            core_mechanism=(
                "Exploit closed-form mathematical invariants, prefix/difference arrays, modular "
                "combinatorics, or a provably optimal greedy schedule maintained with a priority queue "
                "backed by an explicit exchange argument."
            ),
            invariants=(
                "Every greedy step is justified by a provable exchange-argument dominance condition.",
                "Exact modular arithmetic (Fermat inverse / precomputed factorials) with zero float drift.",
            ),
            anti_patterns=(
                "Heuristic greedy sorting without exchange proof failing adversarial counterexamples.",
            ),
            signature_tokens=("algebraic", "matroid", "exchange", "prefix", "modular", "combinatorics"),
        ),
    ),
    ProblemArchetype.STANDARD: (
        MechanismSeed(
            seed_id="std_direct_minimal",
            archetype=ProblemArchetype.STANDARD.value,
            paradigm_name="Direct Single-Pass Minimalism with Explicit Contract Guards",
            core_mechanism=(
                "Implement the exact specification directly using concise stdlib data structures, "
                "minimal indirection, explicit precondition checks, and clear invariant assertions "
                "around every boundary case."
            ),
            invariants=(
                "Zero unnecessary boilerplate or fragmented wrapper classes.",
                "Exact match on every public symbol, argument order, and return type.",
                "Clean handling of empty, singleton, duplicate, and boundary inputs.",
            ),
            anti_patterns=(
                "Over-engineering simple logic into deeply nested abstractions that hide edge-case bugs.",
            ),
            signature_tokens=("minimal", "direct", "singlepass", "contract", "boundary"),
        ),
        MechanismSeed(
            seed_id="std_functional_pipeline",
            archetype=ProblemArchetype.STANDARD.value,
            paradigm_name="Compositional Pure-Function Transformation Pipeline",
            core_mechanism=(
                "Decompose the computation into small, side-effect-free pure helper functions with "
                "explicit input/output contracts, composing them linearly so each transformation step "
                "is independently auditable and immune to aliasing bugs."
            ),
            invariants=(
                "No hidden mutation of caller-owned input collections.",
                "Deterministic output independent of hash randomization or external environment.",
            ),
            anti_patterns=(
                "Mutating inputs in-place unexpectedly or sharing mutable default arguments.",
            ),
            signature_tokens=("functional", "compositional", "immutable", "aliasing", "pipeline"),
        ),
        MechanismSeed(
            seed_id="std_indexed_precompute",
            archetype=ProblemArchetype.STANDARD.value,
            paradigm_name="Worst-Case-First Canonical Normalization & Precomputed Indexing",
            core_mechanism=(
                "Canonicalize inputs upfront and build O(1)/O(log N) lookup indices or prefix tables "
                "so both correctness corner cases and large worst-case inputs execute smoothly within "
                "strict time and memory envelopes."
            ),
            invariants=(
                "Avoids quadratic hidden loops on large inputs.",
                "Canonical normalization resolves formatting, ordering, and duplicate edge cases uniformly.",
            ),
            anti_patterns=(
                "Repeated linear scans (`x in list`) inside loops.",
            ),
            signature_tokens=("precompute", "canonicalize", "lookup", "indexing", "envelope"),
        ),
        MechanismSeed(
            seed_id="std_iterative_accumulator",
            archetype=ProblemArchetype.STANDARD.value,
            paradigm_name="Explicit Iterative State Accumulator",
            core_mechanism=(
                "Replace implicit recursion or complex control flow with an explicit iterative "
                "accumulator / worklist stack whose loop invariant is preserved after every iteration."
            ),
            invariants=(
                "Zero recursion-depth limit failures on deeply nested or long inputs.",
                "Explicit loop termination measure guarantees no infinite loops.",
            ),
            anti_patterns=(
                "Unbounded recursion or implicit global counters.",
            ),
            signature_tokens=("iterative", "worklist", "accumulator", "termination", "invariant"),
        ),
    ),
}


def build_orthogonal_mechanism_seeds(
    prompt: str,
    archetype: ProblemArchetype | str | None = None,
    n_seeds: int = 3,
) -> list[MechanismSeed]:
    """Return `n_seeds` structurally orthogonal mechanism seeds (0 LLM latency).

    Prompt-aware ordering promotes the highest-relevance bank paradigms first while
    enforcing Jaccard orthogonality across all returned seeds.
    """
    if n_seeds <= 0:
        return []
    arch = _normalize_archetype(archetype, prompt)
    bank = list(_SEED_BANK.get(arch, _SEED_BANK[ProblemArchetype.STANDARD]))
    prompt_toks = extract_structural_tokens(prompt or "")

    # Mild deterministic prompt-relevance boost while preserving bank order on ties
    scored = []
    for idx, seed in enumerate(bank):
        overlap = len(prompt_toks & seed.structural_tokens())
        scored.append((overlap, -idx, seed))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    ordered = [item[2] for item in scored]

    return select_orthogonal_seeds(
        ordered,
        n_seeds=n_seeds,
        max_jaccard=0.45,
        allow_relaxed_backfill=True,
    )


# ---------------------------------------------------------------------------
# 4. Async Multi-Family Parallel Hypothesis Generation & Deduplication
# ---------------------------------------------------------------------------


_FAMILY_PERSPECTIVES = (
    "first-principles mathematical / state-observer formulation",
    "adversarial worst-case / minimax safety & invariant-first formulation",
    "adaptive online-optimization / structural-decomposition formulation",
    "explicit finite-state / event-driven deterministic formulation",
)


def build_seed_hypothesis_prompt(
    prompt: str,
    archetype: ProblemArchetype | str,
    family_name: str,
    slot_idx: int,
) -> str:
    """Build a compact prompt asking one model family for a distinct algorithmic mechanism."""
    arch_str = archetype.value if isinstance(archetype, ProblemArchetype) else str(archetype)
    persp = _FAMILY_PERSPECTIVES[slot_idx % len(_FAMILY_PERSPECTIVES)]
    return (
        f"You are proposing Wave-1 architectural seed #{slot_idx + 1} (family={family_name}) "
        f"for a `{arch_str}` problem.\n"
        f"Perspective: {persp}.\n"
        "Propose ONE concrete, self-contained algorithmic mechanism that avoids common failure modes.\n"
        "Return ONLY valid JSON with keys:\n"
        '  {"paradigm_name": str, "core_mechanism": str, "invariants": [str, ...], "anti_patterns": [str, ...]}\n'
        "Keep each field crisp (1-2 sentences max, <= 4 invariants, <= 3 anti-patterns). Do NOT write full code.\n\n"
        f"<problem>\n{(prompt or '')[:4000]}\n</problem>"
    )


def _parse_llm_seed(raw_text: str, archetype: ProblemArchetype, family_name: str, slot_idx: int) -> MechanismSeed | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    # Strip markdown code fences if present
    fenced = re.findall(r"```(?:json)?\s*\n?(.*?)```", text, flags=re.S | re.I)
    candidates_txt = [max(fenced, key=len).strip()] if fenced else []
    candidates_txt.append(text)
    # Also try extracting outermost {...}
    brace_m = re.search(r"\{.*\}", text, flags=re.S)
    if brace_m:
        candidates_txt.append(brace_m.group(0))

    for blob in candidates_txt:
        try:
            obj = json.loads(blob)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("paradigm_name") or obj.get("paradigm") or obj.get("name") or "").strip()
        mech = str(obj.get("core_mechanism") or obj.get("mechanism") or obj.get("approach") or "").strip()
        if not name or not mech:
            continue
        raw_inv = obj.get("invariants") or []
        invs = tuple(str(x).strip() for x in raw_inv if str(x).strip())[:5] if isinstance(raw_inv, list) else ()
        raw_anti = obj.get("anti_patterns") or obj.get("pitfalls") or []
        antis = tuple(str(x).strip() for x in raw_anti if str(x).strip())[:4] if isinstance(raw_anti, list) else ()
        safe_fam = re.sub(r"[^a-z0-9_]+", "_", family_name.lower()).strip("_") or f"fam{slot_idx}"
        return MechanismSeed(
            seed_id=f"llm_{safe_fam}_{slot_idx}",
            archetype=archetype.value,
            paradigm_name=name[:120],
            core_mechanism=mech[:500],
            invariants=invs or ("Preserve exact public API and deterministic termination.",),
            anti_patterns=antis,
            source=f"llm:{family_name}",
        )

    # Graceful fallback for non-JSON structured text responses
    lines = [ln.strip(" -*\t") for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2:
        safe_fam = re.sub(r"[^a-z0-9_]+", "_", family_name.lower()).strip("_") or f"fam{slot_idx}"
        return MechanismSeed(
            seed_id=f"llm_{safe_fam}_{slot_idx}",
            archetype=archetype.value,
            paradigm_name=lines[0][:100],
            core_mechanism=" ".join(lines[1:4])[:450],
            invariants=("Preserve exact public API and deterministic termination.",),
            anti_patterns=(),
            source=f"llm:{family_name}",
        )
    return None


async def generate_multi_family_seeds(
    prompt: str,
    *,
    backend_callables: Mapping[str, Callable[[str], Awaitable[str]]]
    | Sequence[tuple[str, Callable[[str], Awaitable[str]]]]
    | None = None,
    archetype: ProblemArchetype | str | None = None,
    n_seeds: int = 3,
    max_jaccard: float = 0.45,
    timeout_s: float = 15.0,
    fallback_to_bank: bool = True,
) -> list[MechanismSeed]:
    """Query distinct backends in parallel for mechanism hypotheses and enforce Jaccard orthogonality.

    - Runs all backend calls concurrently with per-backend timeout protection.
    - Drops correlated/overlapping hypotheses whose structural token Jaccard similarity
      exceeds `max_jaccard`.
    - Backfills any remaining slots up to `n_seeds` from the deterministic orthogonal seed
      bank, ensuring every returned seed is orthogonal to the already selected ones.
    """
    if n_seeds <= 0:
        return []
    arch = _normalize_archetype(archetype, prompt)
    if not backend_callables:
        return build_orthogonal_mechanism_seeds(prompt, arch, n_seeds=n_seeds)

    items: list[tuple[str, Callable[[str], Awaitable[str]]]] = (
        list(backend_callables.items())
        if isinstance(backend_callables, Mapping)
        else list(backend_callables)
    )

    async def _query_one(idx: int, fam: str, fn: Callable[[str], Awaitable[str]]) -> MechanismSeed | None:
        seed_prompt = build_seed_hypothesis_prompt(prompt, arch, fam, idx)
        try:
            raw = await asyncio.wait_for(fn(seed_prompt), timeout=timeout_s)
        except Exception:
            return None
        return _parse_llm_seed(raw, arch, fam, idx)

    raw_results = await asyncio.gather(
        *(_query_one(i, fam, fn) for i, (fam, fn) in enumerate(items)),
        return_exceptions=True,
    )
    llm_seeds = [r for r in raw_results if isinstance(r, MechanismSeed)]

    # Deduplicate LLM hypotheses via strict Jaccard orthogonality
    selected = select_orthogonal_seeds(
        llm_seeds,
        n_seeds=n_seeds,
        max_jaccard=max_jaccard,
        allow_relaxed_backfill=False,
    )

    # Backfill missing slots from deterministic bank while maintaining orthogonality
    if fallback_to_bank and len(selected) < n_seeds:
        bank_seeds = build_orthogonal_mechanism_seeds(prompt, arch, n_seeds=max(n_seeds, 4))
        sel_toks = [s.structural_tokens() for s in selected]
        for cand in bank_seeds:
            if len(selected) >= n_seeds:
                break
            c_toks = cand.structural_tokens()
            if all(jaccard_similarity(c_toks, st) <= max_jaccard for st in sel_toks):
                selected.append(cand)
                sel_toks.append(c_toks)
        # If still short (extremely dense overlap), backfill least-similar bank seeds
        if len(selected) < n_seeds:
            used_ids = {s.seed_id for s in selected}
            rem = [c for c in bank_seeds if c.seed_id not in used_ids]
            rem.sort(
                key=lambda c: max(
                    (jaccard_similarity(c.structural_tokens(), st) for st in sel_toks),
                    default=0.0,
                )
            )
            for cand in rem:
                if len(selected) >= n_seeds:
                    break
                selected.append(cand)

    return selected[:n_seeds]


# ---------------------------------------------------------------------------
# 5. Wave-1 Solver Prompt Injection (Preserves Output-Format Directives)
# ---------------------------------------------------------------------------


_OUTPUT_DIRECTIVE_RE = re.compile(
    r"(?im)^[^\n]*(?:output\s+only|deliver\s+only|output\s+code\s+only|return\s+only\s+(?:the\s+)?(?:final\s+)?(?:valid\s+)?(?:python|javascript|code|source))[^\n]*$"
)


def format_seed_block(seed: MechanismSeed) -> str:
    lines = [
        f"<mechanism_seed id=\"{seed.seed_id}\" archetype=\"{seed.archetype}\" source=\"{seed.source}\">",
        f"Assigned Paradigm: {seed.paradigm_name}",
        f"Core Mechanism: {seed.core_mechanism}",
    ]
    if seed.invariants:
        lines.append("Non-Negotiable Invariants:")
        for inv in seed.invariants:
            lines.append(f"  - {inv}")
    if seed.anti_patterns:
        lines.append("Anti-Patterns to Avoid:")
        for anti in seed.anti_patterns:
            lines.append(f"  - {anti}")
    lines.append(
        "Follow this algorithmic mechanism cleanly while honoring the exact public API, "
        "all specification constraints, and the required output format."
    )
    lines.append("</mechanism_seed>")
    return "\n".join(lines)


def inject_seed_into_solver_prompt(base_prompt: str, seed: MechanismSeed | None) -> str:
    """Inject an orthogonal `MechanismSeed` into a Wave-1 solver prompt cleanly.

    Preserves trailing output-format directives (e.g. `Output ONLY the final executable code.`,
    `Deliver only the final source.`) at the very end of the prompt so recency bias keeps
    code extraction 100% intact.
    """
    if seed is None:
        return base_prompt
    block = format_seed_block(seed)
    base = (base_prompt or "").strip()
    if not base:
        return block

    # Find the last trailing output-format directive line, if present near the end
    matches = list(_OUTPUT_DIRECTIVE_RE.finditer(base))
    if matches:
        last_m = matches[-1]
        # Only split before it if it sits in the final ~300 chars (avoid matching mid-spec prose)
        if len(base) - last_m.end() <= 300:
            before = base[: last_m.start()].rstrip()
            after = base[last_m.start() :].lstrip()
            if before:
                return f"{before}\n\n{block}\n\n{after}"
            return f"{block}\n\n{after}"

    return f"{base}\n\n{block}"


def assign_seeds_to_lanes(
    n_lanes: int,
    seeds: Sequence[MechanismSeed],
) -> list[MechanismSeed]:
    """Round-robin assign orthogonal seeds across `n_lanes` Wave-1 solver lanes."""
    if n_lanes <= 0 or not seeds:
        return []
    return [seeds[i % len(seeds)] for i in range(n_lanes)]
