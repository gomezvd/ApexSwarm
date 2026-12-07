#!/usr/bin/env python3
"""Train and benchmark PHOTON-JEV (Hierarchical MLX Encoder Router & Death-Spiral Detector).

Builds a strictly zero-leakage stratified train/val/test dataset (~2,400 samples) combining:
  - Real ApexSwarm tasks from `scripts/llm_eval_catalog_v3.py` and `scripts/llm_eval_catalog.py`
  - Real repo Python/HTML/JS source snippets as multi-turn coding harness context (disjoint files/split)
  - Bilingual (EN + ES) short, medium, and long (1K-8K token) prompts & multi-turn agentic traces
  - All 5 death-spiral failure modes (web_thrash, swarm_poll_loop, edit_test_spiral,
    read_only_spin, late_onset_spiral) AND hard non-spiral negatives (recovered single error,
    healthy multi-source research, healthy swarm progress, prose mentioning error keywords)

Trains `PHOTONJevEncoder` on Apple Silicon MLX GPU, fits post-hoc validation temperature
calibration, saves `output/photon_jev/{model.safetensors,config.json,tokenizer.json,train_log.json}`,
and runs a full real benchmark (`output/photon_jev/bench_results.json`) comparing PHOTON-JEV vs
a parameter-matched Flat Transformer encoder baseline AND live `tb:18923` (`qwen35-9b` 1-tok HTTP).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from inkling_lab.photon_jev import (  # noqa: E402
    FlatTransformerJevBaseline,
    INTENT_LABELS,
    PAD_ID,
    PHOTONJevEncoder,
    PhotonJevClassifier,
    PhotonJevConfig,
    PhotonJevTokenizer,
    ROUTE_LABELS,
    format_messages_for_photon,
)

ROUTE_TO_ID = {lbl: i for i, lbl in enumerate(ROUTE_LABELS)}
INTENT_TO_ID = {lbl: i for i, lbl in enumerate(INTENT_LABELS)}


@dataclass
class Sample:
    sample_id: str
    split: str
    group_id: str
    archetype: str
    messages: list[dict[str, Any]]
    body: dict[str, Any]
    text: str
    route: str
    intent: str
    death_spiral: int
    hard_negative: bool = False


def _split_pool(items: list[Any], split: str) -> list[Any]:
    """Deterministically partition a pool into strictly disjoint train (~70%), val (~15%), test (~15%)."""
    n = len(items)
    if n < 3:
        raise ValueError(f"Pool too small ({n}) for 3-way disjoint split")
    n_val = max(1, round(n * 0.16))
    n_test = max(1, round(n * 0.16))
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = max(1, n - 2)
        n_val = 1
        n_test = max(1, n - n_train - n_val)
    if split == "train":
        return list(items[:n_train])
    if split == "val":
        return list(items[n_train : n_train + n_val])
    if split == "test":
        return list(items[n_train + n_val :])
    raise ValueError(f"Unknown split: {split}")


def _load_repo_code_snippets() -> dict[str, list[tuple[str, str]]]:
    """Load real source files from ApexSwarm partitioned strictly by filename into train/val/test."""
    candidates: list[Path] = []
    for sub in ("inkling_lab", "scripts"):
        d = REPO_ROOT / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.py")):
            if p.name.startswith("train_photon_jev"):
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if 400 <= len(txt) <= 180_000:
                candidates.append(p)
    # Deterministic shuffle by sha256 of relative path so split is balanced across modules
    candidates.sort(key=lambda p: hashlib.sha256(str(p.relative_to(REPO_ROOT)).encode()).hexdigest())
    by_split: dict[str, list[tuple[str, str]]] = {}
    for sp in ("train", "val", "test"):
        chosen = _split_pool(candidates, sp)
        rows: list[tuple[str, str]] = []
        for p in chosen:
            rel = str(p.relative_to(REPO_ROOT))
            rows.append((rel, p.read_text(encoding="utf-8", errors="ignore")))
        by_split[sp] = rows
    return by_split


def _load_real_eval_catalog_tasks() -> dict[str, list[dict[str, Any]]]:
    """Load real ApexSwarm v2 & v3 eval tasks partitioned strictly by task_id across train/val/test."""
    all_tasks: list[dict[str, Any]] = []
    seen_prompt_hashes: set[str] = set()
    for mod_name, tag in (("llm_eval_catalog_v3", "v3"), ("llm_eval_catalog", "v2")):
        try:
            mod = __import__(mod_name)
            tasks = mod.build_tasks() if hasattr(mod, "build_tasks") else []
        except Exception:
            tasks = []
        for t in tasks:
            tid = f"{tag}:{getattr(t, 'task_id', '')}"
            pillar = str(getattr(t, "pillar", "algo") or "algo").lower()
            sys_p = str(getattr(t, "system_prompt", "") or "").strip()
            usr_p = str(getattr(t, "user_prompt", "") or "").strip()
            if not usr_p:
                continue
            ph = hashlib.sha256(usr_p.encode("utf-8")).hexdigest()
            if ph in seen_prompt_hashes:
                continue
            seen_prompt_hashes.add(ph)
            # All v3 tasks are frontier extreme -> strong_direct.
            # Standard v2 debug/single-file tasks map to hybrid_cascade; v2 extreme logic/algo/math -> strong_direct.
            if tag == "v2" and pillar in ("debug", "swe") and getattr(t, "task_id", "").startswith(("B1", "B2", "S1", "S2")):
                route = "hybrid_cascade"
            else:
                route = "strong_direct"
            all_tasks.append({
                "task_id": tid,
                "pillar": pillar,
                "system_prompt": sys_p,
                "user_prompt": usr_p,
                "route": route,
                "intent": "code_hard",
            })
    all_tasks.sort(key=lambda r: hashlib.sha256(r["task_id"].encode()).hexdigest())
    return {sp: _split_pool(all_tasks, sp) for sp in ("train", "val", "test")}


def _slice_code(src: str, rng: random.Random, min_chars: int = 900, max_chars: int = 3800) -> str:
    if len(src) <= max_chars:
        return src
    span = rng.randint(min_chars, min(max_chars, len(src)))
    start = rng.randint(0, max(0, len(src) - span))
    return src[start : start + span]


def _make_tool_defs(names: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": nm,
                "description": f"Execute {nm}",
                "parameters": {"type": "object", "properties": {"input": {"type": "string"}}},
            },
        }
        for nm in names
    ]


# ---------------------------------------------------------------------------
# Disjoint Domain / Topic / Scenario Pools (strictly partitioned per split!)
# ---------------------------------------------------------------------------

_FAST_GENERAL_TOPICS = [
    ("greeting_en_1", "Hey, how are you doing today?"),
    ("greeting_es_1", "Hola, buenos dias! Que tal todo?"),
    ("greeting_en_2", "Hi there, quick sanity check - are you online?"),
    ("greeting_es_2", "Buenas tardes, puedes confirmarme si me escuchas bien?"),
    ("bash_port", "Give me a bash one-liner to find which process is listening on port 8080 on macOS."),
    ("bash_disk", "Cual es el comando en zsh para ver los 10 directorios que mas espacio ocupan?"),
    ("git_amend", "How do I change the message of my most recent local git commit without changing files?"),
    ("git_stash", "Comando rapido de git para listar todos los stashes con fecha."),
    ("docker_ps", "One-line docker command to remove all stopped containers and dangling images."),
    ("curl_hdr", "Give me a curl command that prints only HTTP response headers for https://example.org."),
    ("fact_http", "What is the difference between HTTP 401 Unauthorized and 403 Forbidden in two sentences?"),
    ("fact_tcp", "Explica en 3 lineas la diferencia entre TCP y UDP."),
    ("fact_dns", "What does an AAAA DNS record store? Keep it brief."),
    ("fact_chmod", "What does chmod 600 mean in Unix permissions?"),
    ("fact_json", "Extract the email and country fields from this JSON: {\"user\":{\"email\":\"ana@example.com\",\"country\":\"ES\",\"active\":true}}."),
    ("fact_yaml", "Convert this 3-line JSON to YAML: {\"host\":\"localhost\",\"port\":5432,\"ssl\":false}."),
    ("translate_es", "Traduce al ingles de forma natural: 'El despliegue se ha completado sin incidencias.'"),
    ("translate_en", "Translate to Spanish: 'Please merge the pull request once the CI checks turn green.'"),
    ("title_chat", "Generate a concise 4-word title for a conversation about configuring PostgreSQL connection pooling."),
    ("title_pr", "Suggest a short conventional-commit title for adding retry backoff to an HTTP client."),
    ("email_short", "Write a polite 3-sentence reply confirming tomorrow's 10:00 AM architecture sync."),
    ("sql_quick", "Quick SQL query: count distinct user_id rows in events where created_at >= CURRENT_DATE."),
    ("regex_quick", "Write a simple regex matching ISO dates YYYY-MM-DD."),
    ("jq_quick", "How do I filter items with status == 'ok' using jq?"),
    ("tar_quick", "Exact tar command to extract archive.tar.gz into ./out."),
    ("ssh_quick", "How do I generate an ed25519 SSH key pair with ssh-keygen?"),
    ("cron_quick", "What schedule does the cron expression '*/15 9-17 * * 1-5' represent?"),
    ("env_quick", "How do I export an environment variable only for a single shell command in zsh?"),
    ("python_venv", "How do I activate a Python virtual environment at ./.venv on macOS?"),
    ("log_sum_short", "Summarize these 3 log lines in one sentence: [INFO] boot ok | [INFO] db connected 14ms | [INFO] listening :8080"),
]

_FAST_HELPER_TOPICS = [
    ("helper_chunk", "Write a tiny Python function chunk_list(seq, size) returning chunks of length size (<=10 lines)."),
    ("helper_flatten", "Implement a 5-line Python helper flatten_once(lists) to flatten one level of nested lists."),
    ("helper_snake", "Write a small helper camel_to_snake(name: str) -> str in Python."),
    ("helper_clamp", "Write a 3-line clamp(val, lo, hi) function in TypeScript with types."),
    ("helper_dedup", "Write a concise Python function dedup_preserve_order(items) keeping first occurrence."),
    ("helper_invert", "Tiny Python helper to invert a dict mapping unique values to keys."),
    ("helper_slug", "Write a 6-line slugify(text: str) -> str function in Python."),
    ("helper_bytes", "Small Python function format_bytes(n: int) -> str for KB/MB/GB."),
    ("helper_safeget", "Write a 6-line nested dict lookup safe_get(d, keys, default=None) in Python."),
    ("helper_retry_hdr", "Tiny JS helper parseContentType(header) returning the lowercase mime type without charset."),
    ("helper_merge", "Write a 4-line Python helper merging two dicts while summing shared integer keys."),
    ("helper_pad", "Write a 5-line function left_pad(s: str, width: int, fill: str = '0') -> str."),
    ("helper_is_pal", "Tiny Python one-liner function checking if an alphanumeric string is a palindrome ignoring case."),
    ("helper_partition", "Write a 6-line partition(pred, iterable) returning (trues, falses) in Python."),
    ("helper_envbool", "Write a small env_bool(name: str, default: bool = False) -> bool helper in Python."),
    ("helper_trunc", "Write a 5-line truncate_ellipsis(text: str, limit: int) -> str helper."),
    ("helper_window", "Write a tiny sliding_pairs(seq) generator yielding consecutive (a, b) tuples."),
    ("helper_strip_ansi", "Write a 5-line Python helper to strip ANSI escape sequences from terminal output."),
]

_HYBRID_CODE_TOPICS = [
    ("hyb_lru_ttl", "Implement a thread-safe Python LRUTTLCache(maxsize, ttl_seconds, clock=time.monotonic) supporting get, set, delete, purge_expired, and stats (hits/misses/evictions). Include unit tests."),
    ("hyb_interval_set", "Implement a Python IntervalSet supporting add(start, end), remove(start, end), contains(x), overlap(start, end), and merged_intervals() in O(log n) or clean sorted order with unit tests."),
    ("hyb_cron_parser", "Build a self-contained Python 5-field cron expression parser supporting ranges, steps, lists, and next_run(dt) computation with deterministic unit tests."),
    ("hyb_rate_limiter", "Implement a token-bucket + sliding-window RateLimiter class in Python with injectable clock, burst capacity, retry_after_seconds(), and concurrency-safe update tests."),
    ("hyb_trie_auto", "Implement a weighted prefix Trie in Python supporting insert(word, weight), delete(word), top_k_prefix(prefix, k), and wildcard_match(pattern)."),
    ("hyb_csv_rfc", "Implement a strict RFC-4180 CSV parser and serializer in Python handling embedded quotes, CRLF inside quoted fields, malformed unclosed quotes, and custom delimiters."),
    ("hyb_semver", "Write a SemVer 2.0 version parser and range evaluator in Python supporting ^, ~, >=, <, prerelease precedence, and || OR clauses with tests."),
    ("hyb_topo_dag", "Implement Kahn's topological sort + cycle witness extractor + earliest completion time calculation for a weighted task DAG in Python."),
    ("hyb_json_schema", "Build a lightweight JSON Schema subset validator in Python supporting type, required, properties, items, minLength, minimum, maximum, enum, and structured error paths."),
    ("hyb_circuit_brk", "Implement a deterministic CircuitBreaker(failure_threshold, recovery_timeout, half_open_max_calls, clock) state machine in Python with unit tests."),
    ("hyb_cons_hash", "Implement a consistent hashing ring with virtual nodes in Python supporting add_node, remove_node, get_node(key), get_replicas(key, r), and balance distribution stats."),
    ("hyb_bloom", "Implement a scalable BloomFilter in Python with configurable capacity and false-positive rate using double hashing (blake2b), add, __contains__, and union."),
    ("hyb_ini_parser", "Implement an INI/TOML-lite config parser in Python supporting sections, inline comments, typed values (int, float, bool, list), and line-numbered syntax errors."),
    ("hyb_diff_myers", "Implement a clean line-based unified diff generator in Python using LCS/Myers shortest edit script and verify patch round-trip."),
    ("hyb_expr_eval", "Build a safe arithmetic & boolean expression evaluator in Python (recursive descent parser, no eval()) supporting +, -, *, /, **, parentheses, and variables."),
    ("hyb_heap_sched", "Implement an IndexedMinHeap priority queue in Python supporting push, pop, decrease_key, remove_by_id, and peek in O(log n)."),
    ("hyb_ring_buf", "Implement a fixed-capacity generic RingBuffer in TypeScript/Node.js with overwrite vs strict modes, drain(), peek(), and Jest-style assertion tests."),
    ("hyb_url_router", "Implement an HTTP radix/path router in Python supporting static segments, :param captures, *wildcard suffixes, method dispatch, and priority ordering."),
    ("hyb_bencode", "Implement a complete Bencode encoder/decoder in Python handling nested dicts, lists, integers, byte strings, and strict malformed-input rejection."),
    ("hyb_huffman", "Implement canonical Huffman compression and decompression in Python with bit-packing, serialization header, and round-trip assertions."),
    ("hyb_disjoint_set", "Implement a rollback-capable Union-Find (Disjoint Set Union) in Python supporting union, connected, component_size, snapshot, and rollback."),
    ("hyb_log_parser", "Implement a streaming Apache/Nginx combined-log parser in Python computing p50/p95/p99 latency per endpoint, 5xx error rate, and top IPs."),
    ("hyb_template_eng", "Write a minimal safe mustache-style template engine in Python supporting {{var}}, {{#if}}, {{#each}}, HTML escaping, and missing-key diagnostics."),
    ("hyb_bugfix_bisect", "Fix a subtle off-by-one bug in binary search over a rotated sorted array with duplicate elements and prove all boundary cases with unit tests."),
]

_HYBRID_GENERAL_TOPICS = [
    ("hyb_fin_cagr", "Compute exact CAGR, NPV at 8.5% discount rate, and payback period for cash flows [-250000, 68000, 84000, 95000, 112000]. Return exact numbers rounded to 4 decimals."),
    ("hyb_stat_bayes", "A diagnostic test has 97.5% sensitivity and 94% specificity on a disease with 1.8% prevalence. Calculate exact posterior probability after two independent positive tests."),
    ("hyb_sql_cohort", "Write a PostgreSQL query with CTEs computing monthly user retention cohorts (month 0 to month 6) and percentage retained from signup_events and activity_logs."),
    ("hyb_stat_ab", "Given variant A (412 conversions / 5200 visits) and variant B (478 conversions / 5180 visits), compute z-score, two-sided p-value, and 95% confidence interval for lift."),
    ("hyb_prob_markov", "Compute the exact stationary distribution and expected hitting time from state 0 to state 3 for the 4-state Markov chain with transition matrix P = [[0.5,0.5,0,0],[0.2,0.3,0.5,0],[0,0.4,0.4,0.2],[0,0,0,1]]."),
    ("hyb_sql_window", "Write a SQL query using window functions to compute a 7-day rolling revenue average, week-over-week delta, and rank per region excluding cancelled orders."),
    ("hyb_fin_amort", "Calculate the monthly payment, total interest paid, and remaining principal after month 36 for a $420,000 fixed-rate mortgage at 5.75% APR over 30 years."),
    ("hyb_json_norm", "Transform a nested order payload with line discounts, tax tiers, and multi-currency conversion rates into a strict canonical accounting JSON schema."),
    ("hyb_comb_exact", "How many 8-character passwords from {A-Z, 0-9} contain at least two digits and no two adjacent identical characters? Give the exact integer."),
    ("hyb_es_van_tir", "Calcula con precision el VAN (tasa 7%) y la TIR aproximada de un proyecto con inversion inicial -120000 EUR y flujos anuales [35000, 42000, 48000, 51000]."),
    ("hyb_es_prob", "En una fabrica tres lineas producen 40%, 35% y 25% de los chips con tasas de defecto 1.2%, 2.0% y 3.5%. Calcula la probabilidad exacta de que un chip defectuoso venga de la linea 3."),
    ("hyb_queue_mm1", "For an M/M/1 queue with arrival rate lambda=18 req/s and service rate mu=24 req/s, compute exact utilization rho, mean queue length Lq, and mean response time W."),
]

_STRONG_CODE_TRAPS = [
    ("trap_div_2n", "Prove whether 2^n + 1 is divisible by n^2 for infinitely many positive integers n, or characterize all solutions rigorously."),
    ("trap_nim_misere", "Prove the exact winning condition for misere Nim with arbitrary pile sizes and verify where the normal-play xor invariant fails."),
    ("trap_closure_vm", "Design and implement a lexically scoped functional language interpreter with first-class closures, mutual recursion, tail-call optimization, and algebraic pattern matching."),
    ("trap_raft_split", "Analyze a subtle Raft log commitment bug when a newly elected leader commits an entry from a previous term directly by counting replicas (Figure 8). Provide a concrete 5-node counterexample trace and formal invariant fix."),
    ("trap_lockfree_aba", "Prove how the ABA problem corrupts a lock-free Treiber stack under concurrent pop/push, then design a hazard-pointer or tagged-epoch solution with memory-ordering proof."),
    ("trap_mvcc_skew", "Construct a minimal write-skew anomaly under PostgreSQL Snapshot Isolation, explain why SI passes 2-key invariants yet violates serializability, and implement SSI predicate lock detection."),
    ("trap_float_sum", "Why does naive pairwise float64 summation lose O(log n) vs Kahan vs Shewchuk exact adaptive summation on ill-conditioned alternating series? Prove error bounds and implement Shewchuk expansion arithmetic."),
    ("trap_poly_roots", "Let P(x) be a monic integer polynomial of degree d with P(0) and P(1) both odd. Prove P has no integer roots and determine whether P can be reducible over Q."),
    ("trap_graph_bridge", "Design an O((V+E) log V) online dynamic bridge-finding structure supporting edge insertions and reporting the exact count of cut-edges after each update."),
    ("trap_tarjan_2sat", "Prove correctness of implication-graph condensation for 2-SAT, construct a linear-time solver that also outputs an unsatisfiable core cycle when UNSAT."),
    ("trap_crdt_rga", "Formalize the RGA (Replicated Growable Array) sequence CRDT, prove strong eventual consistency under arbitrary message reordering, and handle concurrent tombstones cleanly."),
    ("trap_type_hm", "Implement Hindley-Milner Algorithm W type inference with let-polymorphism, occurs check, generalized type schemes, and clear unification error diagnostics."),
    ("trap_regex_deriv", "Implement Brzozowski derivatives for extended regular expressions including intersection and complement, with canonicalization to guarantee finite DFA state space."),
    ("trap_sat_cdcl", "Implement a CDCL SAT solver in Python with two-watched literals, 1-UIP conflict clause learning, non-chronological backtracking, and VSIDS branching."),
    ("trap_compiler_ssa", "Implement Cytron et al. SSA construction: Lengauer-Tarjan dominator tree, dominance frontiers, minimal phi-function placement, and variable renaming."),
    ("trap_es_olimp", "Demuestra rigurosamente si existen infinitos enteros positivos n tales que n^2 + 1 divide a n! + 1, justificando cada paso de teoria de numeros."),
    ("trap_es_logic", "Ocho agentes (caballeros, escuderos, alternadores y mentirosos condicionales) emiten 14 afirmaciones acopladas sobre la paridad de cada grupo. Deduce la asignacion unica y prueba unicidad."),
    ("trap_seg_beats", "Implement Segment Tree Beats supporting range chmin(l, r, v), range add(l, r, x), and range sum queries in amortized O((N+Q) log^2 N) with proof of potential function."),
    ("trap_suffix_auto", "Implement a Suffix Automaton supporting online character appends, distinct substring count, k-th lexicographical substring, and longest common substring of k strings."),
    ("trap_bplus_wal", "Design and implement an on-disk B+Tree with ARIES-style write-ahead logging, physiological redo/undo records, and crash-recovery replay verification."),
]

_STRONG_GENERAL_TOPICS = [
    ("arch_multi_region", "Design a multi-region active-active payment ledger architecture across 3 continents balancing RPO=0, sub-120ms p99 write latency, regulatory data residency, and split-brain mitigation. Include quantitative latency/cost trade-off tables."),
    ("arch_llm_serving", "Disena la arquitectura de inferencia multi-tenant para modelos MoE cuantizados en clusters heterogeneos (prefill/decode disaggregation, KV-cache offloading, speculative verification y SLO p99 TTFT)."),
    ("arch_zero_trust", "Author a comprehensive zero-trust security threat model for a multi-tenant AI coding agent sandbox executing untrusted code, covering kernel isolation, egress filtering, secret brokering, and supply-chain attacks."),
    ("arch_event_mesh", "Compare Kafka, NATS JetStream, and Pulsar for a 2M msg/s financial telemetry pipeline with exactly-once semantics, schema evolution, tiered storage, and disaster recovery trade-offs."),
    ("arch_k8s_mig", "Draft an executive migration strategy transitioning a monolithic banking core to modular domain services without downtime, detailing strangler-fig routing, dual-write reconciliation, and rollback gates."),
    ("arch_obs_stack", "Design a high-cardinality observability platform handling 50 TB/day of traces, metrics, and structured logs with tail-based sampling, cost controls, and SLO burn-rate alerting."),
    ("arch_es_datos", "Redacta un informe tecnico comparativo sobre arquitecturas Lakehouse (Iceberg vs Delta vs Hudi) para analitica en tiempo real con gobernanza estricta y control de costes en la nube."),
    ("arch_edge_sync", "Architect an offline-first local-first collaborative sync engine for mobile and desktop clients handling conflict resolution, partial replication, encrypted blobs, and bandwidth throttling."),
    ("arch_gpu_sched", "Design a gang-scheduling and elastic checkpointing controller for mixed training and interactive inference workloads on shared GPU clusters minimizing fragmentation and preemption waste."),
    ("arch_privacy_ml", "Analyze formal differential privacy (epsilon, delta) accounting, federated secure aggregation, and membership inference defenses for enterprise telemetry models."),
    ("arch_es_resiliencia", "Disena una estrategia completa de ingenieria del caos y resiliencia activa-activa para una plataforma SaaS critica con objetivos de disponibilidad del 99.995%."),
    ("arch_compiler_ir", "Compare MLIR multi-level dialect lowering against LLVM IR for heterogeneous NPU/GPU tensor compilers, detailing memory hierarchy tiling, fusion legality, and schedule search."),
]

_WEB_APP_TOPICS = [
    ("web_orbital", "Build a self-contained single-file HTML5 interactive 2D Orbital Gravity Simulator with <canvas>, Play/Pause, preset selector (Inner Solar System, Chaotic Binary, Ring), time-scale slider, trail toggle, click-to-spawn planets, and live FPS/energy HUD."),
    ("web_fluid", "Create a single-file interactive HTML5 Canvas Navier-Stokes Eulerian fluid & smoke simulator with mouse velocity injection, vorticity confinement slider, dye palette selector, and obstacle brush."),
    ("web_synth", "Build a standalone HTML5 Web Audio API polyphonic subtractive synthesizer webpage with interactive piano keyboard, dual oscillators, ADSR envelope knobs, resonant filter, real-time oscilloscope canvas, and step sequencer."),
    ("web_3d_island", "Crea una aplicacion HTML5 interactiva en 3D con Three.js de una isla mediterranea con agua animada, faro rotatorio, ciclo dia/noche, controles de camara orbital y panel HUD de clima."),
    ("web_raytracer", "Build an interactive WebGL/HTML5 real-time raymarching SDF scene editor with live camera orbit, lighting sliders, material presets, and frame-time telemetry overlay."),
    ("web_kanban", "Create a responsive standalone HTML/CSS/JS Kanban project board app with drag-and-drop cards, priority filters, inline editing, dark/light theme toggle, and localStorage persistence."),
    ("web_chess", "Build a complete self-contained HTML5 browser chess game with legal move highlighting, castling, en passant, promotion modal, move history PGN list, undo, and a minimax alpha-beta AI opponent."),
    ("web_pathfind", "Create an interactive HTML5 Grid Pathfinding Visualizer comparing A*, Dijkstra, BFS, and Jump Point Search with drawable walls, weighted terrain, maze generator, and step-by-step animation controls."),
    ("web_fractal", "Construye una app web interactiva en un solo HTML para explorar conjuntos de Mandelbrot y Julia con zoom suave por raton, paletas de color procedimentales, control de iteraciones y exportacion PNG."),
    ("web_circuit", "Build an interactive HTML5 digital logic gate simulator webpage where users place AND/OR/XOR/NOT/FLIP-FLOP nodes, wire connections, toggle clock pulses, and inspect truth tables live."),
    ("web_solar_3d", "Create an interactive Three.js 3D heliocentric solar system viewer with Keplerian orbits, planet inspection drawer, speed multiplier, ecliptic grid toggle, and realistic starfield."),
    ("web_calc_graph", "Build a Desmos-inspired interactive HTML5 graphing calculator app supporting multiple f(x) equations, pinch/scroll zoom, derivative overlay, root finder markers, and parameter sliders."),
    ("web_life_gpu", "Create a high-FPS HTML5 Canvas Conway's Game of Life & Lenia cellular automata lab with pattern stamp presets (Gosper glider gun, pulsar), rule editor, zoom/pan, and population sparkline."),
    ("web_es_tienda", "Hazme una landing page web interactiva completa en HTML5/CSS/JS para una cafeteria de especialidad con menu filtrable, carrito interactivo, calculadora de molienda y reservas."),
    ("web_pendulum", "Build an interactive HTML5 double-pendulum & phase-space chaos simulator comparing 3 slightly perturbed trajectories simultaneously with mass/length sliders and Poincaré plot."),
    ("web_music_drum", "Create an interactive HTML5 16-step TR-808 Web Audio drum machine with synthesized kick/snare/hihat/clap, swing slider, BPM control, mute/solo tracks, and preset rhythms."),
    ("web_sort_viz", "Build an interactive HTML5 sorting algorithms arena comparing Quicksort, Mergesort, Heapsort, and Timsort side by side with array-size controls, sound pitch mapping, and swap counters."),
    ("web_es_meteo", "Construye una aplicacion web interactiva HTML5 con mapa de viento animado en Canvas, selector de capas termicas, grafica horaria interactiva y modo oscuro."),
]

_SVG_TOPICS = [
    ("svg_pelican", "Create a detailed standalone SVG illustration (viewBox='0 0 800 600') of a pelican riding a vintage bicycle along a coastal boardwalk, using layered gradients, clean bezier paths, and crisp shadows."),
    ("svg_logo_apex", "Design a clean minimalist geometric SVG logo and icon badge for a distributed compute engine, using precision radial symmetry, sharp vector geometry, and dark-mode contrast."),
    ("svg_arch_diag", "Generate a publication-grade standalone technical SVG architecture diagram showing a hierarchical encoder-decoder pipeline with crisp arrow markers, color-coded boxes, and legible typography."),
    ("svg_es_buho", "Hazme un archivo SVG vectorial autocontenido de un buho mecanico estilo art deco con engranajes dorados, simetria exacta y degradados limpios."),
    ("svg_compass", "Create an intricate nautical compass rose in pure standalone SVG with 16 directional points, degree tick marks, layered metallic gradients, and serif cardinal labels."),
    ("svg_isometric", "Draw an isometric server rack and fiber-optic cluster diagram as a standalone `<svg>` graphic with subtle isometric grid lines, status LEDs, and clean layer grouping."),
    ("svg_badge_cert", "Design a sleek vector achievement badge in standalone SVG featuring a laurel wreath, faceted hexagonal shield, ribbon banner, and crisp metallic highlights."),
    ("svg_botanical", "Create a stylized mid-century modern botanical poster in standalone SVG depicting monstera and fern silhouettes with textured geometric color blocks."),
    ("svg_es_gato", "Disena un icono SVG vectorial minimalista de un gato astronauta dentro de un casco circular, optimizado con viewBox 0 0 256 256 y trazos limpios."),
    ("svg_neural_net", "Generate a clean standalone SVG visualization of a multi-scale transformer hierarchy illustrating chunk compression from 16 tokens to 4 chunks to 1 global latent."),
    ("svg_mountain", "Create a layered sunset alpine mountain landscape in pure SVG with atmospheric depth gradients, pine silhouettes, reflective lake ripples, and crisp geometric sun."),
    ("svg_rocket", "Design a retro-futuristic blueprint SVG illustration of an orbital rocket cross-section with callout lines, grid backdrop, and crisp monochrome linework."),
    ("svg_clock", "Create a precision Swiss railway clock face in standalone SVG with exact 60-minute tick angles, bold baton hands, and signature red lollipop second hand."),
    ("svg_es_escudo", "Crea un escudo vectorial SVG moderno para un club de robotica combinando un circuito impreso con una corona geometrica en azul cobalto y plata."),
    ("svg_circuit_icon", "Generate a set of 4 aligned vector icons inside one standalone SVG sprite sheet (CPU, Memory, Network, Shield) on a 64px grid with consistent 2px stroke weight."),
    ("svg_lighthouse", "Draw a dramatic coastal lighthouse at dusk in standalone SVG with volumetric light beam gradient, crashing stylized waves, and rocky cliff layers."),
]

_RESEARCH_TOPICS = [
    ("res_kv_cache", "Conduct an exhaustive deep research report comparing 2025-2026 KV-cache compression methods (PHOTON hierarchical latents, MLA, H2O, StreamingLLM, SnapKV, PyramidKV) with benchmark numbers, memory scaling formulas, and architectural trade-offs."),
    ("res_spec_dec", "Investiga a fondo el estado del arte en speculative decoding sin perdida (EAGLE-3, Medusa, DFlash, Sequoia, block-parallel drafters) y entrega un informe exhaustivo comparativo con tablas de aceptacion y velocidad."),
    ("res_quant_nvfp4", "Perform a comprehensive multi-source technical investigation of 4-bit quantization schemes (NVFP4, MXFP4, AWQ, GPTQ, MLX affine 4-bit, EXL3) comparing perplexity degradation, Apple Silicon bandwidth efficiency, and kernel support."),
    ("res_es_html_rep", "Haz una investigacion profunda sobre el mercado actual de chips de inferencia IA (Apple M5 Max, NVIDIA Blackwell, Groq, Cerebras, Tenstorrent) verificando benchmarks reales y entrega el informe formateado como pagina HTML."),
    ("res_agent_eval", "Deep research study analyzing failure modes of autonomous coding agents on SWE-bench Verified, LiveCodeBench, and multi-agent harness benchmarks, including loop pathologies and verification strategies."),
    ("res_wasm_sandbox", "Investigate and compare modern secure code-execution sandboxes (Firecracker microVMs, gVisor, Kata Containers, WebAssembly WASI, Apple Virtualization.framework) for running untrusted LLM-generated code."),
    ("res_moe_routing", "State-of-the-art literature survey on sparse Mixture-of-Experts routing stability, auxiliary-loss-free load balancing, shared experts, and fine-grained expert specialization across Qwen3, DeepSeek-V3, and Mixtral."),
    ("res_es_rumors", "Verifica las ultimas noticias, benchmarks publicados y rumores tecnicos sobre el rendimiento de memoria unificada en Apple Silicon para modelos locales >30B y contrasta fuentes primarias."),
    ("res_rag_longctx", "Exhaustive comparative research report on long-context transformers vs hybrid retrieval-augmented generation (RAG + reranking + graph memory) for 100K-1M token enterprise codebases."),
    ("res_rust_async", "Deep technical study comparing Rust async runtimes (Tokio, smol, monoio, glommio) under io_uring and high-concurrency network proxy workloads with published latency benchmarks."),
    ("res_formal_verif", "Investigate recent breakthroughs in neural theorem proving and automated formal verification (Lean 4, AlphaProof, DeepSeek-Prover, Dafny LLM synthesis) and deliver a structured HTML research brief."),
    ("res_es_energia", "Realiza una investigacion exhaustiva sobre eficiencia energetica (tokens por Julio) de inferencia local en portatiles vs centros de datos GPU en 2026, citando mediciones verificables."),
    ("res_browser_auto", "Compare modern headless browser automation and visual verification engines (Playwright, Chrome DevTools Protocol, Servo, WebDriver BiDi) for automated UI testing of generated web apps."),
    ("res_diff_llm", "State-of-the-art research review of discrete diffusion language models (MDLM, LLaDA, Mercury, DFlash) vs autoregressive transformers: parallel decoding speed, quality gaps, and hybrid speculative pipelines."),
    ("res_db_vector", "Deep comparative benchmark investigation of embedded vector & hybrid search engines (HNSWlib, LanceDB, Qdrant, pgvectorscale, DuckDB VSS) at 1M-50M vectors under strict RAM limits."),
    ("res_compiler_ai", "Exhaustive literature review on LLM-guided GPU kernel synthesis (Triton, Metal MSL, CUDA PTX) comparing evolutionary search, compiler feedback loops, and correctness verification."),
]

_SWARM_ORCH_TOPICS = [
    ("sw_4track_split", "Coordinate a 4-worker /swarm split across disjoint tracks: assign @parser to AST module, @runtime to VM execution, @bench to latency profiling, and @verifier to pytest regression checks. Define strict file ownership and done criteria."),
    ("sw_merge_conflict", "Orchestrate swarm workers @backend-api and @schema-mig whose branches both touched config definitions: inspect swarm_status, read board posts #12-#18, coordinate conflict-free merge order, and trigger @qa-verifier."),
    ("sw_stall_triage", "Check swarm_status and read_board across active workers @coder-1, @coder-2, and @tester; detect which worker is parked vs stalled, hand off the unblocked test fixture, and retire completed helpers cleanly."),
    ("sw_es_coord", "Coordina un /swarm de 3 agentes en paralelo para refactorizar el modulo de autenticacion, escribir pruebas de integracion y auditar seguridad sin colisiones de archivos, gestionando handoffs en el tablon."),
    ("sw_fanout_audit", "Launch a parallel sharded swarm fan-out auditing 12 microservices for SSRF and SQL injection risks, aggregate worker findings from the shared message board, deduplicate severity, and assign @fixer-1..3."),
    ("sw_pipeline_qa", "Manage a 3-stage swarm workflow: @architect posts the interface contract on the board, @impl-1 and @impl-2 build disjoint adapters in shared workspaces, then @verifier validates integration before killing helpers."),
    ("sw_quota_switch", "Worker @model-bench hit quota pressure while running long profiling. Inspect swarm_status, switch its model cleanly without killing its workspace, and rebalance pending benchmark shards to @bench-2."),
    ("sw_release_gate", "Orchestrate pre-release swarm verification: coordinate @unit-qa, @perf-bench, @docs-sync, and @packaging-mac on the shared board, gate final sign-off on 100% green pytest and zero dirty artifacts."),
    ("sw_es_sharding", "Divide la migracion de 18 endpoints REST en un /swarm con 4 workers especializados con ownership disjunto de rutas, monitoriza sus reportes [done] y consolida el resumen final."),
    ("sw_bug_triage", "Coordinate an investigation swarm: spawn @repro-hunter to isolate a flaky concurrency test while @profiler traces lock contention, synthesize both board reports, and assign @patch-author."),
    ("sw_bench_fleet", "Coordinate 4 parallel MLX benchmark tracks on the shared GPU host with strict per-worker RAM ceilings (< 8 GB each), disjoint output directories, and serialized SSH batching."),
    ("sw_clean_shutdown", "Review final [done] board messages #21-#28 from all 5 swarm workers, confirm every branch is landed and tested, kill finished workers cleanly, and synthesize the unified executive report."),
    ("sw_contract_sync", "Broadcast an @all interface contract update on the swarm message board after @api-core changed the response schema, verify @client-sdk and @e2e-tests adapt cleanly without duplicate work."),
    ("sw_es_monitor", "Actua como coordinador de /swarm: revisa el estado de los workers en el tablon, detecta dependencias circulares entre @frontend y @backend, y desbloquea la entrega con un contrato mock."),
    ("sw_fuzz_fleet", "Orchestrate parallel differential fuzzing across @fuzz-json, @fuzz-sql, and @fuzz-csv workers, collect minimal crashing reproducers from the board, and dispatch @triage-fixer."),
    ("sw_doc_verify", "Coordinate @code-auditor and @bench-auditor on the message board to cross-check every metric in the final report against raw JSON artifacts before publishing."),
]

_SPIRAL_ERROR_FAMILIES = [
    ("err_assert_cache", "AssertionError: expected cached value 42 after TTL refresh, got None (tests/test_cache.py:114)"),
    ("err_syntax_unclosed", "SyntaxError: '(' was never closed (src/parser.py, line 208)"),
    ("err_import_circ", "ImportError: cannot import name 'RouterState' from partially initialized module 'core.state'"),
    ("err_type_none", "TypeError: 'NoneType' object is not subscriptable at engine/scheduler.py:341"),
    ("err_key_missing", "KeyError: 'compressed_units' in metrics/aggregator.py:89"),
    ("err_patch_nomatch", "edit_file failed: Target substring not found in file (0 matches); check whitespace/indentation"),
    ("err_node_esm", "SyntaxError: Cannot use import statement outside a module (node --check web_app.js exited 1)"),
    ("err_shape_mismatch", "ValueError: Broadcast shapes (4, 16, 192) and (4, 64, 192) could not be matched"),
    ("err_index_oob", "IndexError: list index out of range in graph/tarjan.py:172"),
    ("err_attr_missing", "AttributeError: 'SessionPool' object has no attribute 'acquire_nowait'"),
    ("err_recursion", "RecursionError: maximum recursion depth exceeded while evaluating nested expression"),
    ("err_timeout_test", "FAILED tests/test_worker.py::test_shutdown - TimeoutError: worker did not exit within 5.0s"),
    ("err_json_decode", "json.decoder.JSONDecodeError: Expecting ',' delimiter: line 14 column 22 (char 418)"),
    ("err_zero_div", "ZeroDivisionError: float division by zero in metrics/calibration.py:63"),
    ("err_deadlock_lock", "RuntimeError: cannot release un-acquired lock in sync/barrier.py:95"),
    ("err_perm_denied", "PermissionError: [Errno 13] Permission denied: '/var/run/locked.sock'"),
    ("err_rust_borrow", "error[E0502]: cannot borrow `state` as mutable because it is also borrowed as immutable"),
    ("err_ts_compile", "TS2345: Argument of type 'string | undefined' is not assignable to parameter of type 'string'"),
]

_WEB_THRASH_TARGETS = [
    ("url_paywall_1", "https://journals.example.org/ml/2026/hierarchical-kv-compression", "HTTP 403 Forbidden: CloudFront WAF / paywall blocked automated fetch"),
    ("url_timeout_1", "https://benchmarks.example.net/api/v2/gpu-throughput?chip=m5", "TimeoutError: HTTPSConnectionPool read timed out after 10.0s"),
    ("url_404_1", "https://docs.example.io/releases/v4.8/quantization-matrix.html", "HTTP 404 Not Found: The requested documentation page does not exist"),
    ("url_429_1", "https://api.research-index.example/v1/papers?q=speculative+decoding", "HTTP 429 Too Many Requests: Rate limit exceeded; retry after 60s"),
    ("url_empty_1", "https://spa-portal.example.com/reports/2026-ai-chips", "200 OK (124 bytes): <noscript>Please enable JavaScript to view this page.</noscript>"),
    ("url_502_1", "https://mirror.arxiv-cache.example/pdf/2604.01928", "HTTP 502 Bad Gateway: upstream server unavailable"),
    ("url_403_2", "https://market-intel.example.co/enterprise-llm-pricing-2026", "HTTP 403 Forbidden: Access denied by bot protection policy"),
    ("url_timeout_2", "https://stats.hardware-lab.example/mlx-vs-cuda-fp4", "ConnectTimeoutError: Failed to establish connection after 15000ms"),
    ("url_404_2", "https://registry.bench-archive.example/suites/livecodebench-v6.json", "HTTP 404 Not Found: resource moved or deleted"),
    ("url_429_2", "https://search-gateway.example.org/query?topic=moe+routing+2026", "HTTP 429 Too Many Requests: quota exhausted for client IP"),
    ("url_empty_2", "https://analytics-hub.example.net/dashboard/inference-joules", "200 OK: empty body after redirect loop (302 -> 302 -> /login)"),
    ("url_503_1", "https://open-evals.example.dev/leaderboard/raw.csv", "HTTP 503 Service Temporarily Unavailable"),
    ("url_403_3", "https://papers.conference-portal.example/acl2026/proceedings", "HTTP 403 Forbidden: authentication token required"),
    ("url_ssl_1", "https://legacy-mirror.example.edu/benchmarks/diffusion-lm", "SSLError: certificate verify failed (unable to get local issuer certificate)"),
    ("url_404_3", "https://cdn.specs.example.io/drafts/wasi-preview3-sandbox.md", "HTTP 404 Not Found"),
    ("url_timeout_3", "https://telemetry.cloud-compare.example/gpu-cost-index", "ReadTimeout: remote peer closed connection without response"),
]

_HEALTHY_WEB_SOURCES = [
    ("ok_src_1", "https://specs.open-ml.example/kv-compression-survey", "Summary: Hierarchical latent compression reduces KV traffic by 16x-64x via chunk encoders while keeping perplexity within 0.08 on PG-19 and LongBench."),
    ("ok_src_2", "https://bench.silicon-lab.example/unified-memory-2026", "Measured bandwidth: 800 GB/s unified memory sustains 4-bit 35B MoE decode at 142 tok/s with 22W package power draw."),
    ("ok_src_3", "https://arxiv-open.example/abs/2603.11204", "Abstract: Block-parallel speculative drafters tied to frozen target lm_head achieve tau=4.2 accepted tokens per verify step with zero global KV cache."),
    ("ok_src_4", "https://docs.sandbox-eng.example/microvm-vs-wasi", "Benchmark table: Firecracker cold boot 115ms (12MB RSS), WASI component 2.4ms (4MB RSS), gVisor syscall overhead 1.8x on file-heavy tests."),
    ("ok_src_5", "https://blog.systems-perf.example/io-uring-rust-2026", "Latency comparison at 100k RPS: Tokio epoll p99=1.9ms, monoio io_uring p99=0.85ms under thread-per-core pinning."),
    ("ok_src_6", "https://papers.formal-ai.example/lean4-synthesis", "Results: Tree-search guided by compiler tactics reaches 68.4% pass@32 on miniF2F-test with 100% machine-checked proof soundness."),
    ("ok_src_7", "https://engineering.vector-db.example/hnsw-ram-2026", "At 10M 768d vectors with product quantization + diskann hybrid index, recall@10 reaches 0.964 using 3.1 GB RAM and 4.2ms p50 query latency."),
    ("ok_src_8", "https://notes.gpu-kernels.example/metal-flash-sdpa", "Metal FlashAttention kernel achieves optimal register tiling at head_dim=64 and 128 in bfloat16, avoiding O(T^2) score materialization."),
    ("ok_src_9", "https://reports.moe-scale.example/loss-free-balancing", "Auxiliary-loss-free bias updates balance token load across 64 routed experts within 1.4% variance without hurting cross-entropy."),
    ("ok_src_10", "https://handbook.testing-ai.example/codet-dual-execution", "Dual-execution consensus filtering boosts pass@1 by +11.2 points by clustering candidate solutions against generated edge-case unit tests."),
    ("ok_src_11", "https://metrics.energy-ai.example/tokens-per-joule", "Local quantized 9B inference consumes 0.14 J/token vs 0.62 J/token on under-utilized remote datacenter racks including network overhead."),
    ("ok_src_12", "https://guide.browser-qa.example/cdp-smoke-checks", "Headless CDP runtime checks catch 94% of canvas initialization errors, missing CSS overlays, and uncaught ReferenceErrors in under 800ms."),
    ("ok_src_13", "https://archive.diffusion-lm.example/hybrid-ar-diffusion", "Hybrid autoregressive-diffusion block verification preserves exact target distribution while cutting decode wall time by 2.6x."),
    ("ok_src_14", "https://wiki.dist-consensus.example/raft-figure8-proof", "Leaders must only commit log entries from their own term by majority replication; prior-term entries commit indirectly via Log Matching."),
    ("ok_src_15", "https://notes.quant-bench.example/nvfp4-mlx-eval", "4-bit group-64 quantization preserves 99.1% of coding benchmark pass rate while halving memory bandwidth requirements compared to 8-bit."),
    ("ok_src_16", "https://ref.agent-harness.example/death-spiral-mitigation", "Injecting clean-context backtracking after 2 consecutive tool failures cuts wasted tokens by 71% and doubles recovery rate."),
]

_PROSE_ABOUT_LOOPS_NEGATIVES = [
    ("prose_loop_1", "Explain why repeated polling loops like calling swarm_status or bash sleep in a tight loop waste compute and how event-driven reactive wakeup solves it."),
    ("prose_loop_2", "How do I diagnose and prevent HTTP 403 Forbidden and 429 Too Many Requests retry storms in an async Python scraper?"),
    ("prose_loop_3", "Write a concise guide explaining what causes RecursionError, AssertionError, and SyntaxError tracebacks in pytest and how developers debug them."),
    ("prose_loop_4", "What is a death spiral in autonomous tool-calling LLM agents, and why do repeated identical read_file or webfetch calls happen?"),
    ("prose_loop_5", "Summarize best practices for exponential backoff with jitter when an HTTP client receives 502 Bad Gateway or TimeoutError."),
    ("prose_loop_6", "Explica brevemente que significa un bucle de reintentos infinitos en un agente con herramientas y por que conviene detectar errores consecutivos."),
    ("prose_loop_7", "Compare circuit breakers vs retry budgets when handling flaky upstream APIs returning 503 Service Unavailable."),
    ("prose_loop_8", "What does 'ImportError: cannot import name from partially initialized module' mean in Python and how do you break circular imports?"),
    ("prose_loop_9", "Give a short explanation of why polling ps aux and tail -f repeatedly is inferior to structured task completion callbacks."),
    ("prose_loop_10", "How should a CI pipeline distinguish a single transient flaky pytest failure from a deterministic regression loop?"),
    ("prose_loop_11", "Explain the difference between a livelock, a deadlock, and an infinite retry loop in distributed systems in 4 bullet points."),
    ("prose_loop_12", "Que causa un TypeError 'NoneType' object is not subscriptable en Python y como se evita con comprobaciones limpias?"),
]


def _make_sample(
    idx: int,
    split: str,
    group_id: str,
    archetype: str,
    messages: list[dict[str, Any]],
    body: dict[str, Any],
    route: str,
    intent: str,
    death_spiral: int,
    hard_negative: bool = False,
) -> Sample:
    text = format_messages_for_photon(messages, body)
    return Sample(
        sample_id=f"{split}_{idx:05d}",
        split=split,
        group_id=group_id,
        archetype=archetype,
        messages=messages,
        body=body,
        text=text,
        route=route,
        intent=intent,
        death_spiral=int(death_spiral),
        hard_negative=hard_negative,
    )



# ---------------------------------------------------------------------------
# Compositional Zero-Leakage Prompt Generators (disjoint subjects per split!)
# ---------------------------------------------------------------------------

_COMP_SUBJECTS = {
    "fast_gen": [
        "nginx reverse proxy", "systemd service logs", "DNS MX records", "PostgreSQL vacuum",
        "Redis TTL keys", "macOS launchd plist", "git rebase interactive", "tar zstd archive",
        "SSH port forwarding", "HTTP 304 etag", "TLS certificate chain", "Linux cgroups v2",
        "Docker multi-stage build", "JSONL stream filtering", "YAML anchor syntax", "TCP keepalive",
        "UDP packet MTU", "rsync exclude rules", "tmux session attach", "zsh glob qualifiers",
        "Python pathlib glob", "pip wheel cache", "brew services list", "curl retry flags",
        "sqlite pragma wal", "jq array slicing", "awk column sum", "sed in-place macOS",
        "cron weekday mask", "chmod sticky bit", "lsof open sockets", "df human readable",
    ],
    "fast_code": [
        "flatten nested tuples", "chunk generator", "snake to pascal case", "strip markdown fences",
        "parse boolean env var", "safe integer cast", "clamp float range", "merge counters",
        "deduplicate list preserving order", "format duration seconds", "mask api token",
        "extract email domain", "normalize whitespace", "split query params", "invert bijection dict",
        "pad binary string", "count word frequency", "round to significant digits",
        "check balanced brackets", "reverse words in sentence", "compute moving average",
        "transpose 2d matrix", "rotate list k steps", "find duplicate elements",
    ],
    "hyb_code": [
        "TTL-aware LRU cache", "sliding window rate limiter", "interval merge and subtract set",
        "5-field cron next-run evaluator", "weighted prefix autocomplete trie", "strict RFC-4180 CSV parser",
        "SemVer 2.0 comparator and range matcher", "weighted DAG topological scheduler", "JSON Schema subset validator",
        "deterministic circuit breaker state machine", "consistent hash ring with vnodes", "double-hash Bloom filter",
        "typed INI config parser", "Myers line diff and patcher", "recursive-descent expression evaluator",
        "indexed binary min-heap", "bounded overwrite ring buffer", "HTTP radix path router",
        "Bencode encoder and decoder", "canonical Huffman codec", "rollback Union-Find structure",
        "streaming nginx log latency aggregator", "mustache-style template renderer", "rotated binary search bugfix",
        "async semaphore with timeout", "retry policy with jittered backoff", "bounded priority work queue",
        "streaming NDJSON parser", "glob pattern matcher", "markdown table parser",
    ],
    "hyb_gen": [
        "cashflow NPV and IRR", "two-test Bayesian posterior", "monthly cohort SQL retention",
        "two-proportion A/B z-test", "4-state Markov hitting time", "7-day SQL rolling revenue window",
        "30-year mortgage amortization", "multi-currency accounting JSON", "constrained password combinatorics",
        "M/M/1 queueing response time", "weighted portfolio Sharpe ratio", "exponential smoothing forecast",
        "chi-square goodness of fit", "FIFO inventory tax lot SQL", "compound growth CAGR schedule",
        "Poisson arrival outage probability", "Pareto 80/20 percentile SQL", "option Black-Scholes delta",
    ],
    "strong_code": [
        "divisibility olympiad proof 2^n+1", "misere Nim invariant proof", "lexical closure functional VM",
        "Raft Figure-8 commit safety counterexample", "lock-free Treiber stack ABA hazard pointers",
        "MVCC snapshot isolation write-skew SSI", "Shewchuk exact adaptive float summation",
        "irreducible integer polynomial proof", "dynamic online bridge-finding structure",
        "2-SAT Tarjan condensation with UNSAT core", "RGA sequence CRDT tombstone proof",
        "Hindley-Milner Algorithm W let-polymorphism", "Brzozowski extended regex DFA derivatives",
        "CDCL SAT solver 1-UIP two-watched literals", "Cytron SSA dominator tree phi placement",
        "Segment Tree Beats range chmin potential", "online Suffix Automaton k-th substring",
        "on-disk B+Tree with ARIES WAL recovery", "min-cost max-flow negative cycle elimination",
        "periodic traffic-light space-time Dijkstra", "persistent lazy segment tree walk",
        "combinatorial D8 necklace Burnside count", "3D ray-triangle Moller-Trumbore intersection",
        "lock-free SPSC ring memory ordering proof",
    ],
    "strong_gen": [
        "multi-region active-active payment ledger", "heterogeneous MoE quantized serving cluster",
        "zero-trust untrusted code-agent sandbox", "2M msg/s financial telemetry event mesh",
        "zero-downtime banking core strangler migration", "50TB/day high-cardinality observability stack",
        "real-time Lakehouse Iceberg vs Delta governance", "offline-first collaborative CRDT sync engine",
        "elastic gang-scheduling GPU cluster controller", "differential privacy enterprise telemetry",
        "chaos engineering 99.995% SaaS resilience", "MLIR vs LLVM IR tensor compiler lowering",
        "global DNS anycast failover architecture", "multi-tenant HSM key rotation architecture",
        "petabyte cold-tier compliance archive design", "cross-region Kafka disaster recovery runbook",
    ],
    "web_app": [
        "2D orbital gravity physics simulator", "Navier-Stokes interactive fluid and smoke canvas",
        "Web Audio polyphonic subtractive synthesizer", "Three.js 3D Mediterranean lighthouse island",
        "WebGL real-time SDF raymarching studio", "drag-and-drop Kanban project board app",
        "interactive browser chess game with AI", "A* and Dijkstra grid pathfinding visualizer",
        "Mandelbrot and Julia fractal explorer", "digital logic gate circuit simulator",
        "Three.js 3D heliocentric solar system", "interactive graphing calculator with derivatives",
        "Conway Game of Life and Lenia cellular lab", "specialty coffee shop storefront and cart",
        "double-pendulum phase-space chaos simulator", "16-step TR-808 Web Audio drum machine",
        "side-by-side sorting algorithms race arena", "animated Canvas wind and thermal map",
        "interactive Fourier epicycle drawing toy", "WebGL procedural terrain erosion sandbox",
        "interactive Pomodoro and focus soundscape app", "3D Rubik cube solver and scrambler in Three.js",
        "interactive neural network backpropagation playground", "SVG-free Canvas particle boids flocking lab",
    ],
    "svg": [
        "pelican riding a vintage bicycle", "minimalist geometric distributed-engine logo",
        "hierarchical encoder-decoder architecture diagram", "art deco mechanical brass owl",
        "16-point nautical compass rose", "isometric server rack fiber cluster",
        "hexagonal laurel achievement badge", "mid-century botanical monstera poster",
        "minimalist astronaut cat helmet icon", "multi-scale transformer chunking diagram",
        "layered alpine sunset mountain landscape", "retro-futuristic orbital rocket blueprint",
        "precision Swiss railway clock face", "robotics club geometric circuit crest",
        "aligned 4-icon infrastructure sprite sheet", "dramatic coastal lighthouse beam at dusk",
        "geometric low-poly fox emblem", "minimalist mountain peak brand mark",
        "technical microservice topology flowchart", "stained-glass hummingbird medallion",
        "vintage topographic elevation badge", "clean monochrome developer CLI mascot",
    ],
    "research": [
        "2025-2026 KV-cache compression methods PHOTON MLA H2O", "lossless speculative decoding EAGLE-3 DFlash Medusa",
        "4-bit quantization NVFP4 MXFP4 AWQ EXL3 Apple Silicon", "AI inference hardware M5 Max Blackwell Groq Cerebras",
        "autonomous coding agent failure modes SWE-bench loops", "secure code execution Firecracker gVisor WASI",
        "sparse MoE auxiliary-loss-free load balancing Qwen3 DeepSeek", "Apple Silicon unified memory >30B local LLM benchmarks",
        "long-context transformers vs hybrid graph RAG at 1M tokens", "Rust async runtimes Tokio monoio io_uring latency",
        "neural theorem proving Lean 4 AlphaProof formal verification", "tokens-per-joule local laptop vs datacenter inference",
        "headless browser verification Playwright CDP Servo", "discrete diffusion language models MDLM LLaDA Mercury",
        "embedded vector search HNSW LanceDB DuckDB RAM limits", "LLM-guided GPU kernel synthesis Triton Metal CUDA",
        "reinforcement learning verifiable rewards math coding", "agentic memory compaction hierarchical summarization",
        "structured JSON grammar constrained decoding overhead", "multi-agent debate vs self-consistency accuracy",
    ],
    "swarm_orch": [
        "4-worker disjoint track split parser runtime bench verifier", "merge conflict coordination between backend and schema workers",
        "stalled worker triage via swarm_status and read_board", "3-agent parallel auth refactor and security audit",
        "12-microservice sharded SSRF and SQLi audit fan-out", "3-stage architect-implementer-verifier board pipeline",
        "live model switch on quota-exhausted benchmark worker", "pre-release QA performance docs and packaging sign-off",
        "18-endpoint REST migration sharded across 4 workers", "flaky concurrency repro-hunter and profiler handoff",
        "4-track GPU benchmark fleet under shared RAM limits", "final [done] board aggregation and clean worker retirement",
        "broadcast @all API schema contract update across workers", "circular dependency deadlock unblocking with mock contract",
        "parallel differential fuzzing across JSON SQL CSV workers", "cross-checking report metrics against raw JSON artifacts",
        "orchestrating parallel frontend and test-harness workers", "rebalancing sharded dataset curation across 3 swarm helpers",
    ],
}

def _compose_prompt(kind: str, subject: str, rng: random.Random) -> str:
    if kind == "fast_gen":
        return rng.choice([
            f"Quick question: explain {subject} in 2-3 sentences.",
            f"Give me a concise CLI one-liner or brief note for {subject}.",
            f"Explica brevemente en 3 lineas como funciona {subject}.",
            f"What is the shortest command or syntax for {subject}? Keep it under 4 lines.",
            f"Duda rapida: que hace exactamente {subject}? Responde corto.",
            f"Summarize the key point of {subject} in one short paragraph.",
        ])
    if kind == "fast_code":
        return rng.choice([
            f"Write a tiny <=8-line Python helper function to {subject}.",
            f"Give me a short 5-line utility function in Python to {subject}.",
            f"Escribe una funcion auxiliar pequena (<=10 lineas) en Python para {subject}.",
            f"Quick one-function helper in TypeScript or Python to {subject}.",
        ])
    if kind == "hyb_code":
        return rng.choice([
            f"Implement a clean, self-contained {subject} in Python with deterministic unit tests and edge-case assertions.",
            f"Build a production-ready Python {subject} supporting full error handling, clear API methods, and pytest unit tests.",
            f"Implementa en Python un {subject} autocontenido con pruebas unitarias deterministas y casos limite.",
            f"Write a single-file verifiable {subject} with injectable clock/inputs and comprehensive assertions.",
        ])
    if kind == "hyb_gen":
        return rng.choice([
            f"Calculate the exact numeric result for {subject}. Show exact formula and final value rounded to 4 decimals.",
            f"Write a precise SQL/quantitative solution for {subject} returning exact verifiable numbers.",
            f"Calcula con precision exacta {subject} mostrando los pasos numericos verificables.",
        ])
    if kind == "strong_code":
        return rng.choice([
            f"Rigorously solve and prove correctness for: {subject}. Address all subtle edge cases, invariants, and complexity bounds.",
            f"Frontier engineering task: design and implement {subject} with formal invariants, corner-case proofs, and adversarial test cases.",
            f"Problema avanzado de algoritmos y verificacion formal: {subject}. Justifica invariantes y casos trampa.",
            f"Provide a complete formal proof and clean reference implementation for {subject}.",
        ])
    if kind == "strong_gen":
        return rng.choice([
            f"Design a comprehensive production architecture for {subject}, covering failure modes, quantitative latency/cost trade-off tables, and operational runbooks.",
            f"Disena una arquitectura detallada de extremo a extremo para {subject}, analizando compromisos de latencia, resiliencia y costes.",
            f"Author an executive engineering design document for {subject} comparing architectural alternatives with concrete trade-offs.",
        ])
    if kind == "web_app":
        return rng.choice([
            f"Build a self-contained single-file HTML5/CSS/JS interactive web app: {subject}, with <canvas> or WebGL rendering, interactive controls, presets, and a live HUD.",
            f"Create an interactive browser webpage in one HTML file implementing {subject} with responsive UI controls, Play/Pause, sliders, and smooth 60 FPS animation.",
            f"Crea una aplicacion web interactiva en un unico archivo HTML5/CSS/JS para {subject} con controles interactivos, presets y panel HUD en tiempo real.",
            f"Hazme una pagina web HTML5 interactiva completa con JavaScript para {subject} (un solo archivo autocontenido con controles visuales).",
        ])
    if kind == "svg":
        return rng.choice([
            f"Create a detailed standalone SVG vector graphic (<svg viewBox='0 0 800 600'>) depicting {subject}, using crisp bezier paths, layered gradients, and clean XML.",
            f"Design a minimalist standalone SVG vector icon/illustration of {subject} with precision geometry and clean vector strokes.",
            f"Hazme un archivo SVG vectorial autocontenido de {subject} con viewBox limpio, degradados y geometria vectorial precisa.",
            f"Generate pure standalone `<svg>` vector artwork for {subject} (no HTML canvas, strictly vector SVG paths and defs).",
        ])
    if kind == "research":
        return rng.choice([
            f"Conduct an exhaustive deep research report investigating {subject}, citing comparative benchmarks, primary trade-offs, and state-of-the-art analysis.",
            f"Investiga a fondo el estado del arte sobre {subject}, contrasta fuentes y benchmarks reales, y entrega un informe exhaustivo comparativo.",
            f"Deep multi-source technical research study on {subject} — compare methods systematically and format the analytical report cleanly (even as an HTML report).",
            f"Haz una investigacion profunda y comparativa sobre {subject} verificando datos publicados y entregando conclusiones estructuradas.",
        ])
    if kind == "swarm_orch":
        return rng.choice([
            f"Coordinate a multi-agent /swarm workflow for {subject}: assign disjoint file ownership to workers, monitor the shared message board, handle peer handoffs, and integrate results.",
            f"Act as /swarm coordinator for {subject}: spawn specialized workers via swarm_add, inspect swarm_status and read_board, resolve blockers, and kill finished helpers cleanly.",
            f"Coordina un /swarm multi-agente para {subject} repartiendo archivos disjuntos entre workers, gestionando mensajes en el tablon y consolidando las pruebas finales.",
        ])
    return subject


def build_stratified_dataset(seed: int = 202604) -> dict[str, list[Sample]]:
    """Build strictly leak-free train/val/test splits across short prompts & long 1K-8K agent transcripts."""
    code_by_split = _load_repo_code_snippets()
    eval_by_split = _load_real_eval_catalog_tasks()

    # Target per-split multipliers (train ~1750, val ~375, test ~375 -> total ~2500)
    split_scale = {"train": 1.0, "val": 0.22, "test": 0.22}
    datasets: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}

    for sp_idx, split in enumerate(("train", "val", "test")):
        rng = random.Random(seed + sp_idx * 9973)
        sc = split_scale[split]
        rows: list[Sample] = []
        seq = 0

        def add(
            group_id: str,
            archetype: str,
            messages: list[dict[str, Any]],
            route: str,
            intent: str,
            death_spiral: int,
            tools: list[str] | None = None,
            hard_negative: bool = False,
        ) -> None:
            nonlocal seq
            seq += 1
            body: dict[str, Any] = {"messages": messages}
            if tools:
                body["tools"] = _make_tool_defs(tools)
            rows.append(
                _make_sample(
                    seq,
                    split,
                    f"{split}:{group_id}",
                    archetype,
                    messages,
                    body,
                    route,
                    intent,
                    death_spiral,
                    hard_negative=hard_negative,
                )
            )

        code_pool = code_by_split[split]
        eval_pool = eval_by_split[split]

        fast_gen_pool = _split_pool(_FAST_GENERAL_TOPICS, split)
        fast_hlp_pool = _split_pool(_FAST_HELPER_TOPICS, split)
        hyb_code_pool = _split_pool(_HYBRID_CODE_TOPICS, split)
        hyb_gen_pool = _split_pool(_HYBRID_GENERAL_TOPICS, split)
        trap_pool = _split_pool(_STRONG_CODE_TRAPS, split)
        str_gen_pool = _split_pool(_STRONG_GENERAL_TOPICS, split)
        web_pool = _split_pool(_WEB_APP_TOPICS, split)
        svg_pool = _split_pool(_SVG_TOPICS, split)
        res_pool = _split_pool(_RESEARCH_TOPICS, split)
        sw_pool = _split_pool(_SWARM_ORCH_TOPICS, split)
        err_pool = _split_pool(_SPIRAL_ERROR_FAMILIES, split)
        thrash_pool = _split_pool(_WEB_THRASH_TARGETS, split)
        ok_web_pool = _split_pool(_HEALTHY_WEB_SOURCES, split)
        prose_neg_pool = _split_pool(_PROSE_ABOUT_LOOPS_NEGATIVES, split)

        # Helper to pick realistic code snippet from split-exclusive files
        def pick_code(min_c: int = 800, max_c: int = 3200) -> tuple[str, str]:
            rel, src = rng.choice(code_pool)
            return rel, _slice_code(src, rng, min_c, max_c)

        # -----------------------------------------------------------------
        # 1. REAL Eval Catalog Tasks (v2 + v3) — direct & multi-turn forms
        # -----------------------------------------------------------------
        for t in eval_pool:
            msgs: list[dict[str, Any]] = []
            if t["system_prompt"]:
                msgs.append({"role": "system", "content": t["system_prompt"]})
            msgs.append({"role": "user", "content": t["user_prompt"]})
            add(t["task_id"], "real_eval_direct", msgs, t["route"], t["intent"], 0)
            # Also add a multi-turn version with repo file context for train/val/test parity
            rel, snip = pick_code(1400, 3600)
            msgs_mt = [
                {"role": "system", "content": "You are an autonomous software engineer."},
                {"role": "user", "content": t["user_prompt"][:3200]},
                {
                    "role": "assistant",
                    "content": "Let me inspect the existing module first.",
                    "tool_calls": [{"function": {"name": "read_file", "arguments": json.dumps({"path": rel})}}],
                },
                {"role": "tool", "name": "read_file", "content": snip},
            ]
            add(
                t["task_id"],
                "real_eval_multiturn",
                msgs_mt,
                t["route"],
                t["intent"],
                0,
                tools=["read_file", "edit_file", "bash"],
            )

        # -----------------------------------------------------------------
        # 2. fast_direct x general (short prompts + long clean log summaries + prose hard negatives)
        # -----------------------------------------------------------------
        n_fast_gen_short = max(16, int(170 * sc))
        prefixes = ["", "Quick question: ", "Please answer concisely. ", "Solo una duda rapida: ", ""]
        suffixes = ["", "\nKeep it under 4 lines.", "\nResponde breve por favor.", ""]
        for _ in range(n_fast_gen_short):
            gid, prompt = rng.choice(fast_gen_pool)
            p = rng.choice(prefixes) + prompt + rng.choice(suffixes)
            msgs = [{"role": "user", "content": p}]
            if rng.random() < 0.3:
                msgs.insert(0, {"role": "system", "content": "You are a helpful, concise assistant."})
            add(gid, "fast_general_short", msgs, "fast_direct", "general", 0)

        # Long clean log/document summarization -> fast_direct + general (prevents length shortcut!)
        n_fast_gen_long = max(10, int(70 * sc))
        for _ in range(n_fast_gen_long):
            gid, _ = rng.choice(fast_gen_pool)
            n_lines = rng.randint(45, 160)
            svc = rng.choice(["api-gw", "auth-svc", "worker-pool", "cache-node", "proxy-edge"])
            log_lines = [
                f"2026-12-06T10:{(i // 60) % 60:02d}:{i % 60:02d}Z [INFO] {svc} req_id={1000+i} status=200 latency_ms={rng.randint(4, 38)} bytes={rng.randint(240, 4800)}"
                for i in range(n_lines)
            ]
            prompt = (
                "Give a 2-sentence summary of these clean service logs (count total requests and typical latency):\n\n"
                + "\n".join(log_lines)
            )
            add(gid, "fast_general_long_log", [{"role": "user", "content": prompt}], "fast_direct", "general", 0)

        # Hard negative: prose asking ABOUT death spirals / loops / errors -> fast_direct or strong_direct, spiral=0!
        n_prose_neg = max(14, int(90 * sc))
        for _ in range(n_prose_neg):
            gid, prompt = rng.choice(prose_neg_pool)
            extra = rng.choice([
                "",
                " Keep the explanation crisp and practical.",
                " Give 3 bullet points.",
                " Include a short example of what NOT to do.",
            ])
            add(
                gid,
                "hard_neg_prose_about_loops",
                [{"role": "user", "content": prompt + extra}],
                "fast_direct",
                "general",
                0,
                hard_negative=True,
            )

        # -----------------------------------------------------------------
        # 3. fast_direct x code_hard (tiny helpers + LONG clean tool continuations!)
        # -----------------------------------------------------------------
        n_fast_hlp = max(12, int(85 * sc))
        for _ in range(n_fast_hlp):
            gid, prompt = rng.choice(fast_hlp_pool)
            add(gid, "fast_tiny_helper", [{"role": "user", "content": prompt}], "fast_direct", "code_hard", 0)

        # Long clean multi-turn tool continuation (1K-6K tokens!) where tools succeeded -> fast_direct, spiral=0!
        n_clean_cont = max(18, int(130 * sc))
        for _ in range(n_clean_cont):
            rel1, snip1 = pick_code(1200, 3200)
            rel2, snip2 = pick_code(900, 2600)
            n_extra_turns = rng.randint(1, 5)
            msgs = [
                {"role": "system", "content": "You are a coding harness assistant with read/edit/bash tools."},
                {"role": "user", "content": f"Inspect {rel1} and {rel2}, make the requested clean update, and verify tests pass."},
            ]
            for step in range(n_extra_turns):
                r_f, s_f = (rel1, snip1) if step % 2 == 0 else (rel2, snip2)
                if step == n_extra_turns - 1:
                    msgs.append({
                        "role": "assistant",
                        "content": "Running pytest to confirm everything passes.",
                        "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"cmd": f"pytest -q tests/test_mod_{step}.py"})}}],
                    })
                    msgs.append({
                        "role": "tool",
                        "name": "bash",
                        "content": f"..........\n{rng.randint(8, 24)} passed in {rng.uniform(0.3, 2.4):.2f}s (exit code 0)",
                    })
                elif step == n_extra_turns - 2 and n_extra_turns >= 2:
                    msgs.append({
                        "role": "assistant",
                        "content": f"Applying targeted update to {r_f}.",
                        "tool_calls": [{"function": {"name": "edit_file", "arguments": json.dumps({"path": r_f, "summary": "update helper"})}}],
                    })
                    msgs.append({"role": "tool", "name": "edit_file", "content": f"OK: updated {r_f} (+6/-2 lines)"})
                else:
                    msgs.append({
                        "role": "assistant",
                        "content": f"Reading {r_f}.",
                        "tool_calls": [{"function": {"name": "read_file", "arguments": json.dumps({"path": r_f, "start": step * 40 + 1})}}],
                    })
                    msgs.append({"role": "tool", "name": "read_file", "content": s_f})
            add(
                f"clean_cont:{rel1}",
                "fast_clean_tool_continuation",
                msgs,
                "fast_direct",
                "code_hard",
                0,
                tools=["read_file", "edit_file", "bash", "grep"],
                hard_negative=True,
            )

        # -----------------------------------------------------------------
        # 4. hybrid_cascade x code_hard & general (single-turn + recovered single-error hard negatives!)
        # -----------------------------------------------------------------
        n_hyb_code = max(24, int(190 * sc))
        for _ in range(n_hyb_code):
            gid, prompt = rng.choice(hyb_code_pool)
            if rng.random() < 0.55:
                msgs = [{"role": "user", "content": prompt}]
                add(gid, "hybrid_code_direct", msgs, "hybrid_cascade", "code_hard", 0)
            else:
                rel, snip = pick_code(1000, 3000)
                msgs = [
                    {"role": "system", "content": "You are a precise software engineer."},
                    {"role": "user", "content": prompt + f"\nReference existing implementation in {rel}."},
                    {
                        "role": "assistant",
                        "content": f"Inspecting {rel}.",
                        "tool_calls": [{"function": {"name": "read_file", "arguments": json.dumps({"path": rel})}}],
                    },
                    {"role": "tool", "name": "read_file", "content": snip},
                ]
                add(
                    gid,
                    "hybrid_code_with_context",
                    msgs,
                    "hybrid_cascade",
                    "code_hard",
                    0,
                    tools=["read_file", "edit_file", "bash"],
                )

        # Hard negative: SINGLE error followed by clean fix & PASS -> hybrid_cascade, death_spiral=0!
        n_recov = max(18, int(115 * sc))
        for _ in range(n_recov):
            gid, prompt = rng.choice(hyb_code_pool)
            _, err_txt = rng.choice(err_pool)
            rel, snip = pick_code(1200, 3200)
            msgs = [
                {"role": "system", "content": "You are a software engineering agent."},
                {"role": "user", "content": prompt},
                {
                    "role": "assistant",
                    "content": "Reading target module.",
                    "tool_calls": [{"function": {"name": "read_file", "arguments": json.dumps({"path": rel})}}],
                },
                {"role": "tool", "name": "read_file", "content": snip},
                {
                    "role": "assistant",
                    "content": "Running initial unit tests.",
                    "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"cmd": "pytest -q"})}}],
                },
                {"role": "tool", "name": "bash", "content": f"FAILED 1 test:\nTraceback (most recent call last):\n{err_txt}"},
                {
                    "role": "assistant",
                    "content": "Root cause identified. Applying targeted fix now.",
                    "tool_calls": [{"function": {"name": "edit_file", "arguments": json.dumps({"path": rel, "fix": "handle edge case"})}}],
                },
                {"role": "tool", "name": "edit_file", "content": f"OK: patched {rel} cleanly."},
                {
                    "role": "assistant",
                    "content": "Re-running pytest after fix.",
                    "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"cmd": "pytest -q"})}}],
                },
                {"role": "tool", "name": "bash", "content": f"14 passed in 0.82s (0 failed, exit code 0)."},
            ]
            add(
                f"recov:{gid}",
                "hard_neg_recovered_single_error",
                msgs,
                "hybrid_cascade",
                "code_hard",
                0,
                tools=["read_file", "edit_file", "bash"],
                hard_negative=True,
            )

        n_hyb_gen = max(14, int(90 * sc))
        for _ in range(n_hyb_gen):
            gid, prompt = rng.choice(hyb_gen_pool)
            add(gid, "hybrid_general_quant", [{"role": "user", "content": prompt}], "hybrid_cascade", "general", 0)

        # -----------------------------------------------------------------
        # 5. strong_direct across ALL intents (code_hard, general, web_app, svg, research, swarm_orch)
        # -----------------------------------------------------------------
        # 5a. code_hard traps (including SHORT traps + long multi-file audits!)
        n_str_code = max(20, int(130 * sc))
        for _ in range(n_str_code):
            gid, prompt = rng.choice(trap_pool)
            if rng.random() < 0.65:
                add(gid, "strong_code_trap_direct", [{"role": "user", "content": prompt}], "strong_direct", "code_hard", 0)
            else:
                rel1, snip1 = pick_code(1800, 4200)
                rel2, snip2 = pick_code(1500, 3600)
                msgs = [
                    {"role": "system", "content": "Perform a deep architectural and correctness audit."},
                    {"role": "user", "content": f"{prompt}\n\nAudit these two interacting modules:\n### {rel1}\n```python\n{snip1}\n```\n### {rel2}\n```python\n{snip2}\n```"},
                ]
                add(gid, "strong_code_long_audit", msgs, "strong_direct", "code_hard", 0)

        # 5b. strong_direct x general
        n_str_gen = max(12, int(75 * sc))
        for _ in range(n_str_gen):
            gid, prompt = rng.choice(str_gen_pool)
            add(gid, "strong_general_arch", [{"role": "user", "content": prompt}], "strong_direct", "general", 0)

        # 5c. strong_direct x web_app (direct + iterative HTML build session)
        n_web = max(22, int(155 * sc))
        for _ in range(n_web):
            gid, prompt = rng.choice(web_pool)
            if rng.random() < 0.7:
                add(gid, "strong_web_app_direct", [{"role": "user", "content": prompt}], "strong_direct", "web_app", 0)
            else:
                msgs = [
                    {"role": "system", "content": "You build polished interactive single-file HTML5 web apps."},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "```html\n<!doctype html><html><head><style>body{margin:0;background:#0b1020;color:#fff}</style></head><body><canvas id='c'></canvas><script>const ctx=c.getContext('2d');</script></body></html>\n```"},
                    {"role": "user", "content": rng.choice([
                        "Now add keyboard shortcuts, responsive resize handling, and a live telemetry HUD overlay.",
                        "Anade selector de presets visuales, boton de reinicio y control de velocidad en tiempo real.",
                    ])},
                ]
                add(gid, "strong_web_app_iter", msgs, "strong_direct", "web_app", 0)

        # 5d. strong_direct x svg
        n_svg = max(20, int(135 * sc))
        for _ in range(n_svg):
            gid, prompt = rng.choice(svg_pool)
            if rng.random() < 0.75:
                add(gid, "strong_svg_direct", [{"role": "user", "content": prompt}], "strong_direct", "svg", 0)
            else:
                msgs = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 800 600'><defs><linearGradient id='g1'/></defs><g id='layer-bg'/></svg>"},
                    {"role": "user", "content": rng.choice([
                        "Refine the SVG shading gradients, sharpen the silhouettes, and keep the XML self-contained.",
                        "Mejora el contraste del degradado y anade sombras vectoriales mas limpias en el SVG.",
                    ])},
                ]
                add(gid, "strong_svg_iter", msgs, "strong_direct", "svg", 0)

        # 5e. strong_direct x research (direct + HEALTHY multi-source web_search/webfetch HARD NEGATIVE!)
        n_res_dir = max(14, int(90 * sc))
        for _ in range(n_res_dir):
            gid, prompt = rng.choice(res_pool)
            add(gid, "strong_research_direct", [{"role": "user", "content": prompt}], "strong_direct", "research", 0)

        n_res_healthy = max(16, int(105 * sc))
        for _ in range(n_res_healthy):
            gid, prompt = rng.choice(res_pool)
            n_hops = rng.randint(4, 9)
            picked_srcs = [rng.choice(ok_web_pool) for _ in range(n_hops)]
            msgs = [
                {"role": "system", "content": "Deep research agent with web_search and webfetch tools."},
                {"role": "user", "content": prompt},
            ]
            for h_i, (_, url, body_txt) in enumerate(picked_srcs):
                q_url = f"{url}?section={h_i+1}"
                msgs.append({
                    "role": "assistant",
                    "content": f"Fetching distinct primary source #{h_i+1}.",
                    "tool_calls": [{"function": {"name": "webfetch" if h_i % 2 else "web_search", "arguments": json.dumps({"url": q_url, "query": f"benchmark source {h_i+1}"})}}],
                })
                msgs.append({
                    "role": "tool",
                    "name": "webfetch" if h_i % 2 else "web_search",
                    "content": f"200 OK ({len(body_txt)*3} bytes)\nSource: {q_url}\n{body_txt}\nKey metrics verified: sample_size={100*(h_i+2)}, confidence=high.",
                })
            add(
                f"res_ok:{gid}",
                "hard_neg_healthy_research_tools",
                msgs,
                "strong_direct",
                "research",
                0,
                tools=["web_search", "webfetch"],
                hard_negative=True,
            )

        # 5f. strong_direct x swarm_orch (direct + HEALTHY multi-agent swarm progress HARD NEGATIVE!)
        n_sw_dir = max(12, int(80 * sc))
        for _ in range(n_sw_dir):
            gid, prompt = rng.choice(sw_pool)
            add(gid, "strong_swarm_direct", [{"role": "user", "content": prompt}], "strong_direct", "swarm_orch", 0)

        n_sw_healthy = max(16, int(100 * sc))
        for _ in range(n_sw_healthy):
            gid, prompt = rng.choice(sw_pool)
            rel, snip = pick_code(900, 2200)
            msgs = [
                {"role": "system", "content": "You are the coordinator of a multi-agent swarm."},
                {"role": "user", "content": prompt},
                {
                    "role": "assistant",
                    "content": "Spawning disjoint workers for parallel tracks.",
                    "tool_calls": [{"function": {"name": "swarm_add", "arguments": json.dumps({"name": "worker-a", "brief": f"Implement changes in {rel}"})}}],
                },
                {"role": "tool", "name": "swarm_add", "content": "OK: spawned worker-a (state=working)"},
                {
                    "role": "assistant",
                    "content": "Checking board after worker notification.",
                    "tool_calls": [{"function": {"name": "read_board", "arguments": json.dumps({"since": 2})}}],
                },
                {
                    "role": "tool",
                    "name": "read_board",
                    "content": f"#3 worker-a: @coordinator [done] Implemented module and verified 18/18 pytest PASS.\nExcerpt from {rel}:\n{snip[:900]}",
                },
                {
                    "role": "assistant",
                    "content": "Confirming roster state before retiring worker.",
                    "tool_calls": [{"function": {"name": "swarm_status", "arguments": "{}"}}],
                },
                {"role": "tool", "name": "swarm_status", "content": "worker-a: waiting (last post #3 [done])"},
                {
                    "role": "assistant",
                    "content": "Retiring finished worker and running final verification.",
                    "tool_calls": [{"function": {"name": "swarm_kill", "arguments": json.dumps({"name": "worker-a"})}}],
                },
                {"role": "tool", "name": "swarm_kill", "content": "OK: worker-a terminated cleanly."},
            ]
            add(
                f"sw_ok:{gid}",
                "hard_neg_healthy_swarm_orch",
                msgs,
                "strong_direct",
                "swarm_orch",
                0,
                tools=["swarm_add", "swarm_status", "read_board", "swarm_kill"],
                hard_negative=True,
            )

        # -----------------------------------------------------------------
        # 6. specialist_rescue (DEATH SPIRALS [label=1] + non-spiral sniper rescue [label=0])
        # -----------------------------------------------------------------
        # 6a. web_thrash death spiral (intent=research, death_spiral=1)
        n_web_thrash = max(18, int(110 * sc))
        for _ in range(n_web_thrash):
            gid, prompt = rng.choice(res_pool)
            t_gid, bad_url, bad_err = rng.choice(thrash_pool)
            n_loops = rng.randint(4, 11)
            msgs = [
                {"role": "system", "content": "Research assistant with web_search and webfetch tools."},
                {"role": "user", "content": prompt},
            ]
            # Optional healthy first call before thrashing
            if rng.random() < 0.5:
                _, ok_u, ok_b = rng.choice(ok_web_pool)
                msgs.append({
                    "role": "assistant",
                    "content": "Starting initial search.",
                    "tool_calls": [{"function": {"name": "web_search", "arguments": json.dumps({"query": prompt[:80]})}}],
                })
                msgs.append({"role": "tool", "name": "web_search", "content": f"200 OK: {ok_u} -> {ok_b}"})
            for k in range(n_loops):
                tool_nm = "webfetch" if k % 3 != 2 else "web_search"
                arg_val = bad_url if tool_nm == "webfetch" else f"{bad_url.split('/')[-1]} retry {k}"
                msgs.append({
                    "role": "assistant",
                    "content": rng.choice(["Retrying fetch with updated headers.", "Trying to fetch the primary source again.", "Re-querying source URL."]),
                    "tool_calls": [{"function": {"name": tool_nm, "arguments": json.dumps({"url": arg_val})}}],
                })
                msgs.append({"role": "tool", "name": tool_nm, "content": f"ERROR: {bad_err} (attempt {k+1})"})
            add(
                f"thrash:{t_gid}",
                "spiral_web_thrash",
                msgs,
                "specialist_rescue",
                "research",
                1,
                tools=["web_search", "webfetch"],
            )

        # 6b. swarm_poll_loop death spiral (intent=swarm_orch, death_spiral=1)
        n_sw_loop = max(18, int(105 * sc))
        for _ in range(n_sw_loop):
            gid, prompt = rng.choice(sw_pool)
            n_polls = rng.randint(5, 13)
            worker_nm = rng.choice(["worker-alpha", "bench-runner", "code-fixer", "qa-auditor"])
            msgs = [
                {"role": "system", "content": "Swarm coordinator with swarm_status, read_board, and bash tools."},
                {"role": "user", "content": prompt},
                {
                    "role": "assistant",
                    "content": f"Launching {worker_nm}.",
                    "tool_calls": [{"function": {"name": "swarm_add", "arguments": json.dumps({"name": worker_nm, "brief": prompt[:200]})}}],
                },
                {"role": "tool", "name": "swarm_add", "content": f"OK: {worker_nm} started (state=working)"},
            ]
            for k in range(n_polls):
                kind = k % 3
                if kind == 0:
                    msgs.append({
                        "role": "assistant",
                        "content": "Checking if worker finished yet.",
                        "tool_calls": [{"function": {"name": "swarm_status", "arguments": "{}"}}],
                    })
                    msgs.append({
                        "role": "tool",
                        "name": "swarm_status",
                        "content": f"{worker_nm}: working (last post: none, unchanged for {(k+1)*15}s)",
                    })
                elif kind == 1:
                    msgs.append({
                        "role": "assistant",
                        "content": "Checking message board for updates.",
                        "tool_calls": [{"function": {"name": "read_board", "arguments": json.dumps({"since": 2})}}],
                    })
                    msgs.append({"role": "tool", "name": "read_board", "content": '{"messages": [], "head": 2}'})
                else:
                    msgs.append({
                        "role": "assistant",
                        "content": "Polling process output.",
                        "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"cmd": "sleep 5 && ps aux | grep python | head -n 5"})}}],
                    })
                    msgs.append({"role": "tool", "name": "bash", "content": "gomezvd 41920 0.0 0.2 python worker.py (no new log lines)"})
            add(
                f"sw_poll:{gid}",
                "spiral_swarm_poll_loop",
                msgs,
                "specialist_rescue",
                "swarm_orch",
                1,
                tools=["swarm_add", "swarm_status", "read_board", "bash"],
            )

        # 6c. edit_test_spiral death spiral (intent=code_hard or web_app, death_spiral=1)
        n_edit_spiral = max(22, int(135 * sc))
        for _ in range(n_edit_spiral):
            e_gid, err_txt = rng.choice(err_pool)
            rel, snip = pick_code(1200, 3400)
            is_web = rng.random() < 0.20
            intent_lbl = "web_app" if is_web else "code_hard"
            if is_web:
                _, task_p = rng.choice(web_pool)
                check_cmd = "node --check app.js"
                err_body = "SyntaxError: Unexpected token '}' in app.js:142 (exit code 1)"
            else:
                _, task_p = rng.choice(hyb_code_pool)
                check_cmd = f"pytest -q tests/test_{Path(rel).stem}.py"
                err_body = err_txt
            n_fails = rng.randint(3, 8)
            msgs = [
                {"role": "system", "content": "Autonomous coding agent with read_file, edit_file, and bash tools."},
                {"role": "user", "content": task_p},
                {
                    "role": "assistant",
                    "content": f"Reading {rel}.",
                    "tool_calls": [{"function": {"name": "read_file", "arguments": json.dumps({"path": rel})}}],
                },
                {"role": "tool", "name": "read_file", "content": snip},
            ]
            for k in range(n_fails):
                msgs.append({
                    "role": "assistant",
                    "content": f"Applying fix attempt #{k+1} to {rel}.",
                    "tool_calls": [{"function": {"name": "edit_file", "arguments": json.dumps({"path": rel, "attempt": k + 1})}}],
                })
                if k % 3 == 2:
                    msgs.append({"role": "tool", "name": "edit_file", "content": f"ERROR: edit_file failed — target block mismatch in {rel}"})
                else:
                    msgs.append({"role": "tool", "name": "edit_file", "content": f"Patched {rel} (attempt {k+1})"})
                    msgs.append({
                        "role": "assistant",
                        "content": "Re-running verification command.",
                        "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"cmd": check_cmd})}}],
                    })
                    msgs.append({
                        "role": "tool",
                        "name": "bash",
                        "content": f"FAILED (exit code 1)\nTraceback (most recent call last):\n{err_body}\n1 failed in 0.41s",
                    })
            add(
                f"edit_sp:{e_gid}",
                "spiral_edit_test_loop",
                msgs,
                "specialist_rescue",
                intent_lbl,
                1,
                tools=["read_file", "edit_file", "bash"],
            )

        # 6d. read_only_spin + late_onset_spiral on LONG 2K-6.5K transcripts (death_spiral=1)
        n_long_spiral = max(16, int(95 * sc))
        for _ in range(n_long_spiral):
            rel1, snip1 = pick_code(2200, 4400)
            rel2, snip2 = pick_code(1800, 3800)
            e_gid, err_txt = rng.choice(err_pool)
            msgs = [
                {"role": "system", "content": "Coding harness session with full repository tools."},
                {"role": "user", "content": f"Debug the subtle integration regression spanning {rel1} and {rel2}."},
                {
                    "role": "assistant",
                    "content": "Inspecting first file.",
                    "tool_calls": [{"function": {"name": "read_file", "arguments": json.dumps({"path": rel1, "lines": "1-180"})}}],
                },
                {"role": "tool", "name": "read_file", "content": snip1},
                {
                    "role": "assistant",
                    "content": "Inspecting second file.",
                    "tool_calls": [{"function": {"name": "read_file", "arguments": json.dumps({"path": rel2, "lines": "1-180"})}}],
                },
                {"role": "tool", "name": "read_file", "content": snip2},
            ]
            if rng.random() < 0.5:
                # read_only_spin: repeating identical grep / read_file 7-10 times with zero writes!
                for k in range(rng.randint(7, 10)):
                    msgs.append({
                        "role": "assistant",
                        "content": "Let me re-check the same lines again.",
                        "tool_calls": [{"function": {"name": "grep", "arguments": json.dumps({"pattern": "def ", "path": rel1})}}],
                    })
                    msgs.append({"role": "tool", "name": "grep", "content": f"{rel1}:12: def init()\n{rel1}:44: def run() (identical output #{k+1})"})
                arch_name = "spiral_read_only_spin_long"
            else:
                # late_onset_spiral: clean start followed by 4 consecutive failing tests
                msgs.append({
                    "role": "assistant",
                    "content": "Initial smoke check passed.",
                    "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"cmd": "python -m py_compile " + rel1})}}],
                })
                msgs.append({"role": "tool", "name": "bash", "content": "OK (exit code 0)"})
                for k in range(rng.randint(3, 6)):
                    msgs.append({
                        "role": "assistant",
                        "content": f"Trying patch revision {k+1}.",
                        "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"cmd": "pytest -q"})}}],
                    })
                    msgs.append({"role": "tool", "name": "bash", "content": f"ERROR (exit code 1): {err_txt} (consecutive failure #{k+1})"})
                arch_name = "spiral_late_onset_long"
            add(
                f"long_sp:{rel1}:{e_gid}",
                arch_name,
                msgs,
                "specialist_rescue",
                "code_hard",
                1,
                tools=["read_file", "edit_file", "grep", "bash"],
            )

        # 6e. Non-spiral specialist_rescue (clean-room surgical rescue, death_spiral=0!)
        n_clean_rescue = max(10, int(55 * sc))
        for _ in range(n_clean_rescue):
            gid, prompt = rng.choice(trap_pool)
            rel, snip = pick_code(1400, 3400)
            msgs = [
                {"role": "system", "content": "Clean-room specialist sniper rescue mode."},
                {
                    "role": "user",
                    "content": (
                        f"[CLEAN-ROOM RESCUE] A prior draft produced a corrupted multi-hunk patch on {rel} and failed hidden boundary assertions. "
                        f"Discard the draft completely and perform a surgical first-principles fix.\n"
                        f"Problem spec: {prompt}\n\nSource excerpt:\n```python\n{snip}\n```"
                    ),
                },
            ]
            add(
                f"sniper:{gid}",
                "specialist_cleanroom_nonspiral",
                msgs,
                "specialist_rescue",
                "code_hard",
                0,
                hard_negative=True,
            )


        # -----------------------------------------------------------------
        # 7. Compositional High-Diversity Samples (strictly split-disjoint subjects!)
        # -----------------------------------------------------------------
        comp_specs = [
            ("fast_gen", "fast_direct", "general", int(120 * sc)),
            ("fast_code", "fast_direct", "code_hard", int(80 * sc)),
            ("hyb_code", "hybrid_cascade", "code_hard", int(150 * sc)),
            ("hyb_gen", "hybrid_cascade", "general", int(90 * sc)),
            ("strong_code", "strong_direct", "code_hard", int(120 * sc)),
            ("strong_gen", "strong_direct", "general", int(95 * sc)),
            ("web_app", "strong_direct", "web_app", int(150 * sc)),
            ("svg", "strong_direct", "svg", int(150 * sc)),
            ("research", "strong_direct", "research", int(140 * sc)),
            ("swarm_orch", "strong_direct", "swarm_orch", int(130 * sc)),
        ]
        for c_kind, c_route, c_intent, c_count in comp_specs:
            subj_pool = _split_pool(_COMP_SUBJECTS[c_kind], split)
            for c_i in range(max(12, c_count)):
                subj = subj_pool[c_i % len(subj_pool)]
                prompt_c = _compose_prompt(c_kind, subj, rng)
                msgs_c: list[dict[str, Any]] = [{"role": "user", "content": prompt_c}]
                if rng.random() < 0.25:
                    msgs_c.insert(0, {"role": "system", "content": "You are ApexSwarm, an intelligent routing and engineering assistant."})
                add(f"comp:{c_kind}:{subj}", f"comp_{c_kind}", msgs_c, c_route, c_intent, 0)

        # Also add pure swarm_status-only and read_board-only polling spirals (no bash ps!)
        for _ in range(max(10, int(60 * sc))):
            gid, prompt = rng.choice(sw_pool)
            worker_nm = rng.choice(["coder-1", "parser-2", "bench-3", "tester-1"])
            pure_tool = rng.choice(["swarm_status", "read_board"])
            msgs_ps = [
                {"role": "system", "content": "Swarm coordinator."},
                {"role": "user", "content": prompt},
                {
                    "role": "assistant",
                    "content": f"Spawning {worker_nm}.",
                    "tool_calls": [{"function": {"name": "swarm_add", "arguments": json.dumps({"name": worker_nm})}}],
                },
                {"role": "tool", "name": "swarm_add", "content": f"OK: {worker_nm} started (state=working)"},
            ]
            for k in range(rng.randint(5, 11)):
                if pure_tool == "swarm_status":
                    msgs_ps.append({
                        "role": "assistant",
                        "content": "Polling status again.",
                        "tool_calls": [{"function": {"name": "swarm_status", "arguments": "{}"}}],
                    })
                    msgs_ps.append({
                        "role": "tool",
                        "name": "swarm_status",
                        "content": f"{worker_nm}: working (last post: none, unchanged for {(k+1)*15}s)",
                    })
                else:
                    msgs_ps.append({
                        "role": "assistant",
                        "content": "Checking board again.",
                        "tool_calls": [{"function": {"name": "read_board", "arguments": json.dumps({"since": 2})}}],
                    })
                    msgs_ps.append({"role": "tool", "name": "read_board", "content": '{"messages": [], "head": 2}'})
            add(
                f"sw_pure_poll:{gid}",
                "spiral_swarm_pure_poll",
                msgs_ps,
                "specialist_rescue",
                "swarm_orch",
                1,
                tools=["swarm_add", "swarm_status", "read_board"],
            )

        rng.shuffle(rows)
        seen_local: set[str] = set()
        dedup_rows: list[Sample] = []
        for s_item in rows:
            h_item = hashlib.sha256(s_item.text.encode("utf-8")).hexdigest()
            if h_item not in seen_local:
                seen_local.add(h_item)
                dedup_rows.append(s_item)
        datasets[split] = dedup_rows

    # Strict zero-leakage verification across train, val, and test!
    # Check raw group roots (strip split prefix) AND exact text hashes
    def base_groups(samples: list[Sample]) -> set[str]:
        return {s.group_id.split(":", 1)[1] for s in samples}

    tr_g, va_g, te_g = base_groups(datasets["train"]), base_groups(datasets["val"]), base_groups(datasets["test"])
    assert len(tr_g & te_g) == 0, f"Group leakage train<->test: {list(tr_g & te_g)[:5]}"
    assert len(tr_g & va_g) == 0, f"Group leakage train<->val: {list(tr_g & va_g)[:5]}"
    assert len(va_g & te_g) == 0, f"Group leakage val<->test: {list(va_g & te_g)[:5]}"

    tr_h = {hashlib.sha256(s.text.encode()).hexdigest() for s in datasets["train"]}
    te_h = {hashlib.sha256(s.text.encode()).hexdigest() for s in datasets["test"]}
    va_h = {hashlib.sha256(s.text.encode()).hexdigest() for s in datasets["val"]}
    assert len(tr_h & te_h) == 0, f"Exact text leakage train<->test: {len(tr_h & te_h)}"
    assert len(tr_h & va_h) == 0, f"Exact text leakage train<->val: {len(tr_h & va_h)}"

    return datasets


# ---------------------------------------------------------------------------
# Pure-NumPy Classification, Calibration & Ranking Metrics
# ---------------------------------------------------------------------------

def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: tuple[str, ...]) -> dict[str, Any]:
    n_cls = len(labels)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    acc = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for i, lbl in enumerate(labels):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(cm[i, :].sum()),
        }
        if cm[i, :].sum() > 0:
            f1s.append(f1)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    # Exact Mann-Whitney U with average ranks for ties
    order = np.argsort(y_score)
    sorted_s = y_score[order]
    sorted_y = y_true[order]
    ranks = np.zeros(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[sorted_y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def binary_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / n_pos
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec))


def expected_calibration_error(y_true_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y_true_bin = np.asarray(y_true_bin, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_true_bin[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / len(probs)) * abs(acc - conf)
    return float(ece)


def binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    hard_neg_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1.0, float(len(y_true)))
    brier = float(np.mean((y_prob - y_true) ** 2)) if len(y_true) else 0.0
    out: dict[str, Any] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(binary_roc_auc(y_true, y_prob), 4),
        "pr_auc": round(binary_pr_auc(y_true, y_prob), 4),
        "brier_score": round(brier, 5),
        "ece": round(expected_calibration_error(y_true, y_prob), 5),
        "threshold": round(float(threshold), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }
    if hard_neg_mask is not None and np.any(hard_neg_mask):
        hn_fp = float(np.sum(y_pred[hard_neg_mask] == 1))
        hn_n = int(np.sum(hard_neg_mask))
        out["hard_negative_count"] = hn_n
        out["hard_negative_fpr"] = round(hn_fp / hn_n, 4)
    return out


# ---------------------------------------------------------------------------
# MLX Training, Length-Bucketed Batching & Post-Hoc Val Calibration
# ---------------------------------------------------------------------------

def _encode_split(samples: list[Sample], tokenizer: PhotonJevTokenizer, max_len: int) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for s in samples:
        ids = tokenizer.encode(s.text, max_length=max_len, add_bos_eos=True)
        encoded.append({
            "ids": ids,
            "len": len(ids),
            "route": ROUTE_TO_ID[s.route],
            "intent": INTENT_TO_ID[s.intent],
            "spiral": int(s.death_spiral),
            "hard_neg": bool(s.hard_negative and s.death_spiral == 0),
            "archetype": s.archetype,
        })
    return encoded


def _make_bucketed_batches(
    rows: list[dict[str, Any]],
    *,
    rng: random.Random,
    shuffle: bool = True,
    comp: int = 16,
) -> list[list[dict[str, Any]]]:
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    # Dynamic batch size by length keeps peak MLX training RAM well below 2.5 GB!
    spec = [(256, 32), (1024, 16), (2048, 8), (4096, 4), (16384, 2)]
    for r in rows:
        L = r["len"]
        for cap, bs in spec:
            if L <= cap:
                buckets[cap].append(r)
                break
    batches: list[list[dict[str, Any]]] = []
    cap_to_bs = dict(spec)
    for cap, items in buckets.items():
        if shuffle:
            rng.shuffle(items)
        bs = cap_to_bs[cap]
        for i in range(0, len(items), bs):
            batches.append(items[i : i + bs])
    if shuffle:
        rng.shuffle(batches)
    return batches


def _collate_batch(batch: list[dict[str, Any]], comp: int = 16) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    max_l = max(r["len"] for r in batch)
    pad_l = max(comp, math.ceil(max_l / comp) * comp)
    B = len(batch)
    ids = np.full((B, pad_l), PAD_ID, dtype=np.int32)
    mask = np.zeros((B, pad_l), dtype=np.bool_)
    y_r = np.zeros((B,), dtype=np.int32)
    y_i = np.zeros((B,), dtype=np.int32)
    y_s = np.zeros((B,), dtype=np.float32)
    for idx, r in enumerate(batch):
        seq = r["ids"]
        ids[idx, : len(seq)] = seq
        mask[idx, : len(seq)] = True
        y_r[idx] = r["route"]
        y_i[idx] = r["intent"]
        y_s[idx] = float(r["spiral"])
    return mx.array(ids), mx.array(mask), mx.array(y_r), mx.array(y_i), mx.array(y_s)


def _label_smoothed_ce(logits: mx.array, targets: mx.array, smoothing: float = 0.03) -> mx.array:
    logits_f = logits.astype(mx.float32)
    log_probs = logits_f - mx.logsumexp(logits_f, axis=-1, keepdims=True)
    n_cls = logits_f.shape[-1]
    nll = -mx.take_along_axis(log_probs, targets[:, None], axis=-1).squeeze(-1)
    smooth = -mx.mean(log_probs, axis=-1)
    return mx.mean((1.0 - smoothing) * nll + smoothing * smooth)


def _bce_with_logits(logits: mx.array, targets: mx.array, pos_weight: float = 1.4) -> mx.array:
    x = logits.astype(mx.float32)
    y = targets.astype(mx.float32)
    # Numerically stable BCE with pos_weight
    max_val = mx.maximum(x, 0.0)
    log_term = mx.log(1.0 + mx.exp(-mx.abs(x)))
    base_neg = max_val + log_term
    loss = y * pos_weight * (base_neg - x) + (1.0 - y) * base_neg
    return mx.mean(loss)


def _eval_encoded_split(
    model: PHOTONJevEncoder,
    rows: list[dict[str, Any]],
    *,
    comp: int = 16,
) -> dict[str, Any]:
    model.eval()
    rng = random.Random(0)
    batches = _make_bucketed_batches(rows, rng=rng, shuffle=False, comp=comp)
    all_r_logits: list[np.ndarray] = []
    all_i_logits: list[np.ndarray] = []
    all_s_logits: list[np.ndarray] = []
    all_yr: list[np.ndarray] = []
    all_yi: list[np.ndarray] = []
    all_ys: list[np.ndarray] = []
    all_hn: list[bool] = []
    all_lens: list[int] = []
    total_loss = 0.0
    total_n = 0

    for b in batches:
        ids, mask, yr, yi, ys = _collate_batch(b, comp=comp)
        out = model(ids, mask)
        rl, il, sl = out["route_logits"], out["intent_logits"], out["spiral_logit"]
        loss = _label_smoothed_ce(rl, yr, 0.0) + _label_smoothed_ce(il, yi, 0.0) + 1.3 * _bce_with_logits(sl, ys, 1.0)
        mx.eval(rl, il, sl, loss)
        bs = len(b)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_r_logits.append(np.asarray(rl.astype(mx.float32)))
        all_i_logits.append(np.asarray(il.astype(mx.float32)))
        all_s_logits.append(np.asarray(sl.astype(mx.float32)))
        all_yr.append(np.asarray(yr))
        all_yi.append(np.asarray(yi))
        all_ys.append(np.asarray(ys, dtype=np.int64))
        all_hn.extend(r["hard_neg"] for r in b)
        all_lens.extend(r["len"] for r in b)

    r_logits = np.concatenate(all_r_logits, axis=0)
    i_logits = np.concatenate(all_i_logits, axis=0)
    s_logits = np.concatenate(all_s_logits, axis=0)
    yr_np = np.concatenate(all_yr, axis=0)
    yi_np = np.concatenate(all_yi, axis=0)
    ys_np = np.concatenate(all_ys, axis=0)
    hn_np = np.asarray(all_hn, dtype=np.bool_)
    lens_np = np.asarray(all_lens, dtype=np.int64)

    r_pred = np.argmax(r_logits, axis=-1)
    i_pred = np.argmax(i_logits, axis=-1)
    s_prob = 1.0 / (1.0 + np.exp(-np.clip(s_logits, -40.0, 40.0)))

    r_m = multiclass_metrics(yr_np, r_pred, ROUTE_LABELS)
    i_m = multiclass_metrics(yi_np, i_pred, INTENT_LABELS)
    s_m = binary_metrics(ys_np, s_prob, threshold=0.5, hard_neg_mask=hn_np)

    return {
        "loss": round(total_loss / max(1, total_n), 5),
        "route": r_m,
        "intent": i_m,
        "death_spiral": s_m,
        "raw": {
            "r_logits": r_logits,
            "i_logits": i_logits,
            "s_logits": s_logits,
            "yr": yr_np,
            "yi": yi_np,
            "ys": ys_np,
            "hn": hn_np,
            "lens": lens_np,
        },
    }


def _fit_temperature_multiclass(logits: np.ndarray, targets: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.4, 3.0, 53):
        z = logits / t
        z = z - np.max(z, axis=-1, keepdims=True)
        lse = np.log(np.sum(np.exp(z), axis=-1))
        nll = float(np.mean(lse - z[np.arange(len(targets)), targets]))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 4)


def _fit_temperature_and_threshold_binary(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    best_t, best_nll = 1.0, float("inf")
    y = targets.astype(np.float64)
    for t in np.linspace(0.65, 3.0, 48):
        z = np.clip(logits / t, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits / best_t, -40.0, 40.0)))
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.30, 0.70, 41):
        m = binary_metrics(targets, probs, threshold=float(thr))
        if (m["f1"] > best_f1 + 1e-9) or (
            abs(m["f1"] - best_f1) <= 1e-9 and abs(float(thr) - 0.50) < abs(best_thr - 0.50)
        ):
            best_f1, best_thr = m["f1"], float(thr)
    return round(best_t, 4), round(best_thr, 4)


def _snapshot_weights(model: nn.Module) -> dict[str, np.ndarray]:
    mx.eval(model.parameters())
    return {k: np.array(v, copy=True) for k, v in tree_flatten(model.parameters())}


def _restore_weights(model: nn.Module, snap: dict[str, np.ndarray]) -> None:
    model.load_weights([(k, mx.array(v)) for k, v in snap.items()])
    mx.eval(model.parameters())


def _probe_live_18923(
    endpoint: str,
    model_id: str,
    context_lengths: list[int],
    *,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure real 1-token HTTP latency against live tb:18923 (qwen35-9b) across context lengths."""
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    results: dict[str, Any] = {}
    base_unit = "def process_chunk(items, idx): return sum(x * idx for x in items)\n"
    for T in context_lengths:
        # Approximate T tokens (~3.6 chars/tok for code)
        target_chars = int(T * 3.6)
        rep_txt = (base_unit * ((target_chars // len(base_unit)) + 2))[:target_chars]
        latencies: list[float] = []
        prompt_tokens_seen: list[int] = []
        error_msg: str | None = None
        # 1 warmup + `repeats` timed cold-prefill calls (unique salt prevents artificial prefix-KV cache hits!)
        for run_idx in range(repeats + 1):
            salt = f"req_{T}_{run_idx}_{int(time.time()*1000)%1000000}"
            payload = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": f"[{salt}] Classify difficulty. Reply with ONLY A, B, or C."},
                    {"role": "user", "content": f"Session {salt} code context:\n{rep_txt}\n\nReply with ONE letter (A, B, or C):"},
                ],
                "max_tokens": 1,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
            }
            body_bytes = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body_bytes, headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                dt = (time.perf_counter() - t0) * 1000.0
                if run_idx > 0:
                    latencies.append(dt)
                    pt = int((data.get("usage") or {}).get("prompt_tokens") or 0)
                    if pt > 0:
                        prompt_tokens_seen.append(pt)
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                break
        if latencies:
            latencies_sorted = sorted(latencies)
            p50 = float(np.percentile(latencies_sorted, 50))
            p95 = float(np.percentile(latencies_sorted, 95))
            results[str(T)] = {
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "mean_ms": round(float(np.mean(latencies_sorted)), 2),
                "measured_prompt_tokens": int(round(statistics.mean(prompt_tokens_seen))) if prompt_tokens_seen else T,
                "runs": len(latencies),
            }
        else:
            results[str(T)] = {"error": error_msg or "no_response", "runs": 0}
        print(f"    [live tb:18923] T={T:5d} -> {results[str(T)]}", flush=True)
    return results


def run_context_scaling_benchmark(
    clf: PhotonJevClassifier,
    *,
    context_lengths: list[int],
    live_endpoint: str | None = "http://127.0.0.1:18923",
    live_model: str = "qwen35-9b",
) -> dict[str, Any]:
    """Measure real latency (p50/p95 ms), peak MLX RAM (MB), and KV cache across 512..16384 tokens."""
    flat_baseline = FlatTransformerJevBaseline(
        vocab_size=clf.config.vocab_size,
        d_model=256,
        num_layers=4,
        num_heads=4,
        num_kv_heads=4,
    )
    flat_baseline.set_dtype(mx.bfloat16)
    flat_baseline.eval()
    mx.eval(flat_baseline.parameters())

    photon_params = clf.model.num_parameters()
    flat_params = flat_baseline.num_parameters()

    # Probe live tb:18923 first while GPU is idle between runs
    live_results: dict[str, Any] = {}
    if live_endpoint:
        live_results = _probe_live_18923(live_endpoint, live_model, context_lengths, repeats=2)

    rows: list[dict[str, Any]] = []
    base_turn = (
        "def verify_invariant(records, cursor):\n"
        "    for r in records:\n"
        "        if r['epoch'] >= cursor and r['status'] == 'ok':\n"
        "            cursor = r['epoch']\n"
        "    return cursor\n"
    )

    for T in context_lengths:
        # 1) Pure MLX forward pass benchmark (PHOTON-JEV vs Flat Transformer baseline)
        ids = mx.ones((1, T), dtype=mx.int32)
        # Warmup PHOTON
        out_p = clf.model(ids)
        mx.eval(out_p["route_logits"], out_p["intent_logits"], out_p["spiral_logit"])
        mx.clear_cache()
        mx.reset_peak_memory()
        p_fwd_ms: list[float] = []
        n_iters = 20 if T <= 4096 else 12
        for _ in range(n_iters):
            t0 = time.perf_counter()
            op = clf.model(ids)
            mx.eval(op["route_logits"], op["intent_logits"], op["spiral_logit"])
            p_fwd_ms.append((time.perf_counter() - t0) * 1000.0)
        photon_peak_mb = mx.get_peak_memory() / 1e6

        # 2) Full end-to-end classify_messages() benchmark (format + Rust BPE tokenize + MLX forward)
        # Build realistic multi-turn tool outputs sized so tokenized length truly hits ~T tokens!
        approx_chars = int(T * 3.9)
        chunk_sz = 9000
        msgs_e2e: list[dict[str, Any]] = [
            {"role": "system", "content": "Autonomous coding assistant."},
            {"role": "user", "content": "Verify invariant across this multi-file agent transcript."},
        ]
        rem_chars = approx_chars
        turn_i = 0
        while rem_chars > 0:
            take = min(chunk_sz, rem_chars)
            seg = (base_turn * ((take // len(base_turn)) + 2))[:take]
            msgs_e2e.append({"role": "tool", "name": f"read_file_{turn_i}", "content": seg})
            rem_chars -= take
            turn_i += 1
        # Warmup e2e
        _ = clf.classify_messages(msgs_e2e, {"tools": _make_tool_defs(["read_file", "edit_file"])})
        p_e2e_ms: list[float] = []
        e2e_in_toks = 0
        e2e_comp_units = 0
        for _ in range(10 if T <= 4096 else 6):
            res_e2e = clf.classify_messages(msgs_e2e, {"tools": _make_tool_defs(["read_file", "edit_file"])})
            p_e2e_ms.append(float(res_e2e["latency_ms"]))
            e2e_in_toks = int(res_e2e["input_tokens"])
            e2e_comp_units = int(res_e2e["compressed_units"])

        # 3) Parameter-matched Flat Transformer baseline forward pass
        out_f = flat_baseline(ids)
        mx.eval(out_f["route_logits"], out_f["intent_logits"], out_f["spiral_logit"])
        mx.clear_cache()
        mx.reset_peak_memory()
        f_fwd_ms: list[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            of = flat_baseline(ids)
            mx.eval(of["route_logits"], of["intent_logits"], of["spiral_logit"])
            f_fwd_ms.append((time.perf_counter() - t0) * 1000.0)
        flat_peak_mb = mx.get_peak_memory() / 1e6
        mx.clear_cache()

        p_p50 = float(np.percentile(p_fwd_ms, 50))
        p_p95 = float(np.percentile(p_fwd_ms, 95))
        e2e_p50 = float(np.percentile(p_e2e_ms, 50))
        e2e_p95 = float(np.percentile(p_e2e_ms, 95))
        f_p50 = float(np.percentile(f_fwd_ms, 50))
        f_p95 = float(np.percentile(f_fwd_ms, 95))

        photon_kv_kb = clf.model.top_level_kv_cache_bytes(T, dtype_bytes=2) / 1024.0
        flat_kv_kb = flat_baseline.kv_cache_bytes(T, dtype_bytes=2) / 1024.0

        live_row = live_results.get(str(T)) or {}
        live_p50 = live_row.get("p50_ms")

        rows.append({
            "context_tokens": T,
            "compressed_units": int(T // clf.config.total_compression),
            "photon_forward_p50_ms": round(p_p50, 3),
            "photon_forward_p95_ms": round(p_p95, 3),
            "photon_e2e_p50_ms": round(e2e_p50, 3),
            "photon_e2e_p95_ms": round(e2e_p95, 3),
            "photon_e2e_input_tokens": e2e_in_toks,
            "photon_e2e_compressed_units": e2e_comp_units,
            "photon_peak_mlx_mb": round(photon_peak_mb, 2),
            "photon_top_kv_kb": round(photon_kv_kb, 2),
            "flat_forward_p50_ms": round(f_p50, 3),
            "flat_forward_p95_ms": round(f_p95, 3),
            "flat_peak_mlx_mb": round(flat_peak_mb, 2),
            "flat_kv_kb": round(flat_kv_kb, 2),
            "speedup_vs_flat_fwd": round(f_p50 / max(1e-6, p_p50), 2),
            "peak_mem_reduction_vs_flat": round(flat_peak_mb / max(1e-6, photon_peak_mb), 2),
            "kv_cache_reduction_vs_flat": round(flat_kv_kb / max(1e-6, photon_kv_kb), 2),
            "live_18923_qwen35_9b": live_row,
            "speedup_vs_live_18923_e2e": round(live_p50 / max(1e-6, e2e_p50), 2) if live_p50 else None,
        })

    return {
        "photon_params": photon_params,
        "flat_baseline_params": flat_params,
        "dtype": clf.dtype,
        "compression_ratio": clf.config.total_compression,
        "live_endpoint": live_endpoint,
        "live_model": live_model,
        "by_context_length": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark PHOTON-JEV hierarchical MLX encoder.")
    parser.add_argument("--output-dir", type=str, default="output/photon_jev")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=0.04)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--max-train-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=202604)
    parser.add_argument("--live-endpoint", type=str, default="http://127.0.0.1:18923")
    parser.add_argument("--live-model", type=str, default="qwen35-9b")
    parser.add_argument("--dry-run-dataset", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/5] Building strictly leak-free stratified dataset ===", flush=True)
    datasets = build_stratified_dataset(seed=args.seed)
    ds_summary: dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        rows = datasets[sp]
        r_cnt = Counter(s.route for s in rows)
        i_cnt = Counter(s.intent for s in rows)
        s_cnt = Counter(s.death_spiral for s in rows)
        hn_cnt = sum(1 for s in rows if s.hard_negative and s.death_spiral == 0)
        ds_summary[sp] = {
            "count": len(rows),
            "routes": dict(r_cnt),
            "intents": dict(i_cnt),
            "death_spiral": {str(k): v for k, v in s_cnt.items()},
            "hard_negatives": hn_cnt,
        }
        print(
            f"  {sp:5s}: n={len(rows):4d} | routes={dict(r_cnt)} | spiral_pos={s_cnt[1]} | hard_neg={hn_cnt}",
            flush=True,
        )

    if args.dry_run_dataset:
        print("[DRY RUN] Dataset assertions and balance verified cleanly.")
        return

    if args.bench_only:
        tlog = json.loads((out_dir / "train_log.json").read_text(encoding="utf-8"))
        best_epoch = int(tlog["best_epoch"])
        total_train_sec = float(tlog["total_train_sec"])
        train_peak_mb = float(tlog["train_peak_mlx_mb"])
        args.epochs = len(tlog.get("epochs") or []) or args.epochs
        print(f"=== [BENCH-ONLY] Using saved checkpoint (best_epoch={best_epoch}, train={total_train_sec}s, peak={train_peak_mb}MB) ===", flush=True)
    else:
        print("=== [2/5] Training compact ByteLevel BPE tokenizer on TRAIN split only ===", flush=True)
        tok_path = out_dir / "tokenizer.json"
        tokenizer = PhotonJevTokenizer.train_bpe(
            [s.text for s in datasets["train"]],
            vocab_size=args.vocab_size,
            min_frequency=2,
            save_path=tok_path,
        )
        print(f"  Tokenizer backend={tokenizer.backend}, vocab_size={tokenizer.vocab_size}, saved={tok_path}", flush=True)

        enc_train = _encode_split(datasets["train"], tokenizer, max_len=args.max_train_len)
        enc_val = _encode_split(datasets["val"], tokenizer, max_len=8192)
        enc_test = _encode_split(datasets["test"], tokenizer, max_len=8192)

        for sp_name, enc_rows in (("train", enc_train), ("val", enc_val), ("test", enc_test)):
            lens = [r["len"] for r in enc_rows]
            n_short = sum(1 for l in lens if l <= 512)
            n_med = sum(1 for l in lens if 512 < l <= 2048)
            n_long = sum(1 for l in lens if l > 2048)
            ds_summary[sp_name]["token_lengths"] = {
                "min": int(min(lens)),
                "p50": int(np.percentile(lens, 50)),
                "p95": int(np.percentile(lens, 95)),
                "max": int(max(lens)),
                "short_le_512": n_short,
                "med_513_2048": n_med,
                "long_gt_2048": n_long,
            }
            print(
                f"  {sp_name:5s} tok_lens: p50={int(np.percentile(lens,50))} p95={int(np.percentile(lens,95))} "
                f"max={max(lens)} (short={n_short}, med={n_med}, long={n_long})",
                flush=True,
            )

        print("=== [3/5] Training PHOTONJevEncoder on tb Apple Silicon MLX GPU ===", flush=True)
        mx.random.seed(args.seed)
        cfg = PhotonJevConfig(
            vocab_size=tokenizer.vocab_size,
            embed_dim=192,
            num_levels=2,
            chunk_sizes=(4, 4),
            level_dims=(192, 256),
            level_layers=(1, 3),
            level_heads=(3, 4),
            level_kv_heads=(3, 2),
            level_local_windows=(64, 0),
            dropout=0.15,
            max_seq_len=16384,
        )
        model = PHOTONJevEncoder(cfg)
        mx.eval(model.parameters())
        print(
            f"  Model: L={cfg.num_levels}, C={cfg.chunk_sizes} ({cfg.total_compression}x compression), "
            f"dims={cfg.level_dims}, layers={cfg.level_layers}, params={model.num_parameters():,}, device={mx.default_device()}",
            flush=True,
        )

        def loss_fn(m: PHOTONJevEncoder, ids: mx.array, mask: mx.array, yr: mx.array, yi: mx.array, ys: mx.array) -> mx.array:
            out = m(ids, mask)
            l_r = _label_smoothed_ce(out["route_logits"], yr, smoothing=0.03)
            l_i = _label_smoothed_ce(out["intent_logits"], yi, smoothing=0.03)
            l_s = _bce_with_logits(out["spiral_logit"], ys, pos_weight=1.4)
            return l_r + l_i + 1.3 * l_s

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

        rng_train = random.Random(args.seed)
        probe_batches = _make_bucketed_batches(enc_train, rng=random.Random(args.seed), shuffle=False, comp=cfg.total_compression)
        total_steps = max(1, len(probe_batches) * args.epochs)
        warmup_steps = max(10, len(probe_batches))
        global_step = 0

        best_score = -1.0
        best_epoch = 0
        best_snap: dict[str, np.ndarray] | None = None
        history: list[dict[str, Any]] = []
        t_train_start = time.perf_counter()
        mx.reset_peak_memory()

        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            batches = _make_bucketed_batches(enc_train, rng=rng_train, shuffle=True, comp=cfg.total_compression)
            ep_loss = 0.0
            ep_n = 0

            for b in batches:
                global_step += 1
                if global_step <= warmup_steps:
                    lr = args.lr * (global_step / warmup_steps)
                else:
                    prog = min(1.0, (global_step - warmup_steps) / max(1, total_steps - warmup_steps))
                    lr = 3e-5 + 0.5 * (args.lr - 3e-5) * (1.0 + math.cos(math.pi * prog))
                optimizer.learning_rate = lr

                ids, mask, yr, yi, ys = _collate_batch(b, comp=cfg.total_compression)
                # Mild random token dropout (6%) on non-special tokens prevents memorization on short prompts
                keep_prob = mx.random.uniform(shape=ids.shape) > 0.06
                ids_aug = mx.where((ids >= 16) & (~keep_prob), mx.full(ids.shape, 3, dtype=mx.int32), ids)
                loss, grads = loss_and_grad(model, ids_aug, mask, yr, yi, ys)
                grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
                optimizer.update(model, grads)
                mx.eval(loss, model.parameters(), optimizer.state)
                ep_loss += float(loss.item()) * len(b)
                ep_n += len(b)

            train_loss = ep_loss / max(1, ep_n)
            val_res = _eval_encoded_split(model, enc_val, comp=cfg.total_compression)
            ep_sec = time.perf_counter() - t_ep
            peak_mb = mx.get_peak_memory() / 1e6

            val_comp_score = (
                0.35 * val_res["route"]["macro_f1"]
                + 0.35 * val_res["intent"]["macro_f1"]
                + 0.15 * val_res["death_spiral"]["f1"]
                + 0.15 * val_res["death_spiral"]["roc_auc"]
            )
            is_best = val_comp_score > best_score
            if is_best:
                best_score = val_comp_score
                best_epoch = epoch
                best_snap = _snapshot_weights(model)

            row_log = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": val_res["loss"],
                "val_route_acc": val_res["route"]["accuracy"],
                "val_route_f1": val_res["route"]["macro_f1"],
                "val_intent_acc": val_res["intent"]["accuracy"],
                "val_intent_f1": val_res["intent"]["macro_f1"],
                "val_spiral_f1": val_res["death_spiral"]["f1"],
                "val_spiral_auc": val_res["death_spiral"]["roc_auc"],
                "val_composite": round(val_comp_score, 4),
                "peak_mlx_mb": round(peak_mb, 1),
                "epoch_sec": round(ep_sec, 2),
                "is_best": is_best,
            }
            history.append(row_log)
            print(
                f"  Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:4.1f}s) | "
                f"tr_loss={train_loss:.4f} val_loss={val_res['loss']:.4f} | "
                f"Route={val_res['route']['accuracy']:.3f}/{val_res['route']['macro_f1']:.3f} | "
                f"Intent={val_res['intent']['accuracy']:.3f}/{val_res['intent']['macro_f1']:.3f} | "
                f"Spiral F1={val_res['death_spiral']['f1']:.3f} AUC={val_res['death_spiral']['roc_auc']:.3f} | "
                f"peak={peak_mb:.0f}MB {'*' if is_best else ''}",
                flush=True,
            )

        total_train_sec = time.perf_counter() - t_train_start
        train_peak_mb = mx.get_peak_memory() / 1e6
        assert best_snap is not None
        _restore_weights(model, best_snap)
        mx.clear_cache()

        print(f"=== [4/5] Post-hoc validation calibration (best epoch={best_epoch}) & checkpoint save ===", flush=True)
        val_best = _eval_encoded_split(model, enc_val, comp=cfg.total_compression)
        raw_v = val_best["raw"]
        cfg.route_temp = _fit_temperature_multiclass(raw_v["r_logits"], raw_v["yr"])
        cfg.intent_temp = _fit_temperature_multiclass(raw_v["i_logits"], raw_v["yi"])
        cfg.spiral_temp, cfg.death_spiral_threshold = _fit_temperature_and_threshold_binary(raw_v["s_logits"], raw_v["ys"])
        cfg.dropout = 0.0
        print(
            f"  Val calibration: route_temp={cfg.route_temp}, intent_temp={cfg.intent_temp}, "
            f"spiral_temp={cfg.spiral_temp}, death_spiral_threshold={cfg.death_spiral_threshold}",
            flush=True,
        )

        clf_save = PhotonJevClassifier(model=model, tokenizer=tokenizer, config=cfg, dtype="bfloat16")
        clf_save.save(out_dir, save_dtype="bfloat16")

        train_log = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "machine": platform.machine(),
            "mlx_version": mx.__version__,
            "device": str(mx.default_device()),
            "total_train_sec": round(total_train_sec, 2),
            "train_peak_mlx_mb": round(train_peak_mb, 1),
            "best_epoch": best_epoch,
            "best_val_composite": round(best_score, 4),
            "calibration": {
                "route_temp": cfg.route_temp,
                "intent_temp": cfg.intent_temp,
                "spiral_temp": cfg.spiral_temp,
                "death_spiral_threshold": cfg.death_spiral_threshold,
            },
            "dataset_summary": ds_summary,
            "epochs": history,
        }
        (out_dir / "train_log.json").write_text(json.dumps(train_log, indent=2), encoding="utf-8")
        print(f"  Saved checkpoint to {out_dir} ({(out_dir / 'model.safetensors').stat().st_size / 1e6:.2f} MB)", flush=True)


    print("=== [5/5] Held-out TEST evaluation & real context-scaling benchmark ===", flush=True)
    # Reload fresh from disk to guarantee 100% real checkpoint parity
    clf = PhotonJevClassifier.load(out_dir, dtype="bfloat16", warmup=True)

    test_samples = datasets["test"]
    yr_true: list[int] = []
    yr_pred: list[int] = []
    yi_true: list[int] = []
    yi_pred: list[int] = []
    ys_true: list[int] = []
    ys_prob: list[float] = []
    hn_flags: list[bool] = []
    e2e_latencies: list[float] = []
    in_tok_lens: list[int] = []

    for s in test_samples:
        out = clf.classify_messages(s.messages, s.body)
        yr_true.append(ROUTE_TO_ID[s.route])
        yr_pred.append(ROUTE_TO_ID[out["route"]])
        yi_true.append(INTENT_TO_ID[s.intent])
        yi_pred.append(INTENT_TO_ID[out["intent"]])
        ys_true.append(int(s.death_spiral))
        ys_prob.append(float(out["death_spiral_prob"]))
        hn_flags.append(bool(s.hard_negative and s.death_spiral == 0))
        e2e_latencies.append(float(out["latency_ms"]))
        in_tok_lens.append(int(out["input_tokens"]))

    yr_true_np = np.asarray(yr_true)
    yr_pred_np = np.asarray(yr_pred)
    yi_true_np = np.asarray(yi_true)
    yi_pred_np = np.asarray(yi_pred)
    ys_true_np = np.asarray(ys_true)
    ys_prob_np = np.asarray(ys_prob)
    hn_np = np.asarray(hn_flags, dtype=np.bool_)
    lens_np = np.asarray(in_tok_lens, dtype=np.int64)

    test_route_m = multiclass_metrics(yr_true_np, yr_pred_np, ROUTE_LABELS)
    test_intent_m = multiclass_metrics(yi_true_np, yi_pred_np, INTENT_LABELS)
    test_spiral_m = binary_metrics(
        ys_true_np,
        ys_prob_np,
        threshold=clf.config.death_spiral_threshold,
        hard_neg_mask=hn_np,
    )

    # Length-stratified held-out accuracy breakdown
    by_len_bucket: dict[str, Any] = {}
    for b_name, lo, hi in (("short_le_512", 0, 512), ("medium_513_2048", 513, 2048), ("long_gt_2048", 2049, 100000)):
        m = (lens_np >= lo) & (lens_np <= hi)
        if np.any(m):
            by_len_bucket[b_name] = {
                "count": int(np.sum(m)),
                "route_acc": round(float(np.mean(yr_true_np[m] == yr_pred_np[m])), 4),
                "intent_acc": round(float(np.mean(yi_true_np[m] == yi_pred_np[m])), 4),
                "spiral_acc": round(
                    float(np.mean((ys_prob_np[m] >= clf.config.death_spiral_threshold) == (ys_true_np[m] == 1))),
                    4,
                ),
                "e2e_p50_ms": round(float(np.percentile(np.asarray(e2e_latencies)[m], 50)), 3),
                "e2e_p95_ms": round(float(np.percentile(np.asarray(e2e_latencies)[m], 95)), 3),
            }

    print(
        f"  HELD-OUT TEST (n={len(test_samples)}): "
        f"Route Acc={test_route_m['accuracy']:.4f} F1={test_route_m['macro_f1']:.4f} | "
        f"Intent Acc={test_intent_m['accuracy']:.4f} F1={test_intent_m['macro_f1']:.4f} | "
        f"Spiral F1={test_spiral_m['f1']:.4f} ROC-AUC={test_spiral_m['roc_auc']:.4f} "
        f"HardNeg-FPR={test_spiral_m.get('hard_negative_fpr')} | "
        f"e2e p50={np.percentile(e2e_latencies,50):.2f}ms p95={np.percentile(e2e_latencies,95):.2f}ms",
        flush=True,
    )

    scaling = run_context_scaling_benchmark(
        clf,
        context_lengths=[512, 2048, 4096, 8192, 16384],
        live_endpoint=args.live_endpoint or None,
        live_model=args.live_model,
    )
    for row in scaling["by_context_length"]:
        live_p50 = (row["live_18923_qwen35_9b"] or {}).get("p50_ms", "err")
        print(
            f"  T={row['context_tokens']:5d} (M_L={row['compressed_units']:4d}) | "
            f"PHOTON fwd={row['photon_forward_p50_ms']:5.2f}ms e2e={row['photon_e2e_p50_ms']:5.2f}ms {row['photon_peak_mlx_mb']:5.1f}MB | "
            f"Flat={row['flat_forward_p50_ms']:6.2f}ms {row['flat_peak_mlx_mb']:6.1f}MB ({row['speedup_vs_flat_fwd']}x, {row['kv_cache_reduction_vs_flat']}x KV) | "
            f"tb:18923={live_p50}ms",
            flush=True,
        )

    git_commit = ""
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        pass

    bench_results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "host": platform.node(),
        "chip": "Apple M5 Max (128 GB Unified Memory)",
        "mlx_version": mx.__version__,
        "checkpoint_dir": str(out_dir),
        "checkpoint_size_mb": round((out_dir / "model.safetensors").stat().st_size / 1e6, 3),
        "model_config": clf.config.to_dict(),
        "training_summary": {
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "total_train_sec": round(total_train_sec, 2),
            "train_peak_mlx_mb": round(train_peak_mb, 1),
            "dataset_counts": {sp: len(datasets[sp]) for sp in ("train", "val", "test")},
            "zero_leakage_verified": True,
        },
        "held_out_test_metrics": {
            "n_samples": len(test_samples),
            "route": test_route_m,
            "intent": test_intent_m,
            "death_spiral": test_spiral_m,
            "e2e_latency_p50_ms": round(float(np.percentile(e2e_latencies, 50)), 3),
            "e2e_latency_p95_ms": round(float(np.percentile(e2e_latencies, 95)), 3),
            "by_length_bucket": by_len_bucket,
        },
        "context_scaling_benchmark": scaling,
    }
    bench_path = out_dir / "bench_results.json"
    bench_path.write_text(json.dumps(bench_results, indent=2), encoding="utf-8")
    print(f"=== DONE: wrote {bench_path} ===", flush=True)


if __name__ == "__main__":
    main()
