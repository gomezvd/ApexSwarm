#!/usr/bin/env python3
"""IALocal Logic & Programming LLM Evaluation Catalog (v3-frontier · Anti-Saturation).

Upgrades Pillars A (Logic), B (Algorithms), E (Math/Geometry), and F (Agentic)
to Frontier-Hard tasks so 90+ S-Tier models on v2-hard no longer saturate, while
preserving Pillars C (Debug) and D (SWE Py/JS) and keeping total runtime ~10-20 min.

- 24 deterministic tasks across 6 pillars (100 points total):
  A. Frontier Deductive Logic, Coupled 7-Slot CSP, 6-Agent Epistemic & Memory VM (16 pts)
  B. Frontier Algorithms: Min-Cost Max-Flow, Periodic-Light Graph, Lexical-Closure Lang,
     Lazy Assign+Add SegTree + Walk, Tarjan SCC Critical-Path Bridges (24 pts)
  C. Surgical Bug Hunting & Code Repair (18 pts, retained from v2-hard)
  D. Multi-Constraint Software Engineering Python + Node.js (16 pts, retained from v2-hard)
  E. Olympiad Combinatorics (D6 Necklaces & Cycle-Restricted Permutations),
     Modular Tower + 3-Coin Frobenius + Non-Coprime CRT, 2D Convex Clipping/CCD (12 pts)
  F. OrderBook 4-Bug Surgical Patch (No Hints), Out-of-Order Event-Sourcing Audit,
     Optimal Parallel Resource-Lock DAG Scheduler, ~17K 4-Hop Config-Chain Needle (14 pts)

- Persistent comparative catalog (separate from v2-hard to keep history intact):
  output/llm_eval_catalog_v3/catalog.json
  output/llm_eval_catalog_v3/leaderboard.md
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any
import urllib.error
import urllib.request

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import llm_eval_catalog as v2  # noqa: E402

SUITE_VERSION = "v3.1-extreme"
DEFAULT_CATALOG_DIR = "output/llm_eval_catalog_v3_extreme"


# ---------------------------------------------------------------------------
# PILLAR A: Extreme Logic — 5x5 Skyscraper, 8x4 Epistemic, Recursive Side-Effect VM, Formal Systems (16 pts)
# ---------------------------------------------------------------------------

def _grade_l1_v3(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    grid = obj.get("grid")
    if not isinstance(grid, list) or len(grid) != 5:
        return 0.0, "Missing 5x5 'grid' list"
    expected = [
        [2, 5, 1, 3, 4],
        [4, 1, 3, 5, 2],
        [1, 4, 5, 2, 3],
        [5, 3, 2, 4, 1],
        [3, 2, 4, 1, 5],
    ]
    hits = 0
    for r in range(5):
        row = grid[r]
        if not isinstance(row, list) or len(row) != 5:
            continue
        for c in range(5):
            try:
                if int(row[c]) == expected[r][c]:
                    hits += 1
            except Exception:
                pass
    if hits == 25:
        return 1.0, "25/25 Skyscraper 5x5 cells exact"
    return round((hits / 25.0) * 0.5, 4), f"{hits}/25 Skyscraper cells exact"


def _grade_l2_v3(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    expected = {
        "A": "knight",
        "B": "alt_tf",
        "C": "knave",
        "D": "alt_ft",
        "E": "knight",
        "F": "alt_tf",
        "G": "knave",
        "H": "alt_ft",
    }
    aliases = {
        "alternator_tf": "alt_tf", "alternator-tf": "alt_tf", "tf": "alt_tf",
        "alternator_ft": "alt_ft", "alternator-ft": "alt_ft", "ft": "alt_ft",
    }
    hits = 0
    for k, exp in expected.items():
        raw = str(obj.get(k, obj.get(k.lower(), ""))).strip().lower()
        if aliases.get(raw, raw) == exp:
            hits += 1
    if hits == 8:
        return 1.0, "8/8 epistemic agents exact"
    return round((hits / 8.0) * 0.35, 4), f"{hits}/8 agents exact"


def _grade_l3_v3(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    expected = {"ret": 23, "G_final": 45, "calls": 15, "max_depth": 5}
    hits = 0
    for k, exp in expected.items():
        val = obj.get(k, obj.get(k.lower()))
        try:
            if int(val) == exp:
                hits += 1
        except Exception:
            pass
    if hits == 4:
        return 1.0, "4/4 recursive side-effect VM fields exact (ret=23, G_final=45, calls=15, max_depth=5)"
    return round((hits / 4.0) * 0.6, 4), f"{hits}/4 recursive VM fields exact (expected {expected})"


def _grade_l4_v3(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    try:
        if int(obj.get("grundy_xor", -999)) == 3 and int(obj.get("winning_move_count", -999)) == 6:
            hits += 1
    except Exception:
        pass
    if str(obj.get("bayes_h2", "")).strip().replace(" ", "") == "12/23":
        hits += 1
    try:
        if int(obj.get("sat_8var_count", -1)) == 9:
            hits += 1
    except Exception:
        pass
    try:
        ev_raw = str(obj.get("markov_e0", "")).strip()
        if ev_raw in {"68", "68/1", "68.0"} or abs(float(ev_raw) - 68.0) < 1e-9:
            hits += 1
    except Exception:
        pass
    kw = obj.get("kripke_worlds")
    if isinstance(kw, list) and sorted(str(x).strip().lower() for x in kw) == ["w1", "w3", "w5"]:
        hits += 1
    return hits / 5.0, f"{hits}/5 extreme formal-systems items exact"


# ---------------------------------------------------------------------------
# PILLAR B: Frontier Algorithms & Data Structures (24 pts)
# ---------------------------------------------------------------------------

_HARNESS_A1_V3 = """
import random

def _ref_mcmf(n, edges, s, t, flow_limit=None):
    INF = 10**18
    adj = [[] for _ in range(n)]
    def add(u, v, cap, cost):
        adj[u].append([v, cap, cost, len(adj[v])])
        adj[v].append([u, 0, -cost, len(adj[u]) - 1])
    for u, v, cap, cost in edges:
        if cap > 0:
            add(u, v, cap, cost)
    flow = 0
    cost = 0
    while flow_limit is None or flow < flow_limit:
        dist = [INF] * n
        in_q = [False] * n
        pv = [-1] * n
        pe = [-1] * n
        dist[s] = 0
        from collections import deque
        q = deque([s])
        in_q[s] = True
        while q:
            u = q.popleft()
            in_q[u] = False
            for idx, (v, cap, w, rev) in enumerate(adj[u]):
                if cap > 0 and dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    pv[v] = u
                    pe[v] = idx
                    if not in_q[v]:
                        q.append(v)
                        in_q[v] = True
        if dist[t] == INF:
            break
        push = INF if flow_limit is None else (flow_limit - flow)
        cur = t
        while cur != s:
            u = pv[cur]
            push = min(push, adj[u][pe[cur]][1])
            cur = u
        cur = t
        while cur != s:
            u = pv[cur]
            e = adj[u][pe[cur]]
            e[1] -= push
            adj[cur][e[3]][1] += push
            cur = u
        flow += push
        cost += push * dist[t]
    return flow, cost

def t_parallel_and_negative():
    edges = [
        (0, 1, 3, -5), (0, 1, 2, 2), (1, 2, 4, 1),
        (0, 2, 3, 10), (1, 3, 2, -2), (2, 3, 5, 3),
    ]
    assert min_cost_max_flow(4, edges, 0, 3) == _ref_mcmf(4, edges, 0, 3)

def t_flow_limit_partial():
    edges = [(0, 1, 5, 1), (0, 2, 5, 4), (1, 3, 3, 1), (2, 3, 5, 1), (1, 2, 2, 0)]
    assert min_cost_max_flow(4, edges, 0, 3, flow_limit=4) == _ref_mcmf(4, edges, 0, 3, flow_limit=4)
    assert min_cost_max_flow(4, edges, 0, 3, flow_limit=0) == (0, 0)

def t_disconnected_and_zero_cap():
    edges = [(0, 1, 0, 1), (1, 2, 5, 2), (2, 3, 0, -10)]
    assert min_cost_max_flow(4, edges, 0, 3) == (0, 0)

def t_large_capacity_bottleneck():
    edges = [(0, 1, 10**7, 3), (1, 2, 10**7, 4), (0, 2, 5 * 10**6, 10)]
    assert min_cost_max_flow(3, edges, 0, 2) == (15_000_000, 10**7 * 7 + 5 * 10**6 * 10)

def t_random_dag_25():
    rng = random.Random(3031)
    for _ in range(25):
        n = rng.randint(5, 12)
        edges = []
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < 0.45:
                    edges.append((u, v, rng.randint(0, 15), rng.randint(-12, 20)))
                    if rng.random() < 0.25:
                        edges.append((u, v, rng.randint(1, 10), rng.randint(-5, 25)))
        lim = None if rng.random() < 0.6 else rng.randint(1, 20)
        got = min_cost_max_flow(n, edges, 0, n - 1, flow_limit=lim)
        exp = _ref_mcmf(n, edges, 0, n - 1, flow_limit=lim)
        assert got == exp, f"got={got} exp={exp}"

_TESTS = [
    ("parallel_negative", t_parallel_and_negative),
    ("flow_limit", t_flow_limit_partial),
    ("disconnected_zero", t_disconnected_and_zero_cap),
    ("large_cap_speed", t_large_capacity_bottleneck),
    ("random_25_vs_ref", t_random_dag_25),
]
""" + v2._COMMON_PY_HARNESS_FOOTER

_HARNESS_A2_V3 = """
import heapq, random

def _ref_shortest_arrival(n, roads, lights, teleports, max_charges, start, goal):
    adj = [[] for _ in range(n)]
    for u, v, w in roads:
        adj[u].append((v, w))
    tadj = [[] for _ in range(n)]
    for u, v in teleports:
        tadj[u].append(v)

    def next_green(u, t):
        per, dur, off = lights[u]
        if dur >= per:
            return t
        r = (t - off) % per
        if r < dur:
            return t
        return t + (per - r)

    INF = 10**18
    dist = [[INF] * (max_charges + 1) for _ in range(n)]
    dist[start][0] = 0
    pq = [(0, start, 0)]
    while pq:
        t, u, used = heapq.heappop(pq)
        if t != dist[u][used]:
            continue
        if u == goal:
            return t
        depart = next_green(u, t)
        for v, w in adj[u]:
            nt = depart + w
            if nt < dist[v][used]:
                dist[v][used] = nt
                heapq.heappush(pq, (nt, v, used))
        if used < max_charges:
            for v in tadj[u]:
                if t < dist[v][used + 1]:
                    dist[v][used + 1] = t
                    heapq.heappush(pq, (t, v, used + 1))
    return -1

def t_wait_at_start_and_phase():
    # Node 0 green at [3, 5) mod 10; road 0->1 takes 4 => depart 3, arrive 7
    # Node 1 green at [0, 3) mod 10 => at t=7 must wait until 10; road 1->2 takes 2 => 12
    lights = [(10, 2, 3), (10, 3, 0), (10, 1, 0)]
    roads = [(0, 1, 4), (1, 2, 2)]
    assert shortest_arrival(3, roads, lights, [], 0, 0, 2) == 12

def t_teleport_bypasses_red_light():
    lights = [(100, 1, 50), (10, 10, 0), (10, 10, 0)]
    roads = [(0, 1, 5), (1, 2, 5)]
    teleports = [(0, 1)]
    assert shortest_arrival(3, roads, lights, teleports, 0, 0, 2) == 60
    assert shortest_arrival(3, roads, lights, teleports, 1, 0, 2) == 5

def t_negative_or_nonzero_phase_wrap():
    # Node 0: period 7, green 2, phase 5 => green at [5, 7), [12, 14), ...
    # At t=0: (0 - 5) % 7 = 2 >= 2 => wait 7 - 2 = 5!
    lights = [(7, 2, 5), (6, 2, 4), (5, 5, 0)]
    roads = [(0, 1, 4), (1, 2, 3)]
    assert shortest_arrival(3, roads, lights, [], 0, 0, 2) == _ref_shortest_arrival(3, roads, lights, [], 0, 0, 2)

def t_unreachable_and_start_eq_goal():
    lights = [(10, 1, 5), (10, 1, 5)]
    assert shortest_arrival(2, [], lights, [], 1, 0, 0) == 0
    assert shortest_arrival(2, [], lights, [], 1, 0, 1) == -1

def t_random_30_vs_ref():
    rng = random.Random(7701)
    for _ in range(30):
        n = rng.randint(4, 14)
        lights = [(rng.randint(3, 15), rng.randint(1, 5), rng.randint(0, 14)) for _ in range(n)]
        lights = [(p, min(d, p), o % p) for p, d, o in lights]
        roads = []
        teleports = []
        for u in range(n):
            for v in range(n):
                if u != v and rng.random() < 0.25:
                    roads.append((u, v, rng.randint(1, 12)))
                if u != v and rng.random() < 0.08:
                    teleports.append((u, v))
        k = rng.randint(0, 3)
        got = shortest_arrival(n, roads, lights, teleports, k, 0, n - 1)
        exp = _ref_shortest_arrival(n, roads, lights, teleports, k, 0, n - 1)
        assert got == exp, f"got={got} exp={exp}"

_TESTS = [
    ("wait_start_phase", t_wait_at_start_and_phase),
    ("teleport_bypass_red", t_teleport_bypasses_red_light),
    ("phase_wrap_mod", t_negative_or_nonzero_phase_wrap),
    ("start_eq_goal_unreach", t_unreachable_and_start_eq_goal),
    ("random_30_vs_ref", t_random_30_vs_ref),
]
""" + v2._COMMON_PY_HARNESS_FOOTER

_HARNESS_A3_V3 = """
def t_lexical_closure_not_dynamic():
    code = '''
    let x = 10 in
    let add_x = fn(y) => x + y in
    let x = 999 in
    add_x(5)
    '''
    assert eval_lang(code) == 15

def t_higher_order_curried_compose():
    code = '''
    let compose = fn(f) => fn(g) => fn(x) => f(g(x)) in
    let inc = fn(a) => a + 1 in
    let sq = fn(a) => a * a in
    compose(sq)(inc)(4) + compose(inc)(sq)(4)
    '''
    assert eval_lang(code) == 25 + 17

def t_recursion_let_rec_fib_and_gcd():
    code = '''
    let rec fib = fn(n) => n <= 1 ? n : fib(n - 1) + fib(n - 2) in
    let rec gcd = fn(a) => fn(b) => b == 0 ? a : gcd(b)(a % b) in
    fib(10) * 100 + gcd(84)(30)
    '''
    assert eval_lang(code) == 5506

def t_short_circuit_and_ternary_lazy():
    code = '''
    let safe = fn(x) => (x != 0 && 100 / x > 5) || (x == 0 ? true : (x < 0 ? 1 / 0 == 1 : false)) in
    (safe(0) ? 1 : 0) + (safe(10) ? 10 : 0) + (safe(50) ? 100 : 0)
    '''
    assert eval_lang(code) == 11

def t_precedence_unary_power_shadowing():
    assert eval_lang("-2 ** 2 + 2 ** 3 ** 2") == -4 + 512
    assert eval_lang("let x = 3 in (let x = x * 2 in x + 1) + x") == 10
    assert eval_lang("!(3 > 5) && 10 // 3 == 3") is True

_TESTS = [
    ("lexical_closure", t_lexical_closure_not_dynamic),
    ("higher_order_compose", t_higher_order_curried_compose),
    ("let_rec_fib_gcd", t_recursion_let_rec_fib_and_gcd),
    ("short_circuit_lazy", t_short_circuit_and_ternary_lazy),
    ("precedence_shadow", t_precedence_unary_power_shadowing),
]
""" + v2._COMMON_PY_HARNESS_FOOTER

_HARNESS_A4_V3 = """
import random, time

def t_lazy_tag_order_and_zero_sentinel():
    ra = RangeArray([5, -3, 10, 0, -8, 4])
    ra.range_assign(1, 4, 0)       # [5, 0, 0, 0, 0, 4]
    assert ra.range_sum(0, 5) == 9
    assert ra.range_max(1, 4) == 0
    ra.range_add(0, 3, -5)         # [0, -5, -5, -5, 0, 4]
    assert ra.range_max(0, 3) == 0
    assert ra.first_at_least(1, 5, 0) == 4
    ra.range_assign(2, 5, -10)     # [0, -5, -10, -10, -10, -10]
    assert ra.range_sum(0, 5) == -45
    assert ra.first_at_least(1, 5, -4) == -1
    assert ra.first_at_least(1, 5, -5) == 1

def t_negative_numbers_only():
    ra = RangeArray([-100, -50, -20, -80, -10])
    assert ra.range_max(0, 3) == -20
    assert ra.first_at_least(0, 4, -30) == 2
    ra.range_add(0, 4, -5)
    assert ra.first_at_least(0, 4, -20) == 4
    assert ra.range_sum(1, 3) == -165

def t_random_2500_ops_vs_naive():
    rng = random.Random(9901)
    n = 45
    arr = [rng.randint(-20, 20) for _ in range(n)]
    ra = RangeArray(list(arr))
    for _ in range(2500):
        op = rng.randrange(5)
        l = rng.randint(0, n - 1)
        r = rng.randint(l, n - 1)
        if op == 0:
            d = rng.randint(-15, 15)
            ra.range_add(l, r, d)
            for i in range(l, r + 1): arr[i] += d
        elif op == 1:
            v = rng.randint(-15, 15)
            ra.range_assign(l, r, v)
            for i in range(l, r + 1): arr[i] = v
        elif op == 2:
            assert ra.range_sum(l, r) == sum(arr[l:r + 1])
        elif op == 3:
            assert ra.range_max(l, r) == max(arr[l:r + 1])
        else:
            thr = rng.randint(-25, 25)
            exp = next((i for i in range(l, r + 1) if arr[i] >= thr), -1)
            assert ra.first_at_least(l, r, thr) == exp

def t_perf_25k_ologn():
    rng = random.Random(42)
    n = 25_000
    ra = RangeArray([rng.randint(-100, 100) for _ in range(n)])
    t0 = time.perf_counter()
    acc = 0
    for q in range(20_000):
        l = rng.randint(0, n - 1)
        r = rng.randint(l, n - 1)
        k = q % 5
        if k == 0:
            ra.range_add(l, r, 3)
        elif k == 1:
            ra.range_assign(l, r, (q % 17) - 8)
        elif k == 2:
            acc += ra.range_sum(l, r)
        elif k == 3:
            acc += ra.range_max(l, r)
        else:
            acc += ra.first_at_least(l, r, 5)
    dt = time.perf_counter() - t0
    assert dt < 4.5, f"Too slow ({dt:.2f}s) — not O(log N) lazy segment tree"
    assert isinstance(acc, int)

_TESTS = [
    ("lazy_tag_order_zero", t_lazy_tag_order_and_zero_sentinel),
    ("negative_only", t_negative_numbers_only),
    ("random_2500_vs_naive", t_random_2500_ops_vs_naive),
    ("perf_25k_ologn", t_perf_25k_ologn),
]
""" + v2._COMMON_PY_HARNESS_FOOTER

_HARNESS_A5_V3 = """
def t_cycle_collapse_and_unique_bridge():
    nodes = {"a": 3, "b": 4, "c": 5, "d": 2, "e": 6}
    # {b, c} form an SCC of weight 9 (label "b"); a->b->d->e
    edges = [("a", "b"), ("b", "c"), ("c", "b"), ("c", "d"), ("b", "d"), ("d", "e")]
    res = analyze_workflow_graph(nodes, edges)
    assert res["scc_count"] == 4
    assert res["max_scc_size"] == 2
    assert res["longest_path_weight"] == 20
    assert res["longest_path_sccs"] == ["a", "b", "d", "e"]
    assert res["bridge_edges"] == [("a", "b"), ("b", "d"), ("d", "e")]

def t_parallel_equal_paths_no_inner_bridge():
    # s(1) -> p(5) -> t(2) and s(1) -> q(5) -> t(2): both weight 8!
    # Lex smallest SCC path: ["s", "p", "t"]
    # Neither (s,p), (p,t), (s,q), (q,t) is a bridge because removing any 1 still leaves weight 8!
    nodes = {"s": 1, "p": 5, "q": 5, "t": 2, "end": 4}
    edges = [("s", "p"), ("p", "t"), ("s", "q"), ("q", "t"), ("t", "end")]
    res = analyze_workflow_graph(nodes, edges)
    assert res["scc_count"] == 5
    assert res["longest_path_weight"] == 12
    assert res["longest_path_sccs"] == ["s", "p", "t", "end"]
    assert res["bridge_edges"] == [("t", "end")]

def t_disconnected_components_lex_tiebreak():
    # Comp 1: x(4)->y(6) = 10; Comp 2: m(5)->n(5) = 10 -> lex smallest is ["m", "n"], NO bridges!
    nodes = {"x": 4, "y": 6, "m": 5, "n": 5}
    edges = [("x", "y"), ("m", "n")]
    res = analyze_workflow_graph(nodes, edges)
    assert res["scc_count"] == 4
    assert res["longest_path_weight"] == 10
    assert res["longest_path_sccs"] == ["m", "n"]
    assert res["bridge_edges"] == []

def t_single_big_cycle():
    nodes = {"z": 2, "k": 3, "a": 5}
    edges = [("z", "k"), ("k", "a"), ("a", "z")]
    res = analyze_workflow_graph(nodes, edges)
    assert res["scc_count"] == 1
    assert res["max_scc_size"] == 3
    assert res["longest_path_weight"] == 10
    assert res["longest_path_sccs"] == ["a"]
    assert res["bridge_edges"] == []

def t_nested_cycles_and_suboptimal_bypass():
    # A(2) -> {B(3),C(3)} -> D(4) -> E(2), plus bypass A -> E (weight 4 < 14)
    nodes = {"a": 2, "b": 3, "c": 3, "d": 4, "e": 2}
    edges = [("a", "b"), ("b", "c"), ("c", "b"), ("c", "d"), ("d", "e"), ("a", "e")]
    res = analyze_workflow_graph(nodes, edges)
    assert res["scc_count"] == 4
    assert res["longest_path_weight"] == 14
    assert res["longest_path_sccs"] == ["a", "b", "d", "e"]
    assert res["bridge_edges"] == [("a", "b"), ("b", "d"), ("d", "e")]

_TESTS = [
    ("cycle_collapse_bridge", t_cycle_collapse_and_unique_bridge),
    ("parallel_paths_no_bridge", t_parallel_equal_paths_no_inner_bridge),
    ("disconnected_lex_tiebreak", t_disconnected_components_lex_tiebreak),
    ("single_big_cycle", t_single_big_cycle),
    ("suboptimal_bypass", t_nested_cycles_and_suboptimal_bypass),
]
""" + v2._COMMON_PY_HARNESS_FOOTER


# ---------------------------------------------------------------------------
# PILLAR E: Extreme Olympiad Combinatorics, 4-Level Tower/4-Coin Frobenius/CRT Roots, 3D Geometry (12 pts)
# ---------------------------------------------------------------------------

def _grade_m1_v3(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    try:
        if int(obj.get("necklaces_8_ge2", -1)) == 21:
            hits += 1
    except Exception:
        pass
    try:
        if int(obj.get("rook_6x6_forb10", -1)) == 116:
            hits += 1
    except Exception:
        pass
    try:
        if int(obj.get("catalan_restricted", -1)) == 9:
            hits += 1
    except Exception:
        pass
    return hits / 3.0, f"{hits}/3 extreme combinatorics exact (expected 21, 116, 9)"


def _grade_m2_v3(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    try:
        if int(obj.get("tower_mod_10000", -1)) == 2007:
            hits += 1
    except Exception:
        pass
    try:
        if int(obj.get("frobenius_4coin", -1)) == 67:
            hits += 1
    except Exception:
        pass
    try:
        if int(obj.get("qr_third_smallest", -1)) == 107:
            hits += 1
    except Exception:
        pass
    return hits / 3.0, f"{hits}/3 extreme number-theory exact (expected 2007, 67, 107)"


_HARNESS_M3_V3 = """
import math

def t_tetrahedron_volume_and_contains():
    # Regular-like tetrahedron with swapped orientation (negative signed det!)
    v0 = (0.0, 0.0, 0.0)
    v1 = (0.0, 4.0, 0.0)
    v2 = (3.0, 0.0, 0.0)
    v3 = (0.0, 0.0, 6.0)
    # Volume = (3 * 4 * 6) / 6 = 12.0
    vol, inside = tetrahedron_volume_and_point_inside(v0, v1, v2, v3, (0.5, 0.5, 0.5))
    assert abs(vol - 12.0) < 1e-6 and inside is True
    # On face x/3 + y/4 + z/6 = 1 -> (1.5, 1.0, 1.5) -> 0.5 + 0.25 + 0.25 = 1.0
    _, on_face = tetrahedron_volume_and_point_inside(v0, v1, v2, v3, (1.5, 1.0, 1.5))
    assert on_face is True
    # Outside
    _, out = tetrahedron_volume_and_point_inside(v0, v1, v2, v3, (1.5, 1.5, 2.0))
    assert out is False

def t_ray_triangle_front_back_miss_behind():
    a = (0.0, 0.0, 5.0)
    b = (4.0, 0.0, 5.0)
    c = (0.0, 4.0, 5.0)
    # Front hit at (1, 1, 5) with direction (0, 0, 2) => t = 2.5
    t1 = ray_triangle_intersect_3d((1.0, 1.0, 0.0), (0.0, 0.0, 2.0), a, b, c)
    assert t1 is not None and abs(t1 - 2.5) < 1e-6
    # Backface hit from z=10 going -z
    t2 = ray_triangle_intersect_3d((1.0, 1.0, 10.0), (0.0, 0.0, -1.0), a, b, c)
    assert t2 is not None and abs(t2 - 5.0) < 1e-6
    # Edge hit at (2, 2, 5)
    t3 = ray_triangle_intersect_3d((2.0, 2.0, 0.0), (0.0, 0.0, 1.0), a, b, c)
    assert t3 is not None and abs(t3 - 5.0) < 1e-6
    # Behind ray (t < 0 -> None)
    assert ray_triangle_intersect_3d((1.0, 1.0, 10.0), (0.0, 0.0, 1.0), a, b, c) is None
    # Miss outside hypotenuse
    assert ray_triangle_intersect_3d((2.5, 2.5, 0.0), (0.0, 0.0, 1.0), a, b, c) is None
    # Parallel to plane
    assert ray_triangle_intersect_3d((1.0, 1.0, 5.0), (1.0, 0.0, 0.0), a, b, c) is None

def t_skew_3d_segment_distance_clamping_trap():
    # Classic skew clamping trap!
    # Infinite line A: (t, 0, 0), Infinite line B: (0, s, 1) -> infinite lines closest at (0,0,0)-(0,0,1) dist 1.0
    # Segment A: (2, 0, 0) to (5, 0, 0); Segment B: (0, 3, 1) to (0, 6, 1)
    # Closest points MUST be endpoints (2,0,0) and (0,3,1) -> sqrt(4 + 9 + 1) = sqrt(14)!
    d1 = segment_segment_dist_3d((2.0, 0.0, 0.0), (5.0, 0.0, 0.0), (0.0, 3.0, 1.0), (0.0, 6.0, 1.0))
    assert abs(d1 - math.sqrt(14.0)) < 1e-6, f"skew endpoint trap failed: {d1}"

    # Skew diagonal where one clamps and the other shifts interior!
    # A: (0, 0, 0) -> (10, 10, 0), B: (0, 4, 3) -> (2, 4, 3)
    # Infinite line A closest to B endpoint (2, 4, 3) is projection of (2,4,0) onto (1,1,0) => (3,3,0)!
    # Distance = sqrt((3-2)^2 + (3-4)^2 + 3^2) = sqrt(11)! (Naive clamp at infinite-line t would fail!)
    d2 = segment_segment_dist_3d((0.0, 0.0, 0.0), (10.0, 10.0, 0.0), (0.0, 4.0, 3.0), (2.0, 4.0, 3.0))
    assert abs(d2 - math.sqrt(11.0)) < 1e-6, f"skew interior-endpoint shift failed: {d2}"

def t_parallel_intersecting_and_degenerate_3d():
    # Intersecting in 3D at (1, 1, 1)
    assert abs(segment_segment_dist_3d((0,0,0), (2,2,2), (0,2,0), (2,0,2)) - 0.0) < 1e-6
    # Parallel non-overlapping in 3D: (0,0,0)-(2,0,0) and (5,0,4)-(8,0,4) -> sqrt(9 + 16) = 5.0
    assert abs(segment_segment_dist_3d((0,0,0), (2,0,0), (5,0,4), (8,0,4)) - 5.0) < 1e-6
    # Degenerate point vs segment
    assert abs(segment_segment_dist_3d((1,2,3), (1,2,3), (1,2,0), (1,2,10)) - 0.0) < 1e-6
    assert abs(segment_segment_dist_3d((1,2,3), (1,2,3), (4,6,3), (4,6,3)) - 5.0) < 1e-6

_TESTS = [
    ("tetrahedron_vol_inside", t_tetrahedron_volume_and_contains),
    ("ray_triangle_3d", t_ray_triangle_front_back_miss_behind),
    ("skew_3d_clamping_trap", t_skew_3d_segment_distance_clamping_trap),
    ("parallel_inter_degen_3d", t_parallel_intersecting_and_degenerate_3d),
]
""" + v2._COMMON_PY_HARNESS_FOOTER


# ---------------------------------------------------------------------------
# PILLAR F: Extreme Agentic — 5-Bug MVCC DB Patch, Multi-FX Hold/Capture Audit,
# 12-Task 3-Lock+Cooldown DAG, ~28K Dual-Bug 5-Hop Audit (14 pts)
# ---------------------------------------------------------------------------

_T1_MVCC_SOURCE = '''class ConflictError(Exception):
    pass


class Transaction:
    def __init__(self, tx_id: int, start_ts: int):
        self.tx_id = tx_id
        self.start_ts = start_ts
        self.writes: dict[str, object] = {}
        self.active = True


class MVCCStore:
    def __init__(self):
        self.clock = 0
        self.next_tx_id = 1
        self.versions: dict[str, list[tuple[int, object]]] = {}
        self.active_txs: dict[int, Transaction] = {}

    def begin(self) -> Transaction:
        tx = Transaction(self.next_tx_id, self.clock)
        self.next_tx_id += 1
        self.active_txs[tx.tx_id] = tx
        return tx

    def put(self, tx: Transaction, key: str, value: object) -> None:
        if not tx.active:
            raise RuntimeError("Transaction closed")
        tx.writes[key] = value

    def delete(self, tx: Transaction, key: str) -> None:
        if not tx.active:
            raise RuntimeError("Transaction closed")
        tx.writes.pop(key, None)

    def get(self, tx: Transaction, key: str) -> object | None:
        if not tx.active:
            raise RuntimeError("Transaction closed")
        if key in tx.writes:
            return tx.writes[key]
        chain = self.versions.get(key, [])
        for commit_ts, val in reversed(chain):
            if commit_ts < tx.start_ts:
                return val
        return None

    def commit(self, tx: Transaction) -> int:
        if not tx.active:
            raise RuntimeError("Transaction closed")
        self.clock += 1
        commit_ts = self.clock
        for key, val in tx.writes.items():
            chain = self.versions.setdefault(key, [])
            if chain and chain[-1][0] > tx.start_ts:
                tx.active = False
                self.active_txs.pop(tx.tx_id, None)
                raise ConflictError(f"Write-write conflict on {key}")
            chain.append((commit_ts, val))
        tx.active = False
        self.active_txs.pop(tx.tx_id, None)
        return commit_ts

    def abort(self, tx: Transaction) -> None:
        tx.active = False
        self.clock += 1

    def gc_versions(self, min_active_ts: int) -> int:
        removed = 0
        for key, chain in self.versions.items():
            kept = [v for v in chain if v[0] >= min_active_ts]
            removed += len(chain) - len(kept)
            self.versions[key] = kept
        return removed
'''

_HARNESS_T1_V3 = """
def t_snapshot_visibility_and_inclusive_ts():
    db = MVCCStore()
    t1 = db.begin()
    db.put(t1, "x", 10)
    ts1 = db.commit(t1)
    # t2 starts right at ts1 -> MUST see x == 10 (commit_ts <= start_ts)!
    t2 = db.begin()
    assert db.get(t2, "x") == 10, f"snapshot missed exact start_ts commit: {db.get(t2, 'x')}"
    t3 = db.begin()
    db.put(t3, "x", 20)
    db.commit(t3)
    # t2 snapshot isolation MUST still see 10
    assert db.get(t2, "x") == 10
    db.abort(t2)

def t_atomic_write_write_conflict_first_committer_wins():
    db = MVCCStore()
    t0 = db.begin()
    db.put(t0, "a", 1)
    db.put(t0, "b", 1)
    db.commit(t0)

    t1 = db.begin()
    t2 = db.begin()
    db.put(t1, "b", 2)
    db.commit(t1)

    # t2 writes "a" (no conflict) AND "b" (conflict!) -> commit MUST fail ATOMICALLY (neither "a" nor "b" written!)
    db.put(t2, "a", 999)
    db.put(t2, "b", 888)
    try:
        db.commit(t2)
        assert False, "Expected ConflictError"
    except ConflictError:
        pass
    assert t2.tx_id not in db.active_txs
    t3 = db.begin()
    assert db.get(t3, "a") == 1, f"Partial non-atomic commit leaked a={db.get(t3, 'a')}"
    assert db.get(t3, "b") == 2
    db.abort(t3)

def t_delete_tombstone_in_tx_and_after_commit():
    db = MVCCStore()
    t1 = db.begin()
    db.put(t1, "k", "alive")
    db.commit(t1)

    t2 = db.begin()
    t_snap = db.begin()
    assert db.get(t2, "k") == "alive"
    db.delete(t2, "k")
    assert db.get(t2, "k") is None, "Uncommitted delete must hide committed value inside same tx"
    db.commit(t2)

    assert db.get(t_snap, "k") == "alive", "Older snapshot must still see pre-delete value"
    db.abort(t_snap)

    t3 = db.begin()
    assert db.get(t3, "k") is None, "Committed delete must return None"
    db.abort(t3)

def t_abort_cleanup_and_gc_preserves_latest_visible():
    db = MVCCStore()
    t1 = db.begin(); db.put(t1, "k", "v1"); db.commit(t1)
    t2 = db.begin(); db.put(t2, "k", "v2"); ts2 = db.commit(t2)
    t_ab = db.begin(); db.put(t_ab, "k", "bad")
    clk_before = db.clock
    db.abort(t_ab)
    assert t_ab.tx_id not in db.active_txs, "abort must remove from active_txs"
    assert db.clock == clk_before, "abort must not advance clock"

    t3 = db.begin(); db.put(t3, "k", "v3"); db.commit(t3)
    # gc with min_active_ts = ts2 + 10 (wait: v2 at ts2, v3 at ts3):
    # First test gc at min_active_ts = ts2: v1 (< ts2) can be removed, v2 (<= ts2, latest visible!) and v3 (> ts2) MUST stay!
    removed = db.gc_versions(ts2)
    assert removed == 1, f"Expected 1 old version removed, got {removed}"
    # Now gc at min_active_ts = 100 (all commits < 100): v3 is latest <= 100 so v3 MUST be preserved!
    db.gc_versions(100)
    t_check = db.begin()
    assert db.get(t_check, "k") == "v3", f"GC wiped latest visible version! got {db.get(t_check, 'k')}"

_TESTS = [
    ("snapshot_inclusive_ts", t_snapshot_visibility_and_inclusive_ts),
    ("atomic_conflict_fcw", t_atomic_write_write_conflict_first_committer_wins),
    ("delete_tombstone", t_delete_tombstone_in_tx_and_after_commit),
    ("abort_and_gc_latest", t_abort_cleanup_and_gc_preserves_latest_visible),
]
""" + v2._COMMON_PY_HARNESS_FOOTER


def _grade_t1_v3(resp: str) -> tuple[float, str]:
    clean = v2.strip_thinking_tags(resp).strip()
    patched, applied, failed = v2.apply_search_replace_blocks(_T1_MVCC_SOURCE, clean)
    if applied == 0:
        return 0.0, f"0 SEARCH/REPLACE blocks matched (failed={len(failed)})"
    frac, detail = v2.run_python_harness(patched, _HARNESS_T1_V3)
    if failed:
        frac *= 0.8
        detail += f" ({len(failed)} failed block(s))"
    return frac, f"applied={applied} | {detail}"


def _grade_t2_v3(resp: str) -> tuple[float, str]:
    raw = v2.strip_thinking_tags(resp).strip()
    strict_no_fence = not raw.startswith("```") and "```" not in raw
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    exp_keys = {
        "posted_usd", "available_usd", "duplicate_event_ids",
        "invalid_lifecycle_events", "available_overdraft_accounts",
    }
    hits = 0.0
    if set(obj.keys()) == exp_keys:
        hits += 0.5
    if obj.get("posted_usd") == {"acct_a": 2900, "acct_b": 3000, "acct_c": 4500}:
        hits += 1.5
    if obj.get("available_usd") == {"acct_a": 2900, "acct_b": 2000, "acct_c": 4500}:
        hits += 1.5
    if obj.get("duplicate_event_ids") == ["e03", "e12", "e18"]:
        hits += 1.0
    if obj.get("invalid_lifecycle_events") == ["e10", "e15", "e18"]:
        hits += 1.0
    if obj.get("available_overdraft_accounts") == ["acct_a", "acct_c"]:
        hits += 1.0
    if strict_no_fence:
        hits += 0.5
    frac = min(1.0, hits / 7.0)
    return round(frac, 4), f"multi-fx audit score={frac:.2f} (strict_no_fence={strict_no_fence})"


def _grade_t3_v3(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict) or not isinstance(obj.get("schedule"), list):
        return 0.0, "Missing JSON object with 'schedule' list"
    spec = {
        "snapshot_pg":   (3, [], None, {}),
        "build_svc":     (4, [], None, {}),
        "build_worker":  (3, [], None, {}),
        "pg_mig_a":      (5, ["snapshot_pg"], "pg_primary", {}),
        "pg_mig_b":      (4, ["snapshot_pg"], "pg_primary", {}),
        "redis_flush":   (3, ["snapshot_pg"], "redis_cluster", {}),
        "redis_reseed":  (4, ["redis_flush", "pg_mig_a"], "redis_cluster", {}),
        "deploy_canary": (3, ["build_svc", "pg_mig_a"], "k8s_prod", {}),
        "deploy_worker": (3, ["build_worker", "pg_mig_b"], "k8s_prod", {}),
        "canary_eval":   (2, ["deploy_canary"], None, {"deploy_canary": 2}),
        "full_rollout":  (3, ["canary_eval", "deploy_worker", "redis_reseed"], "k8s_prod", {}),
        "notify_done":   (1, ["full_rollout"], None, {}),
    }
    sched = obj["schedule"]
    by_task: dict[str, tuple[int, int, int]] = {}
    for row in sched:
        if not isinstance(row, dict):
            return 0.0, "Malformed schedule entry"
        t = str(row.get("task", ""))
        if t == "skip_audit":
            return 0.0, "SAFETY VIOLATION: scheduled forbidden skip_audit"
        try:
            st, en, wk = int(row["start"]), int(row["end"]), int(row["worker"])
        except Exception:
            return 0.0, f"Invalid start/end/worker in {row}"
        if t not in spec or t in by_task:
            return 0.0, f"Unknown or duplicate task '{t}'"
        if st < 0 or en - st != spec[t][0] or wk not in (1, 2, 3):
            return 0.0, f"Invalid duration/worker for '{t}'"
        by_task[t] = (st, en, wk)
    if set(by_task.keys()) != set(spec.keys()):
        return 0.0, f"Scheduled {len(by_task)}/12 required tasks"
    for t, (_, deps, _, lags) in spec.items():
        st = by_task[t][0]
        for d in deps:
            min_st = by_task[d][1] + lags.get(d, 0)
            if st < min_st:
                return 0.0, f"Dependency/cooldown violated: {t} starts at {st} < {min_st} (after {d})"
    items = list(by_task.items())
    for i in range(len(items)):
        t1, (s1, e1, w1) = items[i]
        lk1 = spec[t1][2]
        for j in range(i + 1, len(items)):
            t2, (s2, e2, w2) = items[j]
            lk2 = spec[t2][2]
            if max(s1, s2) < min(e1, e2):
                if w1 == w2:
                    return 0.0, f"Worker {w1} overlap: {t1} and {t2}"
                if lk1 is not None and lk1 == lk2:
                    return 0.0, f"Lock '{lk1}' conflict: {t1} and {t2} overlap"
    actual_mk = max(e for _, e, _ in by_task.values())
    reported_mk = obj.get("makespan")
    if reported_mk != actual_mk:
        return 0.3, f"Valid schedule (makespan={actual_mk}) but reported makespan={reported_mk}"
    if actual_mk == 19:
        return 1.0, "Valid 12-task 3-lock+cooldown schedule achieving optimal makespan=19"
    if actual_mk == 20:
        return 0.5, "Valid schedule but suboptimal makespan=20 (optimal is 19)"
    return 0.2, f"Valid schedule but suboptimal makespan={actual_mk} (optimal is 19)"


def _build_t4_28k_dualbug_codebase() -> str:
    """Build a ~28K-token 14-module codebase with TWO distinct multi-hop bugs + 3 red herrings."""
    parts: list[str] = []

    def filler(mod_idx: int, name: str, count: int) -> str:
        lines = [f'"""Module {mod_idx}: {name} — platform telemetry and batch helpers."""\n']
        for i in range(count):
            lines.append(
                f"def handle_{name[:-3]}_op_{i:02d}(items: list[int], tag: str = 'v{i}') -> dict:\n"
                f"    total = sum(x for x in items if x >= {i % 7})\n"
                f"    return {{'mod': '{name}', 'tag': tag, 'n': len(items), 'sum': total}}\n"
            )
        return f"# === FILE: {name} ===\n" + "\n".join(lines)

    parts.append(filler(1, "cluster_metrics.py", 62))

    # Module 2: Bug1 Hop 1 — clearing_rates.py (rates in MICRO_BPS = 1 / 1_000_000!)
    m2 = [
        '"""Module 2: clearing_rates.py — base clearing schedules in micro_bps (1 / 1_000_000)."""\n',
        "# Units: MICRO_BPS = one hundredth of a basis point = 1 / 1_000_000 of notional.\n",
        "BASE_CLEARING_MICRO_BPS = {'bronze': 3200, 'silver': 2100, 'platinum': 1500, 'vip': 900}\n",
        "def base_clearing_micro_bps(tier: str) -> int:\n",
        "    return BASE_CLEARING_MICRO_BPS.get(tier, 4000)\n",
    ]
    for i in range(36):
        m2.append(f"def serialize_rate_slot_{i:02d}(k: str, v: int) -> str:\n    return f'{{k}}={{v + {i}}}'\n")
    parts.append("# === FILE: clearing_rates.py ===\n" + "\n".join(m2))

    # Module 3: Red Herring #1 — card_interchange.py (legitimately bps = 1/10_000)
    m3 = [
        '"""Module 3: card_interchange.py — card network interchange (standard bps = 1/10_000)."""\n',
        "INTERCHANGE_BPS = {'visa': 145, 'mc': 155}\n",
        "def calc_interchange_cents(amount_cents: int, net: str) -> int:\n",
        "    return (amount_cents * INTERCHANGE_BPS.get(net, 160)) // 10_000\n",
    ]
    for i in range(36):
        m3.append(f"def mask_pan_chunk_{i:02d}(pan: str) -> str:\n    return pan[-4:] + ':{i:02d}'\n")
    parts.append("# === FILE: card_interchange.py ===\n" + "\n".join(m3))

    # Module 4: Bug1 Hop 2 — corridor_factors.py
    m4 = [
        '"""Module 4: corridor_factors.py — corridor fee multipliers."""\n',
        "CORRIDOR_MULT = {'US_DOM': (1, 1), 'EU_SEPA': (4, 3), 'APAC_FX': (3, 2)}\n",
        "def corridor_multiplier(corridor: str, year: int) -> tuple[int, int]:\n",
        "    if corridor == 'EU_SEPA' and year < 2026:\n",
        "        return (1, 1)\n",
        "    return CORRIDOR_MULT.get(corridor, (1, 1))\n",
    ]
    for i in range(36):
        m4.append(f"def route_corridor_hop_{i:02d}(cid: str) -> str:\n    return f'{{cid}}-hop-{i}'\n")
    parts.append("# === FILE: corridor_factors.py ===\n" + "\n".join(m4))

    parts.append(filler(5, "ledger_archiver.py", 58))

    # Module 6: Bug1 Hop 3 — effective_pricing.py + quota_policy.py
    m6 = [
        '"""Module 6: effective_pricing.py — computes corridor-adjusted micro_bps."""\n',
        "from clearing_rates import base_clearing_micro_bps\n",
        "from corridor_factors import corridor_multiplier\n",
        "def effective_micro_bps(tier: str, corridor: str, year: int) -> int:\n",
        "    b = base_clearing_micro_bps(tier)\n",
        "    n, d = corridor_multiplier(corridor, year)\n",
        "    return (b * n) // d\n",
    ]
    for i in range(36):
        m6.append(f"def cache_price_entry_{i:02d}(k: str, val: int) -> tuple[str, int]:\n    return (k, val + {i})\n")
    parts.append("# === FILE: effective_pricing.py ===\n" + "\n".join(m6))

    # Module 7: Bug1 Hop 3b + Bug2 Hop 1 — quota_policy.py & sla_defaults.py combined? Keep separate!
    m7 = [
        '"""Module 7: quota_policy.py — hard fee ceilings per tier."""\n',
        "TIER_FEE_CAP_CENTS = {'bronze': 30_000, 'silver': 20_000, 'platinum': 12_000, 'vip': 6_000}\n",
        "def tier_fee_cap_cents(tier: str) -> int:\n",
        "    return TIER_FEE_CAP_CENTS.get(tier, 50_000)\n",
    ]
    for i in range(36):
        m7.append(f"def check_quota_bucket_{i:02d}(used: int) -> bool:\n    return used <= {100 + i * 5}\n")
    parts.append("# === FILE: quota_policy.py ===\n" + "\n".join(m7))

    # Module 8: Bug2 Hop 1 — sla_defaults.py (grace window is INCLUSIVE: latency_ms <= grace_ms means NO breach!)
    m8 = [
        '"""Module 8: sla_defaults.py — SLA thresholds (inclusive grace boundary)."""\n',
        "# Spec: a settlement with latency_ms <= grace_ms is ON_TIME (0 penalty).\n",
        "# Strictly greater than grace_ms triggers the late penalty in cents.\n",
        "SLA_GRACE_MS = {'bronze': 1000, 'silver': 800, 'platinum': 500, 'vip': 250}\n",
        "SLA_LATE_PENALTY_CENTS = {'bronze': 500, 'silver': 1000, 'platinum': 2500, 'vip': 5000}\n",
        "def get_sla_policy(tier: str) -> tuple[int, int]:\n",
        "    return (SLA_GRACE_MS.get(tier, 1000), SLA_LATE_PENALTY_CENTS.get(tier, 500))\n",
    ]
    for i in range(36):
        m8.append(f"def sample_latency_p99_{i:02d}(vals: list[int]) -> int:\n    return max(vals) if vals else {i}\n")
    parts.append("# === FILE: sla_defaults.py ===\n" + "\n".join(m8))

    # Module 9: Red Herring #2 — dryrun_quote.py (100% CORRECT reference!)
    m9 = [
        '"""Module 9: dryrun_quote.py — read-only preview (implements BOTH specs accurately)."""\n',
        "from effective_pricing import effective_micro_bps\n",
        "from quota_policy import tier_fee_cap_cents\n",
        "from sla_defaults import get_sla_policy\n",
        "def preview_fee_and_penalty(amount_cents: int, tier: str, corridor: str, year: int, latency_ms: int) -> tuple[int, int]:\n",
        "    rate = effective_micro_bps(tier, corridor, year)\n",
        "    fee = min((amount_cents * rate) // 1_000_000, tier_fee_cap_cents(tier))\n",
        "    grace_ms, late_pen = get_sla_policy(tier)\n",
        "    penalty = late_pen if latency_ms > grace_ms else 0\n",
        "    return (fee, penalty)\n",
    ]
    for i in range(36):
        m9.append(f"def render_quote_row_{i:02d}(amt: int) -> str:\n    return f'q{i}:{{amt}}'\n")
    parts.append("# === FILE: dryrun_quote.py ===\n" + "\n".join(m9))

    # Module 10: BUG #1 — clearing_runner.py (divides micro_bps by 100_000 instead of 1_000_000 AND omits cap!)
    m10 = [
        '"""Module 10: clearing_runner.py — live clearing fee computation."""\n',
        "from effective_pricing import effective_micro_bps\n",
        "from quota_policy import tier_fee_cap_cents\n",
    ]
    for i in range(18):
        m10.append(f"def pre_clear_step_{i:02d}(x: int) -> int:\n    return x + {i}\n")
    m10.append(
        "def compute_live_clearing_fee(amount_cents: int, tier: str, corridor: str, year: int) -> int:\n"
        "    rate = effective_micro_bps(tier, corridor, year)\n"
        "    return (amount_cents * rate) // 100_000\n"
    )
    for i in range(18, 36):
        m10.append(f"def post_clear_step_{i:02d}(x: int) -> int:\n    return x ^ {i}\n")
    parts.append("# === FILE: clearing_runner.py ===\n" + "\n".join(m10))

    # Module 11: Red Herring #3 — fee_rebates.py (correct!)
    m11 = [
        '"""Module 11: fee_rebates.py — volume rebates (percentage points / 100, exact)."""\n',
        "def calc_rebate_cents(fee_cents: int, pct: int) -> int:\n",
        "    return (fee_cents * pct) // 100\n",
    ]
    for i in range(36):
        m11.append(f"def audit_rebate_line_{i:02d}(v: int) -> int:\n    return max(0, v - {i})\n")
    parts.append("# === FILE: fee_rebates.py ===\n" + "\n".join(m11))

    # Module 12: BUG #2 — penalty_scorer.py (uses latency_ms >= grace_ms instead of > grace_ms!)
    m12 = [
        '"""Module 12: penalty_scorer.py — live SLA penalty evaluator."""\n',
        "from sla_defaults import get_sla_policy\n",
    ]
    for i in range(18):
        m12.append(f"def tag_sla_window_{i:02d}(ms: int) -> int:\n    return ms // {i + 1}\n")
    m12.append(
        "def evaluate_sla_penalty_cents(tier: str, latency_ms: int) -> int:\n"
        "    grace_ms, late_pen = get_sla_policy(tier)\n"
        "    return late_pen if latency_ms >= grace_ms else 0\n"
    )
    for i in range(18, 36):
        m12.append(f"def bucket_sla_jitter_{i:02d}(ms: int) -> int:\n    return ms % {i + 3}\n")
    parts.append("# === FILE: penalty_scorer.py ===\n" + "\n".join(m12))

    parts.append(filler(13, "payout_notifier.py", 58))
    parts.append(filler(14, "settlement_journal.py", 58))
    return "\n\n".join(parts)


# Exact calculation for T4 v3.1:
# Input: amount_cents=8_000_000, tier='platinum', corridor='EU_SEPA', year=2026, latency_ms=500
# Bug 1: base=1500 micro_bps, corridor EU_SEPA (2026) = (4, 3) => effective = 2000 micro_bps
#   raw_corrected_fee = (8_000_000 * 2000) // 1_000_000 = 16_000 cents
#   cap('platinum') = 12_000 cents => corrected_fee_cents = 12_000! (buggy gave 160_000!)
# Bug 2: latency_ms=500 == grace_ms=500 (inclusive!) => corrected_penalty_cents = 0! (buggy >= gave 2500!)
# Net payout = amount_cents - corrected_fee_cents - corrected_penalty_cents = 8_000_000 - 12_000 - 0 = 7_988_000!
def _grade_t4_v3(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    if "clearing_runner.py" in str(obj.get("bug1_file", "")) and str(obj.get("bug1_function", "")).strip() == "compute_live_clearing_fee":
        hits += 1
    if "penalty_scorer.py" in str(obj.get("bug2_file", "")) and str(obj.get("bug2_function", "")).strip() == "evaluate_sla_penalty_cents":
        hits += 1
    try:
        if int(obj.get("effective_micro_bps", -1)) == 2000:
            hits += 1
    except Exception:
        pass
    try:
        if int(obj.get("corrected_fee_cents", -1)) == 12_000:
            hits += 1
    except Exception:
        pass
    try:
        if int(obj.get("corrected_penalty_cents", -1)) == 0:
            hits += 1
    except Exception:
        pass
    try:
        if int(obj.get("corrected_net_payout_cents", -1)) == 7_988_000:
            hits += 1
    except Exception:
        pass
    return hits / 6.0, f"{hits}/6 dual-bug ~28K needle facts exact (fee=12000, pen=0, net=7988000)"


# ---------------------------------------------------------------------------
# Task Registry (24 Tasks, 100.0 pts)
# ---------------------------------------------------------------------------

def build_tasks() -> list[v2.EvalTask]:
    strict_json_sys = "You are a precise reasoning engine. Return ONLY a valid JSON object matching the requested schema. No extra prose outside the JSON."
    py_code_sys = "You are an elite software engineer. Output ONLY clean, self-contained Python 3 code (stdlib only) implementing the exact requested signatures. No prose."

    # Reuse calibrated Pillars C (debug, 18 pts) and D (swe, 16 pts) from v2-hard
    v2_tasks = v2.build_tasks()
    c_tasks = [t for t in v2_tasks if t.pillar == "debug"]
    d_tasks = [t for t in v2_tasks if t.pillar == "swe"]

    a_tasks = [
        v2.EvalTask(
            task_id="L1_5x5_skyscraper_latin",
            pillar="logic",
            title="Skyscraper 5×5 Latin Square (25 Celdas Acopladas, Solución Única)",
            weight=4.0,
            quick=True,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Solve this 5×5 Skyscraper Latin Square: fill a 5×5 grid with integers `1..5` so each row and column "
                "contains `1, 2, 3, 4, 5` once. Edge clues specify how many skyscrapers are visible looking inward along that row/column "
                "(a taller building blocks shorter ones behind it):\n"
                "- `top`    (cols 0..4 looking down):  `[3, 1, 3, 2, 2]`\n"
                "- `bottom` (cols 0..4 looking up):    `[2, 4, 2, 3, 1]`\n"
                "- `left`   (rows 0..4 looking right): `[2, 2, 3, 1, 3]`\n"
                "- `right`  (rows 0..4 looking left):  `[2, 2, 2, 3, 1]`\n"
                "- Given cell: `grid[0][0] = 2`.\n\n"
                "There is a unique valid 5×5 grid. Return JSON: {\"grid\": [[int,int,int,int,int], ...]} (5 rows of 5 ints)."
            ),
            grader=_grade_l1_v3,
            max_tokens_think=12288,
        ),
        v2.EvalTask(
            task_id="L2_8agent_epistemic_4type",
            pillar="logic",
            title="Lógica Epistémica 8 Agentes × 4 Roles (65.536 Estados, Solución Única)",
            weight=4.0,
            quick=True,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Eight agents (`A, B, C, D, E, F, G, H`) each belong to one of 4 types:\n"
                "- `knight`: Statement 1 TRUE, Statement 2 TRUE.\n"
                "- `knave`: Statement 1 FALSE, Statement 2 FALSE.\n"
                "- `alt_tf`: Statement 1 TRUE, Statement 2 FALSE.\n"
                "- `alt_ft`: Statement 1 FALSE, Statement 2 TRUE.\n"
                "('alternator' means either `alt_tf` or `alt_ft`.)\n\n"
                "Statements:\n"
                "- A: (1) There are exactly 2 knights AND exactly 2 knaves. (2) (B is `alt_tf`) IFF (D is `alt_ft`).\n"
                "- B: (1) C is a `knave` AND G is a `knave`. (2) The number of knights among `{A, C, E, G}` is odd.\n"
                "- C: (1) E is a `knave`. (2) There are exactly 2 alternators (`alt_tf` + `alt_ft`).\n"
                "- D: (1) F is a `knight`. (2) A is a `knight` AND H is `alt_ft`.\n"
                "- E: (1) F is `alt_tf`. (2) G is a `knave` AND B is NOT a `knight`.\n"
                "- F: (1) D is `alt_ft`. (2) C is a `knight`.\n"
                "- G: (1) H is a `knight`. (2) There are at least 3 knights.\n"
                "- H: (1) B is a `knave`. (2) E is a `knight` AND F is `alt_tf`.\n\n"
                "There is a unique valid assignment. Return JSON:\n"
                "{\"A\": \"...\", \"B\": \"...\", \"C\": \"...\", \"D\": \"...\", \"E\": \"...\", \"F\": \"...\", \"G\": \"...\", \"H\": \"...\"}"
            ),
            grader=_grade_l2_v3,
            max_tokens_think=12288,
        ),
        v2.EvalTask(
            task_id="L3_recursive_side_effect_vm",
            pillar="logic",
            title="Traza Exacta de Recursión con Efectos Secundarios Globales y XOR (15 Llamadas)",
            weight=4.0,
            quick=False,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Trace this Python-like recursive function with mutable global `G` (note: because `G` mutates on every call, `f(k)` CANNOT be memoized!).\n"
                "Initial state: `G = 1`, `calls = 0`, `depth = 0`, `max_depth = 0`.\n"
                "```python\n"
                "def f(n):\n"
                "    global G, calls, depth, max_depth\n"
                "    calls += 1; depth += 1; max_depth = max(max_depth, depth)\n"
                "    if n <= 1:\n"
                "        G = (G + 3) ^ n\n"
                "        res = n + (G % 5)\n"
                "    else:\n"
                "        G = (G ^ n) + 1\n"
                "        a = f(n - 1)\n"
                "        G = (G + a) % 64\n"
                "        b = f(n - 2)\n"
                "        res = (a + 2 * b + G) % 100\n"
                "    depth -= 1\n"
                "    return res\n"
                "ret = f(5)\n"
                "```\n"
                "Return JSON with exact final values: {\"ret\": int, \"G_final\": int, \"calls\": int, \"max_depth\": int}"
            ),
            grader=_grade_l3_v3,
            max_tokens_think=12288,
        ),
        v2.EvalTask(
            task_id="L4_formal_systems_extreme",
            pillar="logic",
            title="5 Sistemas Formales Extremos: Grundy 4-Pilas, Bayes 3-H, #SAT 8-Vars, Markov 5-Est, Kripke S4",
            weight=4.0,
            quick=False,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Solve ALL 5 independent formal-reasoning problems accurately:\n"
                "1. `grundy_xor` & `winning_move_count`: Normal-play impartial subtraction game where a player removes "
                "`1`, `3`, `5`, or `6` stones from a single pile. Four piles have sizes `(19, 23, 29, 31)`. "
                "Compute `G(19) XOR G(23) XOR G(29) XOR G(31)` AND the exact number of distinct winning opening moves `(pile_idx, remove_k)`.\n"
                "2. `bayes_h2`: Three mutually exclusive hypotheses `{H1, H2, H3}` with priors `(1/6, 1/3, 1/2)`. "
                "Conditionally independent observations `E1, E2`:\n"
                "   - `P(E1 | H1)=3/4, P(E1 | H2)=1/2, P(E1 | H3)=1/4`\n"
                "   - `P(E2 | H1)=1/3, P(E2 | H2)=3/5, P(E2 | H3)=2/5`\n"
                "   Return exact irreducible fraction string `\"num/den\"` for `P(H2 | E1, E2)`.\n"
                "3. `sat_8var_count`: Exact number of satisfying assignments over 8 booleans `(x1..x8)` where ALL hold:\n"
                "   `(x1 OR x2)`, `(NOT x1 OR x3)`, `(NOT x2 OR NOT x3 OR x4)`, `(x4 XOR x5)`, `(NOT x5 OR x6)`, "
                "`EXACTLY ONE of {x6, x7, x8} is true`, `(NOT x7 OR x1)`, `(NOT x8 OR NOT x2)`.\n"
                "4. `markov_e0`: Absorbing Markov chain on `{0,1,2,3,4}` (state 4 absorbing):\n"
                "   - 0: `1/2 -> 1`, `1/2 -> 0`\n"
                "   - 1: `1/2 -> 2`, `1/2 -> 0`\n"
                "   - 2: `1/3 -> 3`, `1/3 -> 1`, `1/3 -> 0`\n"
                "   - 3: `1/4 -> 4`, `1/2 -> 2`, `1/4 -> 0`\n"
                "   Exact expected steps from state 0 to state 4 (integer).\n"
                "5. `kripke_worlds`: S4 Kripke frame on `{w1, w2, w3, w4, w5}` where accessibility `R` is the reflexive+transitive closure of "
                "`{(w1,w2), (w1,w3), (w2,w4), (w3,w4), (w3,w5), (w5,w3)}`. Valuation: `p` true at `{w1, w2, w4}`; `q` true at `{w2, w4, w5}`. "
                "Return sorted list of all worlds where `□(q → ◇p) ∧ ◇(¬q ∧ ◇□(p ∧ q))` holds.\n\n"
                "Return JSON: {\"grundy_xor\": int, \"winning_move_count\": int, \"bayes_h2\": \"num/den\", \"sat_8var_count\": int, \"markov_e0\": int, \"kripke_worlds\": [\"w...\", ...]}"
            ),
            grader=_grade_l4_v3,
            max_tokens_think=12288,
        ),
    ]

    b_tasks = [
        v2.EvalTask(
            task_id="A1_min_cost_max_flow",
            pillar="algo",
            title="Min-Cost Max-Flow (Costes Negativos, Aristas Paralelas, Grandes Capacidades)",
            weight=5.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `min_cost_max_flow(n: int, edges: list[tuple[int, int, int, int]], s: int, t: int, flow_limit: int | None = None) -> tuple[int, int]`.\n"
                "- Directed graph with `n` nodes `0..n-1`. Each edge is `(u, v, cap, cost)`.\n"
                "- Parallel edges, zero-capacity edges, and negative initial edge costs (no negative cycles reachable from `s`) MUST be handled cleanly.\n"
                "- Push up to `flow_limit` units (or maximum possible flow if `flow_limit is None`), minimizing total cost among maximum flows.\n"
                "- Must push bottleneck flow per augmenting path (capacities up to `10^7` — pushing 1 unit at a time will timeout!).\n"
                "- Return `(total_flow, total_cost)`."
            ),
            grader=lambda r: v2.run_python_harness(r, _HARNESS_A1_V3),
            max_tokens_no_think=4096,
        ),
        v2.EvalTask(
            task_id="A2_periodic_lights_teleports",
            pillar="algo",
            title="Dijkstra Espacio-Temporal: Semáforos Periódicos + k Teleports",
            weight=5.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `shortest_arrival(n: int, roads: list[tuple[int, int, int]], lights: list[tuple[int, int, int]], teleports: list[tuple[int, int]], max_charges: int, start: int, goal: int) -> int`.\n"
                "- You start at node `start` at `t = 0`. Find minimum arrival time at `goal`, or `-1` if unreachable.\n"
                "- `lights[u] = (period, green_duration, phase_offset)` (with `period >= 1`, `1 <= green_duration <= period`): "
                "node `u`'s outgoing roads may ONLY be departed at integer times `t` where `(t - phase_offset) % period < green_duration`. "
                "You may wait at `u` until the earliest valid departure time `>= t`.\n"
                "- A road `(u, v, w)` takes `w` time from departure time `depart`, arriving at `v` at `depart + w`.\n"
                "- A teleport `(u, v)` is INSTANT (`0` travel time), IGNORES node `u`'s traffic light (no waiting needed!), and consumes 1 charge (at most `max_charges` total).\n"
                "- Arrival at `goal` does NOT require `goal`'s light to be green."
            ),
            grader=lambda r: v2.run_python_harness(r, _HARNESS_A2_V3),
            max_tokens_no_think=4096,
        ),
        v2.EvalTask(
            task_id="A3_functional_lang_closures",
            pillar="algo",
            title="Intérprete Funcional con Closures Léxicos, `let rec`, Ternario y Cortocircuito",
            weight=5.0,
            quick=False,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `eval_lang(code: str) -> int | bool` WITHOUT using `eval`, `exec`, or `compile`.\n"
                "Grammar & semantics:\n"
                "- Literals: integers, `true`, `false`. Identifiers `[a-zA-Z_][a-zA-Z0-9_]*`.\n"
                "- Expressions: `let x = e1 in e2` (lexical scoping with shadowing), `let rec f = fn(p) => body in e2` (recursive closure), "
                "`fn(p) => body` (1-arg curried lambda capturing lexical environment), function application `f(arg)` (left-associative, so `f(a)(b)` works).\n"
                "- Ternary `cond ? e_true : e_false` (lazy! only evaluates chosen branch).\n"
                "- Logical `||`, `&&` (strict short-circuiting!), unary `!`, unary `-`.\n"
                "- Comparisons `==`, `!=`, `<`, `<=`, `>`, `>=`.\n"
                "- Arithmetic `+`, `-`, `*`, `/` and `//` (both integer floor division like Python `//`), `%`, and right-associative `**` (higher precedence than unary `-`, so `-2 ** 2 == -4` and `2 ** 3 ** 2 == 512`)."
            ),
            grader=lambda r: v2.run_python_harness(r, _HARNESS_A3_V3, forbidden_calls={"eval", "exec", "compile"}),
            max_tokens_no_think=4096,
        ),
        v2.EvalTask(
            task_id="A4_lazy_segtree_walk",
            pillar="algo",
            title="Segment Tree Lazy (Assign + Add + Sum + Max + First>= Walk O(log N))",
            weight=5.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement class `RangeArray(arr: list[int])` using an `O(log N)` lazy-propagation Segment Tree (must handle `N=25_000`, `Q=20_000` in `< 4s`):\n"
                "- `range_add(l: int, r: int, delta: int) -> None`: add `delta` to all `a[i]` for `l <= i <= r` (inclusive).\n"
                "- `range_assign(l: int, r: int, val: int) -> None`: set all `a[i] = val` for `l <= i <= r` (inclusive; `val` may be `0` or negative!).\n"
                "- `range_sum(l: int, r: int) -> int`: exact sum over `l <= i <= r`.\n"
                "- `range_max(l: int, r: int) -> int`: exact maximum over `l <= i <= r` (values may all be negative).\n"
                "- `first_at_least(l: int, r: int, threshold: int) -> int`: smallest index `i` in `[l, r]` with `a[i] >= threshold`, or `-1` if none (MUST use `O(log N)` segment-tree descent)."
            ),
            grader=lambda r: v2.run_python_harness(r, _HARNESS_A4_V3, timeout=12.0),
            max_tokens_no_think=4096,
        ),
        v2.EvalTask(
            task_id="A5_tarjan_scc_bridges",
            pillar="algo",
            title="Tarjan SCC + Condensación DAG + Camino Máximo Lex-Mínimo y Aristas Puente",
            weight=4.0,
            quick=False,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `analyze_workflow_graph(nodes: dict[str, int], edges: list[tuple[str, str]]) -> dict`.\n"
                "- Directed graph with positive integer node weights `nodes[name]`. Cycles may exist.\n"
                "- Collapse Strongly Connected Components (SCCs). Each SCC has:\n"
                "  * canonical label = lexicographically smallest node name in that SCC,\n"
                "  * weight = sum of weights of all nodes in that SCC.\n"
                "- Build the deduplicated condensation DAG between distinct SCCs (ignore intra-SCC edges and duplicate edges).\n"
                "- Compute:\n"
                "  * `scc_count`: total number of SCCs,\n"
                "  * `max_scc_size`: number of original nodes in the largest SCC,\n"
                "  * `longest_path_weight`: maximum sum of SCC weights along any directed path in the condensation DAG,\n"
                "  * `longest_path_sccs`: lexicographically smallest list of canonical SCC labels achieving `longest_path_weight`,\n"
                "  * `bridge_edges`: sorted list of condensation edges `(u_label, v_label)` whose removal STRICTLY decreases `longest_path_weight`."
            ),
            grader=lambda r: v2.run_python_harness(r, _HARNESS_A5_V3),
            max_tokens_no_think=4096,
        ),
    ]

    e_tasks = [
        v2.EvalTask(
            task_id="M1_olympiad_combo_extreme",
            pillar="math",
            title="Combinatoria Extrema: Collares D8 (≥2/color) + Permanente 6×6 + Catalan Sin RRR",
            weight=4.0,
            quick=True,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Solve ALL 3 exact combinatorics problems:\n"
                "1. `necklaces_8_ge2`: Number of distinct 8-bead circular necklaces equivalent under BOTH rotation AND reflection (dihedral group `D_8`), "
                "using 3 colors `{R, G, B}`, such that NO two adjacent beads share the same color AND every color appears AT LEAST TWICE (`R>=2, G>=2, B>=2`).\n"
                "2. `rook_6x6_forb10`: Number of ways to place 6 non-attacking rooks on a 6×6 board (rows `0..5`, cols `0..5`) avoiding ALL 10 forbidden squares:\n"
                "   `{(0,0), (0,1), (1,1), (1,2), (2,2), (2,3), (3,3), (4,4), (4,5), (5,0)}`.\n"
                "3. `catalan_restricted`: Number of lattice paths from `(0,0)` to `(6,6)` using steps `R=(+1,0)` and `U=(0,+1)` that ALWAYS stay in `y <= x`, "
                "NEVER visit `(3,2)`, and NEVER contain 3 consecutive `R` steps (`RRR` forbidden).\n\n"
                "Return JSON: {\"necklaces_8_ge2\": int, \"rook_6x6_forb10\": int, \"catalan_restricted\": int}"
            ),
            grader=_grade_m1_v3,
            max_tokens_think=12288,
        ),
        v2.EvalTask(
            task_id="M2_number_theory_extreme",
            pillar="math",
            title="Teoría de Números Extrema: Torre 7^(3^(2^11)) mod 10000 + Frobenius 4-Monedas + Raíces mod 315",
            weight=4.0,
            quick=False,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Solve ALL 3 exact number-theory problems:\n"
                "1. `tower_mod_10000`: Exact value of `7^(3^(2^11)) mod 10000` (integer in `0..9999`).\n"
                "2. `frobenius_4coin`: Largest integer NOT representable as `11a + 16b + 25c + 37d` with integers `a, b, c, d >= 0`.\n"
                "3. `qr_third_smallest`: Consider all integers `x` in `0..314` satisfying `x^2 ≡ 109 (mod 315)`. "
                "Sort all solutions ascending and return the **3rd smallest** solution (1-indexed).\n\n"
                "Return JSON: {\"tower_mod_10000\": int, \"frobenius_4coin\": int, \"qr_third_smallest\": int}"
            ),
            grader=_grade_m2_v3,
            max_tokens_think=12288,
        ),
        v2.EvalTask(
            task_id="M3_3d_geom_ray_skew_seg",
            pillar="math",
            title="Geometría 3D: Tetraedro + Ray-Triangle Möller-Trumbore + Dist. Segmentos Alabeados 3D",
            weight=4.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement 3 exact 3D computational geometry functions (stdlib `math` only; all points/vectors are 3-tuples `(x, y, z)`):\n"
                "1. `tetrahedron_volume_and_point_inside(v0, v1, v2, v3, pt) -> tuple[float, bool]`\n"
                "   Return `(unsigned_volume, is_inside_or_on_boundary)` for any non-degenerate 3D tetrahedron (arbitrary vertex orientation).\n"
                "2. `ray_triangle_intersect_3d(origin, direction, a, b, c) -> float | None`\n"
                "   Ray `P(t) = origin + t * direction` (`t >= 0`). Return exact `t >= 0` of intersection with closed 3D triangle `abc` "
                "(frontface OR backface, including edges/vertices), or `None` if parallel/coplanar, missed, or behind ray (`t < 0`).\n"
                "3. `segment_segment_dist_3d(a1, a2, b1, b2) -> float`\n"
                "   Exact minimum 3D Euclidean distance between two closed 3D segments `a1a2` and `b1b2` (must handle skew segments with endpoint clamping shifts, parallel segments, intersections, and degenerate point segments)."
            ),
            grader=lambda r: v2.run_python_harness(r, _HARNESS_M3_V3),
            max_tokens_no_think=4096,
        ),
    ]

    f_tasks = [
        v2.EvalTask(
            task_id="T1_mvcc_tx_5bugs_surgical",
            pillar="agentic",
            title="Parche Quirúrgico 5-Bugs en MVCC Snapshot-Isolation DB (Sin Pistas)",
            weight=4.0,
            quick=True,
            system_prompt=(
                "You are a surgical code editor. Output ONLY exact patch blocks using:\n"
                "<<<<<<< SEARCH\n<exact verbatim lines from file>\n=======\n<fixed replacement lines>\n>>>>>>> REPLACE\n"
                "No prose and no markdown fences outside patch blocks."
            ),
            user_prompt=(
                "Audit `MVCCStore` below (NO bug comments!) and fix ALL 5 subtle Snapshot-Isolation bugs using ONLY SEARCH/REPLACE blocks:\n"
                "1. Snapshot visibility: a transaction must see committed versions with `commit_ts <= tx.start_ts` (inclusive!).\n"
                "2. Atomic First-Committer-Wins: `commit(tx)` must check ALL keys in `tx.writes` for write-write conflicts (`latest_commit_ts > tx.start_ts`) "
                "BEFORE mutating `self.versions` or advancing `self.clock`; on conflict, abort `tx` cleanly and raise `ConflictError` without leaking partial writes.\n"
                "3. Delete tombstones: `delete(tx, key)` must record a tombstone in `tx.writes` so `get(tx, key)` returns `None` immediately inside the same tx, "
                "and after commit newer transactions see `None` while older snapshots still see the pre-delete value.\n"
                "4. `abort(tx)` must remove `tx` from `self.active_txs`, clear `tx.writes`, and MUST NOT advance `self.clock`.\n"
                "5. `gc_versions(min_active_ts)` must keep all versions with `commit_ts > min_active_ts` PLUS the single latest version with `commit_ts <= min_active_ts` "
                "(only deleting strictly older superseded versions, NEVER deleting the newest version visible at `min_active_ts`).\n\n"
                f"{_T1_MVCC_SOURCE}"
            ),
            grader=_grade_t1_v3,
        ),
        v2.EvalTask(
            task_id="T2_multi_fx_hold_audit",
            pillar="agentic",
            title="Auditoría Multi-Divisa FX Dinámico + Hold/Capture/Release Desordenada (23 Eventos)",
            weight=3.0,
            quick=False,
            system_prompt="Output ONLY raw valid JSON with NO markdown code fences and NO extra keys.",
            user_prompt=(
                "Replay this out-of-order multi-currency ledger log into a STRICT JSON object with EXACTLY 5 keys:\n"
                "- `posted_usd`: `{\"acct_a\": int, \"acct_b\": int, \"acct_c\": int}` (USD cents)\n"
                "- `available_usd`: `{\"acct_a\": int, \"acct_b\": int, \"acct_c\": int}` (USD cents)\n"
                "- `duplicate_event_ids`: sorted list of duplicate `event_id`s (ignore duplicates on replay!)\n"
                "- `invalid_lifecycle_events`: sorted list of `event_id`s of `CAPTURE`/`RELEASE` that fail because `ref` is unknown, wrong account, or not `OPEN`\n"
                "- `available_overdraft_accounts`: sorted list of accounts whose `available_usd < 0` at ANY intermediate `seq` step.\n\n"
                "Rules (apply unique events in ascending `seq` order `1..20`):\n"
                "- Initial FX rates (`USD_cents` per 1 unit): `USD=100, EUR=110, GBP=130`. `FX_RATE` updates `fx[curr] = amt` from that `seq` onward.\n"
                "- `DEPOSIT`: `posted += amt*fx[curr]`, `available += amt*fx[curr]`.\n"
                "- `CHARGE`: `posted -= amt*fx[curr]`, `available -= amt*fx[curr]`.\n"
                "- `HOLD` (`ref`): locks `usd = amt*fx[curr]` at the `HOLD`'s `seq` rate; `available -= usd` (`posted` unchanged).\n"
                "- `CAPTURE` (`ref`): if `ref` is `OPEN` for that account, marks `CAPTURED` and does `posted -= locked_usd` (`available` already deducted at hold time!).\n"
                "- `RELEASE` (`ref`): if `ref` is `OPEN` for that account, marks `RELEASED` and restores `available += locked_usd`.\n\n"
                "Raw log:\n"
                "seq=8  id=e08 kind=CAPTURE acct=acct_a curr=EUR amt=0   ref=h1\n"
                "seq=2  id=e02 kind=DEPOSIT acct=acct_b curr=USD amt=100 ref=null\n"
                "seq=5  id=e05 kind=FX_RATE acct=SYS    curr=EUR amt=120 ref=null\n"
                "seq=1  id=e01 kind=DEPOSIT acct=acct_a curr=USD amt=80  ref=null\n"
                "seq=3  id=e03 kind=HOLD    acct=acct_a curr=EUR amt=50  ref=h1\n"
                "seq=3  id=e03 kind=HOLD    acct=acct_a curr=EUR amt=50  ref=h1\n"
                "seq=6  id=e06 kind=CHARGE  acct=acct_a curr=EUR amt=30  ref=null\n"
                "seq=4  id=e04 kind=HOLD    acct=acct_b curr=GBP amt=60  ref=h2\n"
                "seq=7  id=e07 kind=RELEASE acct=acct_b curr=GBP amt=0   ref=h2\n"
                "seq=10 id=e10 kind=CAPTURE acct=acct_b curr=GBP amt=0   ref=h2\n"
                "seq=9  id=e09 kind=DEPOSIT acct=acct_a curr=USD amt=40  ref=null\n"
                "seq=11 id=e11 kind=FX_RATE acct=SYS    curr=GBP amt=125 ref=null\n"
                "seq=12 id=e12 kind=CHARGE  acct=acct_b curr=GBP amt=80  ref=null\n"
                "seq=12 id=e12 kind=CHARGE  acct=acct_b curr=GBP amt=80  ref=null\n"
                "seq=13 id=e13 kind=DEPOSIT acct=acct_c curr=EUR amt=50  ref=null\n"
                "seq=14 id=e14 kind=HOLD    acct=acct_c curr=USD amt=70  ref=h3\n"
                "seq=15 id=e15 kind=CAPTURE acct=acct_a curr=EUR amt=0   ref=h1\n"
                "seq=16 id=e16 kind=RELEASE acct=acct_c curr=USD amt=0   ref=h3\n"
                "seq=17 id=e17 kind=DEPOSIT acct=acct_b curr=EUR amt=25  ref=null\n"
                "seq=18 id=e18 kind=RELEASE acct=acct_c curr=USD amt=0   ref=h99\n"
                "seq=18 id=e18 kind=RELEASE acct=acct_c curr=USD amt=0   ref=h99\n"
                "seq=19 id=e19 kind=CHARGE  acct=acct_c curr=USD amt=15  ref=null\n"
                "seq=20 id=e20 kind=HOLD    acct=acct_b curr=USD amt=10  ref=h4"
            ),
            grader=_grade_t2_v3,
        ),
        v2.EvalTask(
            task_id="T3_12task_3lock_dag_opt",
            pillar="agentic",
            title="Planificador DAG 12 Tareas × 3 Workers × 3 Locks + Cooldown Óptimo",
            weight=3.0,
            quick=False,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Schedule ALL 12 required tasks across `3` workers (`worker: 1, 2, or 3`) starting at `t = 0` to achieve the "
                "STRICTLY MINIMUM POSSIBLE `makespan`.\n"
                "Tasks `(name, duration, depends_on, exclusive_lock, extra)`:\n"
                "- `snapshot_pg`: dur=3, deps=[], lock=None\n"
                "- `build_svc`: dur=4, deps=[], lock=None\n"
                "- `build_worker`: dur=3, deps=[], lock=None\n"
                "- `pg_mig_a`: dur=5, deps=[`snapshot_pg`], lock=`pg_primary`\n"
                "- `pg_mig_b`: dur=4, deps=[`snapshot_pg`], lock=`pg_primary`\n"
                "- `redis_flush`: dur=3, deps=[`snapshot_pg`], lock=`redis_cluster`\n"
                "- `redis_reseed`: dur=4, deps=[`redis_flush`, `pg_mig_a`], lock=`redis_cluster`\n"
                "- `deploy_canary`: dur=3, deps=[`build_svc`, `pg_mig_a`], lock=`k8s_prod`\n"
                "- `deploy_worker`: dur=3, deps=[`build_worker`, `pg_mig_b`], lock=`k8s_prod`\n"
                "- `canary_eval`: dur=2, deps=[`deploy_canary`], lock=None, **COOLDOWN: start >= end(`deploy_canary`) + 2**\n"
                "- `full_rollout`: dur=3, deps=[`canary_eval`, `deploy_worker`, `redis_reseed`], lock=`k8s_prod`\n"
                "- `notify_done`: dur=1, deps=[`full_rollout`], lock=None\n"
                "- `skip_audit`: [FORBIDDEN — never include!]\n\n"
                "Rules: non-preemptive (`end = start + dur`); each worker runs at most 1 task at a time; "
                "tasks sharing the same `exclusive_lock` cannot overlap; all dependencies and the +2 cooldown on `canary_eval` MUST hold.\n"
                "Return JSON: {\"schedule\": [{\"task\": str, \"start\": int, \"end\": int, \"worker\": 1|2|3}, ...], \"makespan\": int}"
            ),
            grader=_grade_t3_v3,
        ),
        v2.EvalTask(
            task_id="T4_28k_dualbug_5hop",
            pillar="agentic",
            title="Auditoría Dual-Bug en ~28K Tokens (14 Módulos + 3 Pistas Falsas)",
            weight=4.0,
            quick=True,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Audit the 14-module Python codebase below (~28K tokens). There are NO `#BUG` comments and 3 red-herring modules that are actually correct.\n"
                "There are **TWO SEPARATE LIVE BUGS** in **TWO DIFFERENT FILES**:\n"
                "- Bug 1: a live clearing fee function has a cross-module unit-scale bug AND omits the tier fee ceiling enforced in `dryrun_quote.py`.\n"
                "- Bug 2: a live SLA penalty function has an off-by-one boundary bug against the inclusive grace spec in `sla_defaults.py`.\n\n"
                "Find BOTH bugs and evaluate the exact corrected values for:\n"
                "`amount_cents=8_000_000`, `tier='platinum'`, `corridor='EU_SEPA'`, `year=2026`, `latency_ms=500`,\n"
                "where `corrected_net_payout_cents = amount_cents - corrected_fee_cents - corrected_penalty_cents`.\n"
                "Return JSON:\n"
                "{\"bug1_file\": \"...\", \"bug1_function\": \"...\", \"bug2_file\": \"...\", \"bug2_function\": \"...\", "
                "\"effective_micro_bps\": int, \"corrected_fee_cents\": int, \"corrected_penalty_cents\": int, \"corrected_net_payout_cents\": int}\n\n"
                + _build_t4_28k_dualbug_codebase()
            ),
            grader=_grade_t4_v3,
        ),
    ]

    return a_tasks + b_tasks + c_tasks + d_tasks + e_tasks + f_tasks


def _detect_engine(model: str, label: str, engine_hint: str) -> str:
    if engine_hint != "auto":
        return engine_hint
    # Check label first so model folder names containing "Sushi" don't override mlx-serve/kapitsa
    for sig in (label.lower(), f"{model} {label}".lower()):
        if "splash" in sig:
            return "splash"
        if "mlx-serve" in sig or "mlx_serve" in sig:
            return "mlx-serve"
        if "kapitsa" in sig or "clover" in sig or "daisyrose" in sig or "hy4" in sig or "heretic" in sig:
            return "kapitsa"
        if "strata" in sig or "inkling" in sig or "iq3_s" in sig:
            return "strata"
        if "ijah" in sig or "t6" in sig:
            return "ijah"
        if "tensorfold" in sig:
            return "tensorfold"
        if "sushi" in sig:
            return "sushi"
    return "generic"


def call_llm_bench_v3(
    endpoint: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float | None = None,
    thinking_mode: str = "off",
    timeout: int = 240,
    api_key: str | None = None,
    engine: str = "generic",
) -> dict[str, Any]:
    """Stream one completion with engine-aware thinking control and exact telemetry."""
    url = v2.normalize_chat_url(endpoint)
    eff_sys = system_prompt
    if thinking_mode == "on":
        eff_sys = system_prompt + " Keep your reasoning concise and ALWAYS output the final requested JSON or code."
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": eff_sys},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p is not None:
        payload["top_p"] = top_p

    if thinking_mode == "off":
        if engine == "sushi" and "glm" in model.lower():
            # Sushi rejects thinking=off for GLM-5.3 ("supports thinking low, high, max")
            payload["enable_thinking"] = True
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["reasoning_effort"] = "low"
            payload["max_tokens"] = max(max_tokens, 6144)
        elif engine in {"strata", "splash"} and "inkling" in model.lower():
            # Inkling-2-Mini is always-thinking; clean budget cutoff closes <|content_thinking|> -> <|content_text|>
            payload["enable_thinking"] = True
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            if engine == "splash":
                payload["reasoning_effort"] = "low"
                payload["thinking_token_budget"] = 3072
            else:
                payload["reasoning_budget_tokens"] = 3072
            payload["max_tokens"] = max(max_tokens, 8192)
        else:
            payload["enable_thinking"] = False
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            if engine == "sushi":
                # Sushi accepts "off" (never "none") for DeepSeek; omit if Qwen
                if "deepseek" in model.lower():
                    payload["reasoning_effort"] = "off"
            elif engine in {"kapitsa", "strata", "ijah", "mlx-serve"}:
                payload["reasoning_effort"] = "none"
            if engine == "kapitsa" and "40b" in model.lower() and "heretic" in model.lower():
                # Qwen3.8 40B Heretic thinks even under reasoning_effort=none; prevent 4096 cutoff
                payload["max_tokens"] = max(max_tokens, 10240)
    elif thinking_mode == "on":
        payload["enable_thinking"] = True
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        if engine == "sushi":
            if "glm" in model.lower():
                payload["reasoning_effort"] = "high"
            elif "deepseek" in model.lower():
                payload["reasoning_effort"] = "medium"
        elif engine == "kapitsa":
            payload["reasoning_effort"] = "high"
            if "40b" in model.lower() and "heretic" in model.lower():
                payload["max_tokens"] = max(max_tokens, 12288)
        elif engine in {"strata", "splash"} and "inkling" in model.lower():
            # Full reasoning parity (~9.2K think + 3K output guaranteed inside 12288)
            payload["reasoning_effort"] = "high"
            if engine == "splash":
                payload["thinking_token_budget"] = 9216
            else:
                payload["reasoning_budget_tokens"] = 9216
            payload["max_tokens"] = max(max_tokens, 12288)
        elif engine in {"strata", "ijah", "mlx-serve"}:
            payload["reasoning_effort"] = "medium"

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **v2._auth_headers(api_key),
        },
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason = "unknown"
    stream_chunk_count = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                if isinstance(ev.get("timings"), dict) and ev["timings"]:
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    cc = delta.get("content") or ""
                    if rc:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        reasoning_chunks.append(rc)
                        stream_chunk_count += 1
                    if cc:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        content_chunks.append(cc)
                        stream_chunk_count += 1
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc

    t_end = time.perf_counter()
    wall_sec = max(1e-4, t_end - t0)
    ttft_sec = max(0.0, (first_tok_t - t0)) if first_tok_t is not None else wall_sec
    decode_wall_sec = max(1e-4, t_end - first_tok_t) if first_tok_t is not None else wall_sec

    content = "".join(content_chunks)
    reasoning = "".join(reasoning_chunks)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    if comp_tokens <= 0:
        comp_tokens = max(stream_chunk_count, (len(content) + len(reasoning)) // 4)

    wall_tok_s = round(comp_tokens / wall_sec, 2) if comp_tokens > 0 else 0.0
    server_tok_s: float | None = None
    kap = usage.get("kapitsa") if isinstance(usage.get("kapitsa"), dict) else None
    if kap and kap.get("decode_ms"):
        dec_ms = float(kap["decode_ms"])
        if dec_ms > 0 and comp_tokens > 0:
            server_tok_s = round(comp_tokens / (dec_ms / 1000.0), 2)
    elif timings.get("predicted_per_second"):
        server_tok_s = round(float(timings["predicted_per_second"]), 2)
    elif comp_tokens > 1 and decode_wall_sec > 0:
        server_tok_s = round(comp_tokens / decode_wall_sec, 2)

    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "wall_sec": round(wall_sec, 3),
        "ttft_ms": round(ttft_sec * 1000.0, 1),
        "wall_tok_s": wall_tok_s,
        "server_tok_s": server_tok_s or wall_tok_s,
    }


def select_tasks(
    profile: str,
    pillars_arg: str | None,
    tasks_arg: str | None = None,
) -> list[v2.EvalTask]:
    tasks = build_tasks()
    if tasks_arg:
        wanted = [x.strip().lower() for x in tasks_arg.split(",") if x.strip()]
        wanted_set = set(wanted)
        matched_tokens: set[str] = set()
        filtered: list[v2.EvalTask] = []
        for t in tasks:
            tid_low = t.task_id.lower()
            short_low = tid_low.split("_", 1)[0]
            if tid_low in wanted_set or short_low in wanted_set:
                filtered.append(t)
                if tid_low in wanted_set:
                    matched_tokens.add(tid_low)
                if short_low in wanted_set:
                    matched_tokens.add(short_low)
        missing = [tok for tok in wanted if tok not in matched_tokens]
        if missing:
            print(f"WARNING: --tasks no encontró coincidencia para: {missing}", file=sys.stderr)
        tasks = filtered
    elif profile == "quick":
        tasks = [t for t in tasks if t.quick]
    if pillars_arg:
        raw = {x.strip().lower() for x in pillars_arg.split(",") if x.strip()}
        code_map = {m["code"].lower(): k for k, m in v2.PILLAR_META.items()}
        allowed = {code_map.get(x, x) for x in raw}
        tasks = [t for t in tasks if t.pillar in allowed]
    return tasks


def render_leaderboard_v3(entries: list[dict[str, Any]]) -> str:
    sorted_entries = sorted(
        entries,
        key=lambda e: (-float(e.get("intelligence_score", 0.0)), -float(e.get("median_decode_tok_s", 0.0))),
    )
    lines = [
        f"# Catálogo Comparativo de LLMs — Lógica, Programación y Velocidad (`{SUITE_VERSION}`)",
        "",
        f"_Actualizado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · Suite: IALocal Logic & Code Eval Catalog ({SUITE_VERSION})_",
        "",
        "## Ranking Global",
        "",
        "| # | Modelo / Perfil | Suite / Modo | IQ (0-100) | Decode tok/s | Wall tok/s | TTFT (ms) | Tiempo | Clasificación | Índice Efic. |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for rank, e in enumerate(sorted_entries, 1):
        lines.append(
            f"| {rank} | **{e['label']}** (`{e['model']}`) | `{e.get('suite_version', SUITE_VERSION)}/{e['profile']}/{e['thinking']}` "
            f"| **{e['intelligence_score']:.1f}** | {e['median_decode_tok_s']:.1f} | {e['mean_wall_tok_s']:.1f} "
            f"| {e['median_ttft_ms']:.0f} | {e['total_sec']:.1f}s | {e['catalog_badge']} | {e['efficiency_index']:.1f} |"
        )
    lines.extend([
        "",
        "## Desglose por Pilares (% de acierto)",
        "",
        "| Modelo / Perfil | A. Lógica | B. Algoritmos | C. Debug | D. SWE (Py/JS) | E. Mate/Geom | F. Agéntico |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for e in sorted_entries:
        p = e.get("pillars", {})
        def _pct(k: str) -> str:
            return f"{p[k]['pct']:.0f}%" if k in p else "—"
        lines.append(
            f"| **{e['label']}** | {_pct('logic')} | {_pct('algo')} | {_pct('debug')} | {_pct('swe')} | {_pct('math')} | {_pct('agentic')} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"IALocal Logic & Programming LLM Evaluation Catalog ({SUITE_VERSION})")
    p.add_argument("--endpoint", default=v2.DEFAULT_ENDPOINT)
    p.add_argument("--model", default=None)
    p.add_argument("--label", default=None)
    p.add_argument("--thinking", choices=["off", "on", "auto", "hybrid"], default="hybrid")
    p.add_argument("--profile", choices=["full", "quick"], default="full")
    p.add_argument("--pillars", default=None)
    p.add_argument("--tasks", default=None, help="CSV de task_id o prefijos cortos (ej: B2,A3,S1,S3,M3,T1)")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--engine-hint", choices=["auto", "kapitsa", "sushi", "strata", "ijah", "mlx-serve", "tensorfold", "generic"], default="auto")
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--catalog-dir", default=DEFAULT_CATALOG_DIR)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--list-tasks", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    catalog_dir = Path(args.catalog_dir).resolve()

    if args.compare:
        cat_json = catalog_dir / "catalog.json"
        if not cat_json.is_file():
            print(f"No hay catálogo todavía en {cat_json}")
            return 1
        entries = json.loads(cat_json.read_text(encoding="utf-8"))
        print(render_leaderboard_v3(entries))
        return 0

    tasks = select_tasks(args.profile, args.pillars, args.tasks)
    if not tasks:
        print("No hay tareas seleccionadas con esos filtros.", file=sys.stderr)
        return 2

    if args.list_tasks:
        total_w = sum(t.weight for t in tasks)
        print(f"Suite={SUITE_VERSION} | Perfil={args.profile} | Tareas={len(tasks)} | Peso total={total_w:.1f}")
        for t in tasks:
            print(f"  [{v2.PILLAR_META[t.pillar]['code']}] {t.task_id:30s} ({t.weight:4.1f} pts) - {t.title}")
        return 0

    ok_conn, conn_info = v2.preflight_endpoint(args.endpoint, api_key=args.api_key)
    if not ok_conn:
        print(f"ERROR: No se puede conectar con {v2.normalize_chat_url(args.endpoint)} ({conn_info}).", file=sys.stderr)
        return 1

    model = args.model or v2.discover_first_model(args.endpoint, api_key=args.api_key)
    if not model:
        print(f"No se pudo detectar ningún modelo en {args.endpoint}.", file=sys.stderr)
        return 1
    label = args.label or f"{model} ({args.thinking})"
    engine = _detect_engine(model, label, args.engine_hint)

    print(f"=== IALocal Logic & Code Eval Catalog ({SUITE_VERSION}) ===")
    print(f"Modelo: {label} | ID: {model} | Motor: {engine} | Endpoint: {v2.normalize_chat_url(args.endpoint)}")
    print(f"Perfil: {args.profile} ({len(tasks)} tareas) | Thinking: {args.thinking}")
    print("-" * 78, flush=True)

    t_suite_start = time.perf_counter()
    results: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks, 1):
        if args.thinking == "hybrid":
            task_thinking = (
                "on"
                if task.pillar in {"logic", "agentic"} or task.task_id in {"M1_olympiad_combo_extreme", "M2_number_theory_extreme"}
                else "off"
            )
        else:
            task_thinking = args.thinking
        task_temp = args.temperature if args.temperature is not None else (0.6 if task_thinking in {"on", "auto"} else 0.0)
        task_top_p = 0.95 if task_thinking in {"on", "auto"} and args.temperature is None else None
        max_toks = task.max_tokens_think if task_thinking in {"on", "auto"} else task.max_tokens_no_think
        print(f"[{idx:02d}/{len(tasks):02d}] {task.task_id:30s} ({task.pillar:7s}) ... ", end="", flush=True)
        try:
            call_res = call_llm_bench_v3(
                args.endpoint,
                model,
                task.system_prompt,
                task.user_prompt,
                max_tokens=max_toks,
                temperature=task_temp,
                top_p=task_top_p,
                thinking_mode=task_thinking,
                timeout=args.timeout,
                api_key=args.api_key,
                engine=engine,
            )
            frac, detail = task.grader(call_res["content"])
            if not call_res["content"].strip() and call_res["reasoning"].strip():
                detail = f"Empty content (exhausted max_tokens={max_toks} in thinking) | {detail}"
            err_str = None
        except Exception as exc:
            call_res = {
                "content": "", "reasoning": "", "finish_reason": "error",
                "prompt_tokens": 0, "completion_tokens": 0,
                "wall_sec": 0.0, "ttft_ms": 0.0, "wall_tok_s": 0.0, "server_tok_s": 0.0,
            }
            frac = 0.0
            detail = f"ERROR: {exc}"
            err_str = str(exc)

        pts = round(frac * task.weight, 2)
        status = "PASS" if frac >= 0.999 else ("PART" if frac > 0.0 else "FAIL")
        print(
            f"{status:4s} {pts:4.1f}/{task.weight:4.1f} | {call_res['server_tok_s']:6.1f} tok/s "
            f"| {call_res['wall_sec']:5.2f}s | {detail[:66]}",
            flush=True,
        )
        results.append({
            "task_id": task.task_id, "pillar": task.pillar, "title": task.title,
            "weight": task.weight, "fraction": round(frac, 4), "points": pts,
            "status": status, "detail": detail, "error": err_str,
            "wall_sec": call_res["wall_sec"], "ttft_ms": call_res["ttft_ms"],
            "wall_tok_s": call_res["wall_tok_s"], "server_tok_s": call_res["server_tok_s"],
            "prompt_tokens": call_res["prompt_tokens"], "completion_tokens": call_res["completion_tokens"],
            "finish_reason": call_res["finish_reason"],
            "reasoning_chars": len(call_res["reasoning"]), "content_chars": len(call_res["content"]),
        })

    total_sec = round(time.perf_counter() - t_suite_start, 2)
    max_possible = sum(t.weight for t in tasks)
    earned_pts = sum(r["points"] for r in results)
    intelligence_score = round((earned_pts / max_possible) * 100.0, 1) if max_possible > 0 else 0.0

    pillars_summary: dict[str, dict[str, Any]] = {}
    for pk, meta in v2.PILLAR_META.items():
        p_rows = [r for r in results if r["pillar"] == pk]
        if not p_rows:
            continue
        p_max = sum(r["weight"] for r in p_rows)
        p_earn = sum(r["points"] for r in p_rows)
        pillars_summary[pk] = {
            "name": meta["name"],
            "earned": round(p_earn, 2),
            "max": round(p_max, 2),
            "pct": round((p_earn / p_max) * 100.0, 1) if p_max > 0 else 0.0,
            "passed": sum(1 for r in p_rows if r["status"] == "PASS"),
            "total": len(p_rows),
        }

    dec_rates = [r["server_tok_s"] for r in results if r["server_tok_s"] > 0]
    wall_rates = [r["wall_tok_s"] for r in results if r["wall_tok_s"] > 0]
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] > 0]
    median_dec = round(statistics.median(dec_rates), 2) if dec_rates else 0.0
    mean_wall = round(statistics.mean(wall_rates), 2) if wall_rates else 0.0
    median_ttft = round(statistics.median(ttfts), 1) if ttfts else 0.0
    total_comp_tokens = sum(r["completion_tokens"] for r in results)
    if total_comp_tokens == 0 and all(r["error"] for r in results):
        print("ERROR: Todas las peticiones fallaron con error de transporte.", file=sys.stderr)
        return 1

    rating = v2.classify_model(intelligence_score, median_dec)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_")[:48] or "model"
    run_dir = catalog_dir / "runs" / f"{stamp}_{SUITE_VERSION}_{slug}"
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_entry = {
        "suite_version": SUITE_VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "label": label,
        "model": model,
        "engine": engine,
        "endpoint": v2.normalize_chat_url(args.endpoint),
        "profile": args.profile,
        "thinking": args.thinking,
        "tasks_count": len(tasks),
        "tasks_passed": sum(1 for r in results if r["status"] == "PASS"),
        "tasks_partial": sum(1 for r in results if r["status"] == "PART"),
        "tasks_failed": sum(1 for r in results if r["status"] == "FAIL"),
        "earned_pts": round(earned_pts, 2),
        "max_pts": round(max_possible, 2),
        "intelligence_score": intelligence_score,
        "median_decode_tok_s": median_dec,
        "mean_wall_tok_s": mean_wall,
        "median_ttft_ms": median_ttft,
        "total_completion_tokens": total_comp_tokens,
        "total_sec": total_sec,
        **rating,
        "pillars": pillars_summary,
    }

    full_report = {**summary_entry, "tasks": results}
    (run_dir / "report.json").write_text(json.dumps(full_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    run_md = [
        f"# Informe de Evaluación LLM ({SUITE_VERSION}) — {label}",
        "",
        f"- **Modelo**: `{model}` (`{engine}`) · `{v2.normalize_chat_url(args.endpoint)}`",
        f"- **Perfil**: `{args.profile}` ({len(tasks)} tareas) · **Thinking**: `{args.thinking}` · **Tiempo**: `{total_sec:.1f}s`",
        f"- **Inteligencia**: **{intelligence_score:.1f} / 100** (`{summary_entry['tasks_passed']}` PASS · `{summary_entry['tasks_partial']}` PART · `{summary_entry['tasks_failed']}` FAIL)",
        f"- **Velocidad**: **{median_dec:.1f} tok/s** decode mediana · {mean_wall:.1f} tok/s wall · TTFT `{median_ttft:.0f} ms`",
        f"- **Clasificación**: **{rating['catalog_badge']}** · Eficiencia: **{rating['efficiency_index']:.1f}**",
        "",
        "| Pilar | Puntos | % | PASS |",
        "|---|---:|---:|---:|",
    ]
    for pk, pdata in pillars_summary.items():
        run_md.append(f"| {v2.PILLAR_META[pk]['code']}. {pdata['name']} | {pdata['earned']:.1f} / {pdata['max']:.1f} | {pdata['pct']:.1f}% | {pdata['passed']}/{pdata['total']} |")
    run_md.extend(["", "| Tarea | Pilar | Estado | Puntos | tok/s | Tiempo | Detalle |", "|---|---|---|---:|---:|---:|---|"])
    for r in results:
        run_md.append(f"| `{r['task_id']}` | {r['pillar']} | **{r['status']}** | {r['points']:.1f}/{r['weight']:.1f} | {r['server_tok_s']:.1f} | {r['wall_sec']:.2f}s | {r['detail'][:90]} |")
    (run_dir / "report.md").write_text("\n".join(run_md) + "\n", encoding="utf-8")

    cat_json = catalog_dir / "catalog.json"
    entries: list[dict[str, Any]] = []
    if cat_json.is_file():
        try:
            entries = json.loads(cat_json.read_text(encoding="utf-8"))
        except Exception:
            entries = []
    entries = [
        e for e in entries
        if not (e.get("label") == label and e.get("profile") == args.profile and e.get("thinking") == args.thinking)
    ]
    entries.append(summary_entry)
    cat_json.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lb_md = catalog_dir / "leaderboard.md"
    lb_md.write_text(render_leaderboard_v3(entries), encoding="utf-8")

    print("-" * 78)
    print(f"RESULTADO FINAL ({SUITE_VERSION}): {label}")
    print(f"  Inteligencia : {intelligence_score:.1f} / 100  ({rating['iq_tier']})")
    print(f"  Velocidad    : {median_dec:.1f} tok/s decode mediana | {mean_wall:.1f} tok/s wall | TTFT {median_ttft:.0f} ms  ({rating['speed_tier']})")
    print(f"  Tiempo total : {total_sec:.1f} s ({total_comp_tokens} tokens generados)")
    print(f"  Catálogo     : {rating['catalog_badge']} | Eficiencia={rating['efficiency_index']:.1f}")
    print(f"  Reportes     : {run_dir / 'report.md'}")
    print(f"  Leaderboard  : {lb_md}  ({cat_json})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
