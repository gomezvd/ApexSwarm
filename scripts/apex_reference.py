"""Codex reference solutions for four fresh tasks. Only the public prompts go to the model."""

import itertools
import json
import random
from collections import Counter
import inspect
from functools import partial

from llm_eval_catalog import EvalTask, extract_json_object
import llm_eval_catalog as catalog


def exact_task(tasks, answers, name, prompt, expected):
    if answers is not None:
        answers[name] = json.dumps(expected)

    def grade(text):
        result = extract_json_object(text)
        return float(
            json.dumps(result, sort_keys=True) == json.dumps(expected, sort_keys=True)
        ), f"reference={expected}"

    tasks.append(
        EvalTask(
            name,
            "logic",
            name,
            1,
            True,
            "Return only the requested JSON object.",
            prompt,
            grade,
        )
    )


def count_windows(a, lo, hi, k, r):
    from bisect import bisect_left, bisect_right
    from itertools import accumulate

    prefixes = list(accumulate(a, initial=0))
    coords = sorted(set(prefixes))
    trees = [[0] * (len(coords) + 1) for _ in range(k)]

    def count(tree, i):
        total = 0
        while i:
            total += tree[i]
            i -= i & -i
        return total

    total = 0
    for j, value in enumerate(prefixes):
        tree = trees[(j - r) % k]
        total += count(tree, bisect_right(coords, value - lo)) - count(
            tree, bisect_left(coords, value - hi)
        )
        tree = trees[j % k]
        i = bisect_left(coords, value) + 1
        while i < len(tree):
            tree[i] += 1
            i += i & -i
    return total


def build_tasks(answers=None):
    tasks = []

    exact = partial(exact_task, tasks, answers)

    bracelets = set()
    for seq in itertools.product(range(3), repeat=9):
        if sorted(Counter(seq).values()) != [2, 3, 4] or any(
            seq[i] == seq[i - 1] for i in range(9)
        ):
            continue
        bracelets.add(min(s[i:] + s[:i] for s in (seq, seq[::-1]) for i in range(9)))
    exact(
        "H1_bracelets",
        "Nine labeled-color beads (red, blue, gold) form a ring. Color frequencies in any order "
        "must be 2,3,4. Neighbors, including the wrap, must differ. Rotations and reflections identify rings, "
        'color permutations do not. Give {"bracelets":int}.',
        {"bracelets": len(bracelets)},
    )

    hist = Counter()
    for ups in itertools.combinations(range(14), 7):
        x = y = 0
        steps = tuple(i in ups for i in range(14))
        for up in steps:
            y += int(up)
            x += int(not up)
            if y > x or (x, y) in {(3, 2), (5, 4)}:
                break
        else:
            hist[sum(a != b for a, b in zip(steps, steps[1:]))] += 1
    exact(
        "H2_lattice",
        "Count shortest right/up lattice paths from (0,0) to (7,7) that never enter y>x "
        "or visit either (3,2) or (5,4). A turn is a change between consecutive steps. "
        'Return {"five_turns":int,"seven_turns":int,"total":int}, total over all turn counts.',
        {"five_turns": hist[5], "seven_turns": hist[7], "total": hist.total()},
    )

    jobs = [
        (0, 3, 4),
        (0, 2, 3),
        (2, 4, 4),
        (3, 5, 5),
        (4, 6, 4),
        (5, 7, 3),
        (6, 8, 5),
        (7, 9, 6),
        (8, 10, 4),
        (9, 11, 3),
        (10, 12, 4),
        (11, 12, 3),
        (0, 6, 11),
        (6, 12, 13),
    ]
    scores = Counter()
    for n in range(len(jobs) + 1):
        for subset in itertools.combinations(jobs, n):
            ordered = sorted(subset)
            if all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])):
                scores[sum(j[2] for j in subset)] += 1
    best, second = sorted(scores, reverse=True)[:2]
    exact(
        "H3_schedules",
        f"Jobs (start,end,reward) = {jobs}. Select any subset on one worker. Intervals are "
        "half-open and jobs are distinct. Among ALL feasible subsets find the two highest DISTINCT reward sums "
        'and the count attaining each. Give {"best":int,"ways_best":int,"second":int,"ways_second":int}.',
        {
            "best": best,
            "ways_best": scores[best],
            "second": second,
            "ways_second": scores[second],
        },
    )

    rng = random.Random(934752)
    cases = [([], 0, 0, 1, 0), ([0, 0, 0], 0, 0, 2, 0)]
    for _ in range(128):
        k = rng.randint(1, 5)
        lo, hi = sorted(rng.choices(range(-7, 8), k=2))
        cases.append(
            (
                [rng.randint(-5, 5) for _ in range(rng.randrange(18))],
                lo,
                hi,
                k,
                rng.randrange(k),
            )
        )

    def brute(a, lo, hi, k, r):
        return sum(
            lo <= sum(a[i:j]) <= hi and (j - i) % k == r
            for i in range(len(a))
            for j in range(i + 1, len(a) + 1)
        )

    pairs = [(c, brute(*c)) for c in cases]
    # With all zeros, even lengths 2,4,...,2m have (2m-1)+(2m-3)+...+1 = m² subarrays.
    harness = (
        f"pairs={pairs!r}\n"
        "hits=sum(count_windows(*args)==want for args,want in pairs)\n"
        "hits+=count_windows([0]*40000,0,0,2,0)==20000**2\n"
        "import json\nprint('EVAL_RESULT '+json.dumps(dict(passed=hits,total=len(pairs)+1)))"
    )
    tasks.append(
        EvalTask(
            "H4_windows",
            "algo",
            "Residue-constrained subarray counting",
            1,
            True,
            "Return only self-contained Python code.",
            "Implement count_windows(a,lo,hi,k,r). Count NONEMPTY contiguous subarrays whose sum is in "
            "[lo,hi] inclusive and whose length modulo k equals r. Integers may be negative or repeated, "
            "1<=k<=8, 0<=r<k, lo<=hi, n<=40000. Target O(n log n) or better. No third-party packages.",
            lambda answer: catalog.run_python_harness(answer, harness, timeout=6),
        )
    )
    if answers is not None:
        answers["H4_windows"] = inspect.getsource(count_windows)
    return tasks


def coupon_routes(n, edges):
    graph = [[] for _ in range(n)]
    for u, v, w in edges:
        graph[u].append((v, w))
    costs = [[float("inf")] * 2 for _ in graph]
    counts = [[0, 0] for _ in graph]
    costs[0][0], counts[0][0] = 0, 1
    for u, out in enumerate(graph):
        for v, w in out:
            for before, after, price in ((0, 0, w), (0, 1, w // 2), (1, 1, w)):
                if costs[u][before] == float("inf"):
                    continue
                value = costs[u][before] + price
                if value < costs[v][after]:
                    costs[v][after], counts[v][after] = value, counts[u][before]
                elif value == costs[v][after]:
                    counts[v][after] = (counts[v][after] + counts[u][before]) % 1009
    return (-1, 0) if costs[-1][1] == float("inf") else (costs[-1][1], counts[-1][1])


def validation_tasks(answers):
    """A second sealed set, prepared after diagnosing the first run's format failure."""
    tasks = []
    exact = partial(exact_task, tasks, answers)
    words = []
    for chars in itertools.product("012", repeat=10):
        word = "".join(chars)
        if (
            word.count("2") == 3
            and "010" not in word
            and "22" not in word
            and int(word, 3) % 7 == 4
        ):
            words.append(word)
    exact(
        "V1_words",
        "A length-10 word over ordered digits 0,1,2 (leading zeros allowed) has exactly "
        "three 2s, contains neither substring 010 nor 22, and its base-3 value is congruent to 4 modulo 7. "
        'Return {"count":int,"first":str,"last":str}, using lexicographic order and preserving leading zeros.',
        dict(count=len(words), first=min(words), last=max(words)),
    )
    packs = [
        (2, 4, 9),
        (3, 2, 8),
        (1, 5, 7),
        (4, 1, 7),
        (5, 4, 13),
        (2, 3, 8),
        (4, 2, 9),
        (1, 2, 5),
        (2, 2, 6),
        (3, 3, 9),
        (1, 1, 3),
        (3, 1, 6),
    ]
    profits = Counter()
    for items in itertools.combinations(enumerate(packs), 5):
        idx = [i for i, _ in items]
        if (
            any(i + 1 == j for i, j in zip(idx, idx[1:]))
            or sum(a for _, (a, b, c) in items) > 14
            or sum(b for _, (a, b, c) in items) > 14
        ):
            continue
        profits[sum(c for _, (a, b, c) in items)] += 1
    top = max(profits)
    exact(
        "V2_packs",
        f"Ordered packs (mass, volume, profit) = {packs}. Select exactly five distinct packs "
        "with no two adjacent indices. Total mass and total volume must each be <=14. "
        'Return {"max_profit":int,"ways_at_max":int,"feasible_count":int}.',
        dict(max_profit=top, ways_at_max=profits[top], feasible_count=profits.total()),
    )
    rng = random.Random(5742301)
    pairs = []
    for _ in range(110):
        n = rng.randrange(2, 9)
        edges = [
            (u, v, rng.randrange(2, 10))
            for u in range(n)
            for v in range(u + 1, n)
            for _ in range(rng.choice((0, 0, 1, 1, 2)))
        ]
        costs = []

        def visit(u, weights):
            if u == n - 1:
                costs.extend(sum(weights) - w + w // 2 for w in weights)
            for a, b, w in edges:
                if a == u:
                    visit(b, weights + [w])

        visit(0, [])
        expected = (min(costs), costs.count(min(costs)) % 1009) if costs else (-1, 0)
        pairs.append(((n, edges), expected))
    harness = (
        f"pairs={pairs!r}\n"
        "hits=sum(coupon_routes(*args)==want for args,want in pairs)\n"
        "hits+=coupon_routes(3501,[(i,i+1,4) for i in range(3500)])==(13998,3500%1009)\n"
        "import json\nprint('EVAL_RESULT '+json.dumps(dict(passed=hits,total=len(pairs)+1)))"
    )
    tasks.append(
        EvalTask(
            "V3_coupon",
            "algo",
            "Minimum-price routes and multiplicities",
            1,
            True,
            "Return only self-contained Python code.",
            "Implement coupon_routes(n,edges). Directed edges (u,v,w) satisfy 0<=u<v<n, integer w>=2, "
            "and parallel edges are distinct even for identical tuples. Travel from 0 to n-1, applying a "
            "coupon on exactly one traversed edge to pay floor(w/2) for it. Return a Python tuple "
            "(minimum total price, number of optimal (edge path, coupon placement) pairs modulo 1009). "
            "Return (-1,0) if unreachable. n>=2, up to 40000 vertices, 200000 edges in any order. Aim O(n+m).",
            lambda answer: catalog.run_python_harness(answer, harness, timeout=6),
        )
    )
    answers["V3_coupon"] = inspect.getsource(coupon_routes)
    return tasks
