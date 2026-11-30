"""Spend additional computation only when the swarm's own execution evidence is missing."""

import ast
import asyncio
from collections import Counter
import json
import re

import apex_sandbox
from apex_utils import extract_code_block, extract_json_object


def _valid_py_syntax(source: str) -> bool:
    if not source or not source.strip():
        return False
    try:
        ast.parse("from __future__ import annotations\n" + source)
        return True
    except SyntaxError:
        return False


async def recover_json(swarm, answer, executions):
    examples = {}
    for row in executions:
        error = row.get("error", "").strip().splitlines()[-1:] or ["No printed JSON"]
        examples.setdefault(error[0], row.get("source", ""))
    repairs = list(examples.items())[:3]
    if not repairs:
        repairs = [("No printed JSON", "")]
    jobs = [
        swarm.ask(
            "audit_program",
            "Solve every requested field with short executable Python. "
            "Use only the Python standard library, finish all definitions, call your solver and print one JSON object. "
            "Remove unused imports. A previous attempt produced this runtime diagnostic:\n"
            + err
            + "\nPrevious partial source:\n"
            + code[:5500],
            5632,
            896,
        )
        for err, code in repairs
    ]
    jobs.append(
        swarm.ask(
            "audit_program",
            "Start from scratch. Compute the requested values in independent small "
            "functions with exhaustive enumeration or exact arithmetic. Write compact complete Python "
            "stdlib code and print the requested JSON. No commentary.",
            5632,
            896,
        )
    )
    programs = await asyncio.gather(*jobs)
    votes = Counter()
    for program in dict.fromkeys(programs):
        proc = await asyncio.to_thread(
            apex_sandbox.execute, extract_code_block(program), timeout=9
        )
        result = extract_json_object(proc.stdout) if proc.returncode == 0 else None
        swarm.trace.append(
            dict(
                stage="repair_execution",
                status=proc.returncode,
                stdout=proc.stdout[-2048:],
                error=proc.stderr[-512:],
            )
        )
        if isinstance(result, dict):
            votes[json.dumps(result, sort_keys=True, ensure_ascii=False)] += 1
    if votes:
        return votes.most_common(1)[0][0]
    return answer


async def review_code(swarm, answer, last):
    kind = swarm.p.kind
    js = kind == "js"
    node = swarm.node if js else None
    lang = "JavaScript" if js else "Python"
    if last.get("stage") == "cascade_fast_hit":
        return answer
    original = last["candidates"]
    vectors = last["vectors"]
    trunc_list = last.get("truncated") or [False] * len(original)
    if answer in original:
        idx = original.index(answer)
        vec = vectors[idx]
        is_trunc = idx < len(trunc_list) and trunc_list[idx]
        min_vec = 1 if (getattr(swarm, "skip_stage_a", False) and not last.get("stdio_examples")) else 3
        if len(vec) >= min_vec and all(vec) and not is_trunc:
            return answer
    # Each new test writer receives the public specification alone.
    test_jobs = [
        swarm.ask(
            "blind_test",
            f"Write concise executable top-level {lang} assertions (15-35 lines max) for the ORIGINAL exact "
            "signature. Read every field type, container shape and indexing rule literally. Build small "
            "valid inputs whose expected result is 100% certain by simple hand calculation. "
            "The solution API is already defined in this scope. Include an assertion that actually calls it. "
            "Do not import or implement the solution. Focus on " + angle,
            3072,
            128,
        )
        for angle in (
            "a minimal normal example",
            "two interacting constraints",
            "a boundary and one tiny check",
        )
    ]
    t0_idx = len(swarm.trace)
    work = await asyncio.gather(
        swarm.ask(
            "independent",
            "Solve the problem cleanly from scratch adhering literally to the specification. "
            "Keep the solution concise, complete, and bug-free. Output only the code.",
            6144,
            1280,
            direct=False,
        ),
        swarm.ask(
            "spec_repair",
            "Review the following implementation literally against the original specification. "
            "Write a CONCISE, CLEAN, COMPLETE corrected solution (under 220 lines, no verbose comments, never truncate). "
            "Check the exact input schema, state transitions, tie rules and complexity. Output only the solution.\n"
            + answer,
            6144,
            1024,
        ),
        *test_jobs,
    )
    work_trunc = {}
    for w_i, stage_name in enumerate(("independent", "spec_repair")):
        matched = [r for r in swarm.trace[t0_idx:] if r.get("stage") == stage_name]
        work_trunc[w_i] = bool(matched and matched[0].get("finish") == "length")

    def source(s):
        s = extract_code_block(s, kind)
        return re.sub(r"^\s*export\s+(?:default\s+)?", "", s, flags=re.M) if js else s

    # Include top alternative Wave-2 candidate(s) so fresh review tests can rescue ties!
    cand_trunc = {}
    if answer in original:
        a_idx = original.index(answer)
        cand_trunc[answer] = a_idx < len(trunc_list) and trunc_list[a_idx]
    top_wave2 = []
    if original and vectors:
        order = sorted(
            range(len(original)),
            key=lambda i: (
                vectors[i][0] if vectors[i] else False,
                not (i < len(trunc_list) and trunc_list[i]),
                sum(vectors[i]) if vectors[i] else 0,
            ),
            reverse=True,
        )
        for i in order[:3]:
            if original[i]:
                top_wave2.append(original[i])
                cand_trunc.setdefault(original[i], i < len(trunc_list) and trunc_list[i])

    work_cands = [source(x) for x in work[:2]]
    for w_i, wc in enumerate(work_cands):
        if wc:
            cand_trunc[wc] = work_trunc[w_i]

    candidates = list(
        dict.fromkeys(s for s in [answer, *top_wave2, *work_cands] if s)
    )
    suites = list(
        dict.fromkeys(s for s in [*last["suites"], *(source(x) for x in work[2:])] if s)
    )
    rescued = set(last.get("rescued_suites") or ())
    stdio_examples = last.get("stdio_examples") or []
    gate = asyncio.Semaphore(4)
    end = "console.log('APEX_COMPLETE')" if js else "print('APEX_COMPLETE')"

    async def check_detail(candidate, test):
        program = candidate + "\n\n" + test + "\n" + end
        if not js and "from __future__ import annotations" not in candidate:
            program = "from __future__ import annotations\n" + program
        async with gate:
            proc = await asyncio.to_thread(
                apex_sandbox.execute, program, node=node, timeout=5
            )
        return (proc.returncode == 0 and proc.stdout.rstrip().endswith("APEX_COMPLETE")), proc.stderr

    async def check(candidate, test):
        ok, _ = await check_detail(candidate, test)
        return ok

    async def suite_valid(test):
        if test in rescued:
            return True
        if not test or not test.strip():
            return False
        if not js and not _valid_py_syntax(test):
            return False
        ok, err = await check_detail("", test)
        return (not ok) and ("SyntaxError" not in err)

    valid_flags = await asyncio.gather(*(suite_valid(test) for test in suites))
    suites = [s for s, ok in zip(suites, valid_flags) if ok]

    async def check_stdio(candidate, sample_input, expected):
        async with gate:
            proc = await asyncio.to_thread(
                apex_sandbox.execute, candidate, input_text=sample_input, timeout=4
            )
        actual_lines = [line.rstrip() for line in proc.stdout.strip().splitlines()]
        expected_lines = [line.rstrip() for line in expected.strip().splitlines()]
        return proc.returncode == 0 and actual_lines == expected_lines

    # A stdin program is validated by running the published examples rather than with an empty stdin.
    async def test_candidate(c):
        if not stdio_examples:
            return await asyncio.gather(*(check(c, s) for s in ["", *suites]))
        results = await asyncio.gather(
            *(check(c, s) for s in suites),
            *(check_stdio(c, sample_input, expected) for sample_input, expected in stdio_examples),
        )
        return [_valid_py_syntax(c), *results]

    matrix = await asyncio.gather(*(test_candidate(c) for c in candidates))
    # Drop suites that fail on 100% of syntactically valid candidates (broken test / wrong signature)
    valid_rows = [v for v in matrix if v and v[0]]
    if suites and valid_rows:
        keep_idx = [j for j, s in enumerate(suites) if s in rescued or any(v[1 + j] for v in valid_rows)]
        if len(keep_idx) < len(suites):
            public_offset = 1 + len(suites)
            suites = [suites[j] for j in keep_idx]
            matrix = [[v[0], *(v[1 + j] for j in keep_idx), *v[public_offset:]] for v in matrix]

    ranks = [
        (v[0], sum(v[1 + len(suites):]), not cand_trunc.get(c, False), sum(v[1:]))
        for c, v in zip(candidates, matrix)
    ]
    top = [i for i, score in enumerate(ranks) if score == max(ranks)]
    winner = (
        candidates[top[0]]
        if len(top) == 1
        else await swarm.tournament([candidates[i] for i in top[:4]])
    )
    swarm.matrix.append(
        dict(
            stage="contract_review",
            suites=suites,
            rescued_suites=[s for s in suites if s in rescued],
            stdio_examples=stdio_examples,
            candidates=candidates,
            vectors=matrix,
            selected=candidates.index(winner),
        )
    )
    return winner


async def review(swarm, answer):
    if swarm.p.kind == "json":
        executions = [x for x in swarm.trace if x["stage"] == "execution"]
        if executions and not any(
            x["status"] == 0 and isinstance(extract_json_object(x["stdout"]), dict)
            for x in executions
        ):
            return await recover_json(swarm, answer, executions)
    if swarm.p.kind in ("python", "js") and swarm.matrix:
        return await review_code(swarm, answer, swarm.matrix[-1])
    return answer
