"""Benchmark ApexSwarm on v3.1-extreme or the independent Codex reference suite."""

import argparse
import asyncio
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import aiohttp
import apex_reference
import apex_review
import apex_sandbox
from apex_swarm import Problem, Swarm
import llm_eval_catalog_v3 as catalog


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, record):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    tmp.replace(path)


def locked_graders():
    stack = ExitStack()
    for name in ("run_python_harness", "run_node_harness"):
        fn = getattr(catalog.v2, name)
        stack.enter_context(
            patch.object(catalog.v2, name, partial(fn, runner=apex_sandbox.run))
        )
    return stack


async def evaluate(args):
    references = {}
    if args.suite == "validation":
        tasks = apex_reference.validation_tasks(references)
    elif args.suite == "reference":
        tasks = apex_reference.build_tasks(references)
    else:
        tasks = catalog.build_tasks()
    if args.tasks:
        ids = {t.task_id.split("_")[0] for t in tasks}
        if set(args.tasks) - ids:
            raise ValueError(f"Unknown tasks: {set(args.tasks) - ids}")
        tasks = [t for t in tasks if t.task_id.split("_")[0] in args.tasks]
    config = dict(
        suite=args.suite,
        model=args.model,
        lanes=args.lanes,
        paired=args.paired,
        endpoint=args.endpoint,
        tasks=[t.task_id for t in tasks],
        hashes={
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(apex_reference.__file__),
                Path(apex_sandbox.__file__),
                Path(apex_review.__file__),
                Path(__file__).with_name("apex_swarm.py"),
                Path(catalog.__file__),
                Path(catalog.v2.__file__),
            )
        },
    )
    if args.from_drafts:
        prior_config = json.loads((args.from_drafts / "config.json").read_text())
        for field in ("suite", "model", "endpoint", "lanes", "paired", "tasks"):
            if prior_config[field] != config[field]:
                raise ValueError(f"Draft run differs on {field}")
        for filename in (
            "llm_eval_catalog_v3.py",
            "llm_eval_catalog.py",
            "apex_reference.py",
            "apex_sandbox.py",
        ):
            if prior_config["hashes"][filename] != config["hashes"][filename]:
                raise ValueError(f"Draft protocol differs on {filename}")
        config["from_drafts"] = str(args.from_drafts.resolve())
        config["draft_manifest_sha256"] = digest(args.from_drafts / "config.json")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError(
            "Run directory has a different configuration; choose another --out"
        )
    save(manifest, config)
    rows = []
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=900)
    ) as session:
        async with session.get(args.endpoint + "/v1/models") as response:
            response.raise_for_status()
            if args.model not in [m["id"] for m in (await response.json())["data"]]:
                raise ValueError("Requested model is not served at this endpoint")
        for task in tasks:
            path = args.out / (task.task_id + ".json")
            if path.exists():
                record = json.loads(path.read_text())
            else:
                public = Problem(task.system_prompt, task.user_prompt)
                swarm = Swarm(session, args.endpoint, args.model, public, args.lanes)
                record = dict(task=task.task_id, weight=task.weight)
                draft_path = args.from_drafts / path.name if args.from_drafts else None
                has_draft = draft_path is not None and draft_path.exists()
                if args.paired and not has_draft:
                    base = Swarm(session, args.endpoint, args.model, public, 1)
                    base_answer = await base.ask("single", "", 4096, 768, direct=True)
                    record["single"] = dict(answer=base_answer, trace=base.trace)
                start = time.monotonic()
                prior_seconds = 0
                if has_draft:
                    prior = json.loads(draft_path.read_text())
                    if prior.get("reviewed") or prior["task"] != task.task_id:
                        raise ValueError(f"Invalid draft input: {draft_path}")
                    # Only prior generations and public execution evidence enter the review.
                    draft = prior["swarm"]
                    swarm.trace, swarm.matrix = draft["trace"], draft["matrix"]
                    prior_seconds = draft["seconds"]
                    record["draft_sha256"] = digest(draft_path)
                    if args.paired:
                        record["single"] = {
                            k: prior["single"][k] for k in ("answer", "trace")
                        }
                    answer = await apex_review.review(swarm, draft["answer"])
                else:
                    answer = await swarm.solve()
                record["reviewed"] = True
                record["swarm"] = dict(
                    answer=answer,
                    trace=swarm.trace,
                    matrix=swarm.matrix,
                    seconds=prior_seconds + time.monotonic() - start,
                )
                if references:
                    record["codex"] = dict(answer=references[task.task_id])
                # All answers have been selected. Only this outer layer can access the official grader.
                for arm in ("single", "swarm", "codex"):
                    if arm in record:
                        fraction, detail = task.grader(record[arm]["answer"])
                        record[arm].update(
                            fraction=fraction,
                            points=round(task.weight * fraction, 2),
                            detail=detail,
                        )
                save(path, record)
            row = dict(task=task.task_id, weight=task.weight)
            for arm in ("single", "swarm", "codex"):
                if arm in record:
                    val = record[arm]
                    row[arm] = dict(
                        points=val["points"],
                        detail=val["detail"],
                        tokens=sum(
                            (x.get("usage") or {}).get("completion_tokens", 0)
                            for x in val.get("trace", [])
                        ),
                        seconds=round(
                            val.get(
                                "seconds",
                                sum(x.get("seconds", 0) for x in val.get("trace", [])),
                            ),
                            2,
                        ),
                    )
            rows.append(row)
            print(
                task.task_id,
                {a: row[a]["points"] for a in ("single", "swarm", "codex") if a in row},
                flush=True,
            )
            save(
                args.out / "results.json",
                dict(
                    completed=len(rows),
                    planned=len(tasks),
                    max_points=sum(r["weight"] for r in rows),
                    planned_points=sum(t.weight for t in tasks),
                    points={
                        a: round(sum(r[a]["points"] for r in rows), 2)
                        for a in ("single", "swarm", "codex")
                        if a in row
                    },
                    rows=rows,
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint", default="http://127.0.0.1:18936")
    p.add_argument("--model", default="inkling-apex-0325")
    p.add_argument(
        "--suite",
        choices=["reference", "validation", "v3.1-extreme"],
        default="v3.1-extreme",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--from-drafts",
        type=Path,
        help="Apply the public execution review to a compatible saved draft run",
    )
    p.add_argument(
        "--lanes", default=20, type=int, choices=range(4, 65), metavar="4..64"
    )
    p.add_argument(
        "--paired",
        action="store_true",
        help="Also run a fresh single-shot on the same backend",
    )
    p.add_argument("--tasks", nargs="+", help="Optional task prefixes, e.g. L1 M2")
    args = p.parse_args()
    with locked_graders():
        asyncio.run(evaluate(args))
