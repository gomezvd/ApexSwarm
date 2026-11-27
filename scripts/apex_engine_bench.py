"""Benchmark one local Inkling server at a time, using server-reported output tokens."""

import argparse
import asyncio
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path.home() / ".cache/kapitsa/models/inkling-2-mini-nvfp4"
PORT = 18935
URL = f"http://127.0.0.1:{PORT}"


async def request(session, model, lane, limit):
    prompt = "Design a deterministic simulation with a seed, fixed timestep, and replay log. "
    payload = dict(
        model=model,
        messages=[
            dict(role="system", content=prompt * 12),
            dict(role="user", content=f"Describe 15 test scenarios for module {lane}."),
        ],
        temperature=0,
        max_tokens=limit,
        stream=True,
        stream_options={"include_usage": True},
    )
    start = time.perf_counter()
    first = None
    usage = {}
    reason = None
    async with session.post(URL + "/v1/chat/completions", json=payload) as response:
        if response.status != 200:
            raise RuntimeError(f"{response.status}: {(await response.text())[:400]}")
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            choice = (event.get("choices") or [{}])[0]
            delta = choice.get("delta", {})
            if first is None and any(
                delta.get(k) for k in ("content", "reasoning", "reasoning_content")
            ):
                first = time.perf_counter() - start
            usage = event.get("usage") or usage
            reason = choice.get("finish_reason") or reason
    if first is None or not reason or not usage.get("completion_tokens"):
        raise RuntimeError(f"Incomplete stream: {reason=} {usage=} {first=}")
    return dict(
        tokens=usage["completion_tokens"], prompt=usage["prompt_tokens"], ttft=first
    )


async def bench(args, log, report):
    if args.engine == "tf135":
        command = [
            str(ROOT / ".runtime/tensorfold-1.3.5/bin/tensorfold-native"),
            "serve",
            str(WEIGHTS),
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--parallel",
            str(args.capacity),
            "--context",
            str(args.context),
            "--drafter",
            str(WEIGHTS),
            "--no-update-check",
            "--name",
            args.engine,
        ]
    else:
        env = ".venv" if args.engine == "mlx0322" else ".runtime/apex-mlx0325"
        command = [
            str(ROOT / env / "bin/python"),
            "-u",
            "-m",
            "inkling_lab.server",
            "--port",
            str(PORT),
            "--model-name",
            args.engine,
            "--max-lanes",
            str(args.capacity),
            "--model-dir",
            str(WEIGHTS),
        ]
    report["command"] = command
    with subprocess.Popen(
        command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
    ) as proc:
        try:
            timeout = aiohttp.ClientTimeout(total=600)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                for _ in range(240):
                    if proc.poll() is not None:
                        raise RuntimeError(f"Server exit {proc.returncode}, see log")
                    try:
                        async with session.get(URL + "/v1/models") as r:
                            ids = [m["id"] for m in (await r.json())["data"]]
                            if args.engine not in ids:
                                raise RuntimeError(f"Unexpected server: {ids}")
                            break
                    except aiohttp.ClientConnectionError:
                        await asyncio.sleep(0.5)
                else:
                    raise TimeoutError("Server did not start")
                await request(session, args.engine, 0, 8)
                for n in args.widths:
                    for rep in range(args.repeats):
                        start = time.perf_counter()
                        rows = await asyncio.gather(
                            *(
                                request(session, args.engine, i, args.tokens)
                                for i in range(n)
                            )
                        )
                        wall = time.perf_counter() - start
                        total = sum(row["tokens"] for row in rows)
                        row = dict(
                            lanes=n,
                            repeat=rep + 1,
                            tokens=total,
                            seconds=wall,
                            tok_s=total / wall,
                            p95_ttft=sorted(r["ttft"] for r in rows)[
                                math.ceil(0.95 * n) - 1
                            ],
                            requests=rows,
                        )
                        report["waves"].append(row)
                        args.out.write_text(json.dumps(report, indent=2))
                        print(
                            f"{args.engine} width={n} rep={rep + 1}: {total / wall:.1f} tok/s, p95 {row['p95_ttft']:.2f}s",
                            flush=True,
                        )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("tf135", "mlx0322", "mlx0325"))
    parser.add_argument("--capacity", type=int, default=64)
    parser.add_argument(
        "--context", type=int, default=8192, help="TensorFold context per stream"
    )
    parser.add_argument("--widths", nargs="+", type=int, default=[1, 8, 16, 20, 64])
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = dict(
        engine=args.engine, capacity=args.capacity, max_tokens=args.tokens, waves=[]
    )
    with args.out.with_suffix(".log").open("w") as log:
        try:
            asyncio.run(bench(args, log, report))
        except Exception as exc:
            report["error"] = str(exc)
            print(exc, file=sys.stderr)
            sys.exit(1)
        finally:
            args.out.write_text(json.dumps(report, indent=2))
