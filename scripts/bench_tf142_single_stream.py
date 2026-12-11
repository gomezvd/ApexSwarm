#!/usr/bin/env python3
"""Benchmark single-stream user-visible tok/s + DFlash2 metrics on TensorFold 1.4.2 / Splash."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

_APEX_ROOT = Path(__file__).resolve().parents[1]
if str(_APEX_ROOT) not in sys.path:
    sys.path.insert(0, str(_APEX_ROOT))

from scripts.bench_v3_e2e_visible_tps import BENCHMARK_PROMPTS

DEFAULT_TF142 = "/Users/gomezvd/next-lm_v1.0/runtime/tensorfold-1.4.2/tensorfold-1.4.2-macos-arm64/bin/tensorfold-native"


def bench_running_endpoint(
    label: str,
    url: str,
    model_name: str,
    *,
    max_tokens: int = 256,
    extra_body: dict | None = None,
) -> dict:
    # Warmup
    wbody = {
        "model": model_name,
        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
        "max_tokens": 32,
        "temperature": 0.0,
    }
    if extra_body:
        wbody.update(extra_body)
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(wbody).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        r.read()

    results = {}
    for pname, prompt in BENCHMARK_PROMPTS.items():
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if extra_body:
            body.update(extra_body)
        req = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t_req = time.perf_counter()
        t_first = None
        t_last = None
        chunks = 0
        usage = {}
        timings = {}
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
                ch = (obj.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
        t_end = time.perf_counter()
        n_tok = int(usage.get("completion_tokens") or chunks)
        ttft_ms = ((t_first - t_req) * 1000.0) if t_first else 0.0
        gen_s = max(1e-6, (t_last - t_first)) if (t_first and t_last and t_last > t_first) else max(1e-6, t_end - t_req)
        vis_tps = max(1, n_tok - 1) / gen_s
        e2e_tps = n_tok / max(1e-6, t_end - t_req)
        results[pname] = {
            "tokens": n_tok,
            "visible_tps": round(vis_tps, 2),
            "e2e_tps": round(e2e_tps, 2),
            "ttft_ms": round(ttft_ms, 1),
            "timings": timings,
        }
        print(
            f"  - {pname:18s}: visible={vis_tps:7.2f} tok/s | e2e={e2e_tps:7.2f} tok/s | ttft={ttft_ms:6.1f}ms | toks={n_tok}",
            flush=True,
        )

    metrics_lines = []
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=3) as r:
            for ln in r.read().decode("utf-8", errors="ignore").splitlines():
                if not ln.startswith("#") and any(k in ln.lower() for k in ("draft", "accept", "spec", "mtp", "decode", "tok")):
                    metrics_lines.append(ln)
    except Exception:
        pass

    mean_v = sum(r["visible_tps"] for r in results.values()) / len(results)
    mean_e = sum(r["e2e_tps"] for r in results.values()) / len(results)
    print(f"  >> MEAN {label}: visible={mean_v:.2f} tok/s | e2e={mean_e:.2f} tok/s", flush=True)
    for ml in metrics_lines[:10]:
        print("    [metric]", ml, flush=True)
    return {
        "label": label,
        "mean_visible_tps": round(mean_v, 2),
        "mean_e2e_tps": round(mean_e, 2),
        "prompts": results,
        "metrics": metrics_lines[:25],
    }


def run_tf_server_bench(
    label: str,
    model_path: str,
    *,
    port: int = 18991,
    tf_bin: str = DEFAULT_TF142,
    drafter_path: str | None = None,
    drafter_bits: int = 4,
    extra_env: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
    extra_body: dict | None = None,
    max_tokens: int = 256,
    run_frontier_tasks: str | None = None,
) -> dict:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    cmd = [
        tf_bin, "serve", model_path,
        "--host", "127.0.0.1", "--port", str(port),
        "--name", label,
        "--parallel", "1",
        "--context", "16384",
        "--prompt-cache-gib", "2",
        "--keep-warm", "0", "--idle-unload", "0",
        "--no-update-check",
        "--metrics-open",
    ]
    if drafter_path:
        cmd += ["--drafter", drafter_path, "--drafter-bits", str(drafter_bits)]
    if extra_args:
        cmd += extra_args
    log_path = _APEX_ROOT / "benchmarks" / f"tf142_{label}.log"
    print(f"\n[launch] {label} | env={extra_env or {}} | cmd={cmd}", flush=True)
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)

    url = f"http://127.0.0.1:{port}"
    try:
        t0 = time.perf_counter()
        ready = False
        while time.perf_counter() - t0 < 180:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="ignore")[-1500:]
                raise RuntimeError(f"Server {label} exited ({proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"{url}/v1/models", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            tail = log_path.read_text(errors="ignore")[-1500:]
            raise TimeoutError(f"Server {label} timed out:\n{tail}")
        load_s = round(time.perf_counter() - t0, 2)
        print(f"[ready] {label} loaded in {load_s}s", flush=True)
        # Print startup summary lines from log
        log_head = log_path.read_text(errors="ignore").splitlines()[:25]
        for ln in log_head:
            if any(k in ln.lower() for k in ("metal", "nax", "tfq", "exl3", "dflash", "mtp", "ple", "vram", "memory", "drafter", "backend", "load")):
                print("  [srv]", ln, flush=True)

        out = bench_running_endpoint(label, url, label, max_tokens=max_tokens, extra_body=extra_body)
        out["load_sec"] = load_s
        out["server_log_head"] = log_head

        if run_frontier_tasks:
            cat_dir = _APEX_ROOT / "benchmarks" / f"probe_{label}"
            print(f"[probe] Running v3.1-extreme subset ({run_frontier_tasks}) on {label} ...", flush=True)
            p_cmd = [
                sys.executable,
                str(_APEX_ROOT / "scripts" / "llm_eval_catalog_v3.py"),
                "--endpoint", f"{url}/v1",
                "--model", label,
                "--thinking", "off",
                "--tasks", run_frontier_tasks,
                "--catalog-dir", str(cat_dir),
            ]
            p_res = subprocess.run(p_cmd, capture_output=True, text=True, timeout=300)
            out["frontier_probe_rc"] = p_res.returncode
            out["frontier_probe_tail"] = (p_res.stdout or "")[-2000:]
            print(out["frontier_probe_tail"][-800:], flush=True)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--drafter", default=None)
    p.add_argument("--drafter-bits", type=int, default=4)
    p.add_argument("--port", type=int, default=18991)
    p.add_argument("--metal4", action="store_true")
    p.add_argument("--q8-backbone", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--thinking-budget", type=int, default=None)
    p.add_argument("--thinking-reserve", type=int, default=None)
    p.add_argument("--no-drafts", action="store_true")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--frontier-tasks", default=None)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    extra_env = {}
    if args.metal4:
        extra_env["TF_METAL4"] = "1"
    if args.q8_backbone:
        extra_env["TF_QWEN4_Q8_BACKBONE"] = "1"
    extra_args = []
    if args.no_thinking:
        extra_args.append("--no-thinking")
    if args.thinking_budget is not None:
        extra_args += ["--thinking-budget", str(args.thinking_budget)]
    if args.thinking_reserve is not None:
        extra_args += ["--thinking-reserve", str(args.thinking_reserve)]
    if args.no_drafts:
        extra_args.append("--no-drafts")

    res = run_tf_server_bench(
        args.label,
        args.model,
        port=args.port,
        drafter_path=args.drafter,
        drafter_bits=args.drafter_bits,
        extra_env=extra_env,
        extra_args=extra_args,
        max_tokens=args.max_tokens,
        run_frontier_tasks=args.frontier_tasks,
    )
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
