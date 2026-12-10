"""OpenAI-compatible streaming HTTP server for the Inkling-Lab MLX + Custom Metal engine.

Supports BOTH:
- Single active request -> Full-speed lossless DSpark Top-128 speculation (~80-103 tok/s)
- 2..64 concurrent requests -> True Continuous Batching with Zero-Copy Shared Prefix KV,
  Pooled Quantized Sliding (`k8v4`/`k4v4`) + Global (`tiered`/`k4v4`) Hadamard KV!

Compatible with `scripts/llm_eval_catalog_v3.py`, `scripts/swarm_forge_engine.py`, and OpenAI SDKs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from typing import Any

import mlx.core as mx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .batch_engine import BatchRequest, ContinuousBatchEngine
from .dflash2 import DFlash2Drafter, find_local_dflash2_dir, load_dflash2
from .dspark import DSparkDrafter, load_dspark
import os

from .loader import DEFAULT_MODEL_DIR, apply_expert_adapter, load_inkling
from .loopcd import LoopCDConfig, parse_loopcd_config
from .model import Model
from .spec_decode import (
    GenStats,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_END_SAMPLING,
    TOK_MESSAGE_MODEL,
)


TOK_INVOKE_TOOL_JSON = 200049
TOK_INVOKE_TOOL_TEXT = 200057


def _canonicalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI chat messages for Inkling-2-Mini's Jinja chat_template.

    In particular, Inkling's template requires `tool_calls[*].function.arguments` to be a
    parsed dict (not a JSON string) and maps `developer` role to `system`.
    """
    out: list[dict[str, Any]] = []
    for raw in messages:
        msg = dict(raw)
        if msg.get("role") == "developer":
            msg["role"] = "system"
        if msg.get("role") == "tool" and msg.get("content") is None:
            msg["content"] = ""
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            fixed_tcs = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        fn["arguments"] = {"_raw": args}
                elif args is None or not isinstance(args, dict):
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                fixed_tcs.append(tc_copy)
            msg["tool_calls"] = fixed_tcs
        out.append(msg)
    return out


def _parse_inkling_tool_json(raw_text: str) -> tuple[str, dict[str, Any]] | None:
    """Parse Inkling `<|content_invoke_tool_json|>` payload `{"name": "...", "args": {...}}`."""
    text = raw_text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s < 0 or e <= s:
            return None
        try:
            obj = json.loads(text[s : e + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("args")
    if args is None:
        args = obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"_raw": args}
    if not isinstance(args, dict):
        args = {}
    return obj["name"], args


class InklingEngine:
    def __init__(
        self,
        model_dir: str = str(DEFAULT_MODEL_DIR),
        *,
        max_lanes: int = 64,
        kv_mode: str = "tiered",
        sliding_kv_mode: str = "k8v4",
        use_dspark: bool = True,
        drafter_kind: str = "dspark",
        dflash2_dir: str | None = None,
        photon_draft_dir: str | None = None,
        photon_adaptive_k: bool = False,
        photon_fuse_bits: int = 4,
        phrase_draft_dir: str | None = None,
        use_splice: bool = False,
        enable_prefix_cache: bool = True,
        k_schedule: tuple[int, int, int, int, int] | None = None,
        bank_extrap_alpha: float = 0.0,
        quantize_dense_bits: int | None = 8,
        quantize_lm_head_bits: int | None = 8,
        quantize_embed_bits: int | None = 8,
        quantize_mxfp8_bits: int | None = 5,
        soft_boundary_grace: int = 0,
        use_suffix: bool = False,
        default_loop_cd: LoopCDConfig | None = None,
        expert_adapter: str | None = None,
        moespec_budget: int | None = None,
        model_name: str = "inkling-2-mini-lab",
    ):
        self.max_lanes = max_lanes
        self.kv_mode = kv_mode
        self.sliding_kv_mode = sliding_kv_mode
        self.k_schedule = k_schedule
        self.bank_extrap_alpha = bank_extrap_alpha
        self.default_loop_cd = default_loop_cd if default_loop_cd is not None else parse_loopcd_config(os.environ.get("APEX_MLX_LOOP_CD"))
        self.model_name = model_name

        self.model: Model
        self.model, self.tok = load_inkling(
            model_dir,
            quantize_dense_bits=quantize_dense_bits,
            quantize_lm_head_bits=quantize_lm_head_bits,
            quantize_embed_bits=quantize_embed_bits,
            quantize_mxfp8_bits=quantize_mxfp8_bits,
            fuse=True,
            verbose=True,
        )
        eff_adapter = expert_adapter or os.environ.get("APEX_MLX_EXPERT_ADAPTER")
        if eff_adapter:
            apply_expert_adapter(self.model, eff_adapter, verbose=True)
        if moespec_budget is not None:
            self.model.set_moespec_budget(moespec_budget)
        self.moespec_budget = self.model.get_moespec_budget()
        self.dspark: DSparkDrafter | DFlash2Drafter | None = None
        self.photon_drafter: Any | None = None
        self.phrase_drafter: Any | None = None
        self.use_splice = bool(
            use_splice
            or drafter_kind == "splice"
            or os.environ.get("APEX_SPLICE_DRAFT", "").strip().lower() in ("1", "true", "yes", "on")
        )
        self.photon_adaptive_k = bool(
            photon_adaptive_k
            or os.environ.get("APEX_PHOTON_ADAPTIVE_K", "").strip().lower() in ("1", "true", "yes", "on")
        )
        self.drafter_kind = drafter_kind if (use_dspark and drafter_kind != "none") else "none"
        if use_dspark and drafter_kind != "none":
            if drafter_kind == "photon":
                from .photon_draft import load_photon_drafter

                target_h = getattr(getattr(self.model.args, "text", self.model.args), "hidden_size", None)
                self.photon_drafter = load_photon_drafter(
                    photon_draft_dir,
                    fuse_bits=photon_fuse_bits,
                    target_hidden_size=target_h,
                    verbose=True,
                )
            elif drafter_kind == "phrase":
                from .phrase_draft import PhraseTreeDrafter, find_local_phrase_draft_dir

                pdir = find_local_phrase_draft_dir(phrase_draft_dir)
                if pdir is None:
                    raise FileNotFoundError(f"PhraseTreeDrafter checkpoint not found (preferred={phrase_draft_dir!r})")
                self.phrase_drafter = PhraseTreeDrafter.from_pretrained(pdir)
                self.drafter_kind = "phrase"
            elif drafter_kind == "splice":
                if phrase_draft_dir:
                    from .phrase_draft import PhraseTreeDrafter, find_local_phrase_draft_dir

                    pdir = find_local_phrase_draft_dir(phrase_draft_dir)
                    if pdir is not None:
                        self.phrase_drafter = PhraseTreeDrafter.from_pretrained(pdir)
                self.use_splice = True
                self.drafter_kind = "splice"
            elif drafter_kind == "dflash2" or (drafter_kind == "auto" and find_local_dflash2_dir() is not None):
                self.dspark = load_dflash2(self.model, dflash2_dir, verbose=True)
                self.drafter_kind = "dflash2"
            else:
                self.dspark = load_dspark(self.model, model_dir, verbose=True)
                self.drafter_kind = "dspark"
        self.batcher = ContinuousBatchEngine(
            self.model,
            self.tok,
            self.dspark,
            max_lanes=max_lanes,
            kv_mode=kv_mode,
            sliding_kv_mode=sliding_kv_mode,
            k_schedule=k_schedule,
            bank_extrap_alpha=bank_extrap_alpha,
            enable_prefix_cache=enable_prefix_cache,
            soft_boundary_grace=soft_boundary_grace,
            use_suffix=use_suffix,
            photon_drafter=self.photon_drafter,
            photon_adaptive_k=self.photon_adaptive_k,
            phrase_drafter=self.phrase_drafter,
            drafter_kind=self.drafter_kind,
            use_splice=self.use_splice,
        )
        # Hardware-aware Metal buffer cache cap: 1 GiB on <= 48 GB Macs prevents DFlash2 wired-RAM swap cliffs (4.33x long-ctx fix).
        _total_mem = int(mx.device_info().get("memory_size", 64 * 1024**3)) if mx.metal.is_available() else (64 * 1024**3)
        _cache_cap = (1 * 1024**3) if _total_mem < (64 * 1024**3) else (2 * 1024**3)
        mx.set_cache_limit(_cache_cap)
        mx.clear_cache()
        self.active_gb = mx.get_active_memory() / 1e9
        print(
            f"[inkling_lab.server] Ready | model={model_name} | max_lanes={max_lanes} "
            f"| kv={kv_mode} sliding_kv={sliding_kv_mode} | prefix_cache={enable_prefix_cache} "
            f"| drafter={self.drafter_kind}"
            f"{'(adaptive_k)' if (self.photon_drafter is not None and self.photon_adaptive_k) else ''}"
            f" | active_mem={self.active_gb:.2f} GB",
            flush=True,
        )

    def encode_chat(
        self,
        messages: list[dict[str, Any]],
        reasoning_effort: Any = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[int]:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if tools:
            kwargs["tools"] = tools
        prompt_text = self.tok.apply_chat_template(_canonicalize_messages(messages), **kwargs)
        return self.tok.encode(prompt_text)


def create_app(engine: InklingEngine) -> FastAPI:
    app = FastAPI(title="Inkling-Lab Multi-Lane Engine")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": engine.model_name,
            "max_lanes": engine.max_lanes,
            "active_lanes": len(engine.batcher.active_lanes),
            "kv_mode": engine.kv_mode,
            "sliding_kv_mode": engine.sliding_kv_mode,
            "prefix_cached_tokens": engine.batcher.active_prefix.length if engine.batcher.active_prefix else 0,
            "drafter": engine.drafter_kind,
            "moespec_budget": int(getattr(engine, "moespec_budget", 0)),
            "photon_adaptive_k": bool(engine.photon_adaptive_k and engine.photon_drafter is not None),
            "pool_kv_gb": round(engine.batcher.pool_memory_gb, 2),
            "active_memory_gb": round(mx.get_active_memory() / 1e9, 2),
        }

    @app.get("/v1/metrics")
    def metrics():
        snap = engine.batcher.metrics_snapshot()
        snap["engine"]["model"] = engine.model_name
        snap["engine"]["kv_mode"] = engine.kv_mode
        snap["engine"]["sliding_kv_mode"] = engine.sliding_kv_mode
        return snap

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": engine.model_name,
                    "object": "model",
                    "owned_by": "inkling-lab",
                    "state": "ready",
                    "loaded": True,
                    "active": True,
                    "context_length": 131072,
                    "max_output_tokens": 32768,
                    "input_modalities": ["text"],
                    "reasoning_efforts": ["none", "low", "medium", "high", "xhigh"],
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        tools = body.get("tools") or None
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        temperature = float(body.get("temperature") if body.get("temperature") is not None else 0.0)
        top_p = body.get("top_p")
        top_p = float(top_p) if top_p is not None else None
        stream = bool(body.get("stream", False))
        reasoning_effort = body.get("reasoning_effort")
        ctk = body.get("chat_template_kwargs") or {}
        if reasoning_effort is None and isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
            reasoning_effort = "none"
        if isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() == "off":
            reasoning_effort = "none"
        think_budget = body.get("thinking_token_budget")
        if think_budget is None:
            think_budget = body.get("reasoning_budget_tokens")
        think_budget = int(think_budget) if think_budget is not None else None
        # Prevent hidden <|content_thinking|> token burn when reasoning_effort="none",
        # and auto-reserve >=25% of max_tokens for visible <|content_text|> when omitted.
        if think_budget is None and isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() == "none":
            think_budget = 0
        elif think_budget is None and max_tokens >= 256:
            ans_reserve = max(2048, int(max_tokens * 0.35)) if max_tokens >= 3072 else (max_tokens // 3)
            think_budget = max(128, max_tokens - ans_reserve)
        raw_ks = body.get("k_schedule")
        req_k_schedule = None
        if isinstance(raw_ks, str) and raw_ks.strip():
            req_k_schedule = _parse_k_schedule(raw_ks)
        elif isinstance(raw_ks, list) and len(raw_ks) == 5:
            req_k_schedule = tuple(int(x) for x in raw_ks)  # type: ignore[assignment]
        raw_moe_k = body.get("moe_top_k")
        req_moe_top_k = max(1, min(int(raw_moe_k), 8)) if raw_moe_k is not None else None
        raw_lcd = body.get("loop_cd")
        req_loop_cd = (
            parse_loopcd_config(
                raw_lcd,
                omega_max=body.get("omega_max"),
                apc_beta=body.get("apc_beta"),
            )
            if raw_lcd is not None
            else engine.default_loop_cd
        )
        req_model = body.get("model") or engine.model_name
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        prompt_ids = engine.encode_chat(messages, reasoning_effort=reasoning_effort, tools=tools)
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        _q_text = ""
        for _m in reversed(messages):
            if str(_m.get("role") or "").lower() == "user":
                _c = _m.get("content")
                _q_text = _c if isinstance(_c, str) else str(_c or "")
                break
        breq = BatchRequest(
            req_id=req_id,
            prompt_ids=prompt_ids,
            query_text=_q_text[-1024:] if _q_text else None,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            thinking_token_budget=think_budget,
            loop=loop,
            out_queue=out_q,
            k_schedule=req_k_schedule,
            moe_top_k=req_moe_top_k,
            loop_cd=req_loop_cd,
        )
        engine.batcher.submit(breq)

        async def _iter_events():
            mode = "none"
            r_buf: list[int] = []
            c_buf: list[int] = []
            tc_buf: list[int] = []
            r_decoded = ""
            c_decoded = ""
            tc_index = 0
            emitted_tool_calls = False
            t_first: float | None = None
            finish_reason = "stop"
            stats = GenStats(prompt_tokens=len(prompt_ids))

            def _flush_delta(buf: list[int], prev: str) -> tuple[str, str]:
                full = engine.tok.decode(buf, skip_special_tokens=True)
                if full.endswith("\ufffd"):
                    return "", prev
                if len(full) > len(prev):
                    return full[len(prev) :], full
                return "", prev

            def _make_tool_chunk(raw_buf: list[int]) -> str | None:
                nonlocal tc_index, emitted_tool_calls
                parsed = _parse_inkling_tool_json(engine.tok.decode(raw_buf, skip_special_tokens=True))
                if parsed is None:
                    return None
                name, args = parsed
                emitted_tool_calls = True
                tc_obj = {
                    "index": tc_index,
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
                tc_index += 1
                chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {"tool_calls": [tc_obj]}, "finish_reason": None}],
                }
                return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            try:
                tok_seen = 0
                while True:
                    item = await out_q.get()
                    kind = item[0]
                    if kind == "err":
                        raise RuntimeError(item[1])
                    if kind == "done":
                        finish_reason, stats = item[1], item[2]
                        break
                    tid = item[1]
                    tok_seen += 1
                    if tok_seen % 8 == 0 and await request.is_disconnected():
                        breq.cancelled.set()
                        return
                    if t_first is None:
                        t_first = time.perf_counter()
                    if tid in (engine.model.args.eos_token_id, TOK_END_SAMPLING):
                        if mode == "tool_json" and tc_buf:
                            ev_line = _make_tool_chunk(tc_buf)
                            tc_buf.clear()
                            mode = "none"
                            if ev_line:
                                yield ev_line
                        continue
                    if tid == TOK_MESSAGE_MODEL:
                        mode = "header"
                        continue
                    if tid == TOK_CONTENT_THINKING:
                        mode = "think"
                        continue
                    if tid in (TOK_CONTENT_TEXT, TOK_INVOKE_TOOL_TEXT):
                        mode = "text"
                        continue
                    if tid == TOK_INVOKE_TOOL_JSON:
                        mode = "tool_json"
                        tc_buf.clear()
                        continue
                    if tid == TOK_END_MESSAGE:
                        if mode == "tool_json" and tc_buf:
                            ev_line = _make_tool_chunk(tc_buf)
                            tc_buf.clear()
                            if ev_line:
                                yield ev_line
                        mode = "none"
                        continue

                    if mode == "header":
                        continue
                    if mode == "tool_json":
                        tc_buf.append(tid)
                        continue

                    delta_obj: dict[str, Any] = {}
                    if mode == "think":
                        r_buf.append(tid)
                        diff, r_decoded = _flush_delta(r_buf, r_decoded)
                        if diff:
                            delta_obj["reasoning_content"] = diff
                    else:
                        c_buf.append(tid)
                        diff, c_decoded = _flush_delta(c_buf, c_decoded)
                        if diff:
                            delta_obj["content"] = diff

                    if delta_obj:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

                if mode == "tool_json" and tc_buf:
                    ev_line = _make_tool_chunk(tc_buf)
                    tc_buf.clear()
                    if ev_line:
                        yield ev_line

                if emitted_tool_calls and finish_reason == "stop":
                    finish_reason = "tool_calls"

                dec_sec = stats.decode_sec if stats.decode_sec > 0 else ((time.perf_counter() - t_first) if t_first else 0.0)
                pred_tps = ((stats.generated_tokens - 1) / dec_sec) if dec_sec > 0 and stats.generated_tokens > 1 else 0.0
                final_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    },
                    "timings": {
                        "prompt_ms": round(stats.ttft_ms, 2),
                        "predicted_ms": round(dec_sec * 1000.0, 2),
                        "predicted_per_second": round(pred_tps, 2),
                        "tokens_per_step": round(stats.mean_tokens_per_step, 2),
                        "active_memory_gb": round(mx.get_active_memory() / 1e9, 2),
                    },
                }
                yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                breq.cancelled.set()

        if stream:
            return StreamingResponse(_iter_events(), media_type="text/event-stream")

        r_parts: list[str] = []
        c_parts: list[str] = []
        tool_calls_out: list[dict[str, Any]] = []
        last_ev: dict[str, Any] = {}
        async for line in _iter_events():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            last_ev = ev
            d0 = (ev.get("choices") or [{}])[0].get("delta") or {}
            if d0.get("reasoning_content"):
                r_parts.append(d0["reasoning_content"])
            if d0.get("content"):
                c_parts.append(d0["content"])
            if d0.get("tool_calls"):
                for tc in d0["tool_calls"]:
                    tool_calls_out.append({k: v for k, v in tc.items() if k != "index"})

        msg_out: dict[str, Any] = {
            "role": "assistant",
            "reasoning_content": "".join(r_parts),
            "content": "".join(c_parts) if (c_parts or not tool_calls_out) else None,
        }
        if tool_calls_out:
            msg_out["tool_calls"] = tool_calls_out

        return JSONResponse(
            {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": req_model,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_out,
                        "finish_reason": (last_ev.get("choices") or [{}])[0].get("finish_reason", "stop"),
                    }
                ],
                "usage": last_ev.get("usage", {}),
                "timings": last_ev.get("timings", {}),
            }
        )

    return app


def _parse_k_schedule(s: str | None) -> tuple[int, int, int, int, int] | None:
    if not s or s.lower() == "none":
        return None
    parts = [int(x.strip()) for x in s.split(",")]
    if len(parts) != 5:
        raise ValueError("--k-schedule must have 5 comma-separated ints: pre,p0,p1,p2,coda")
    return tuple(parts)  # type: ignore[return-value]


def main():
    p = argparse.ArgumentParser(description="Inkling-Lab 20-64 Lane Continuous Batching MLX Server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18905)
    p.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--model-name", default="inkling-2-mini-lab")
    p.add_argument("--max-lanes", type=int, default=64, help="Max concurrent parallel lanes (e.g. 20 or 64)")
    p.add_argument("--kv-mode", default="tiered", choices=["bf16", "q8", "k8v4", "tiered", "k4v4", "convex", "tiered_convex"])
    p.add_argument("--sliding-kv-mode", default="k8v4", choices=["bf16", "k8v4", "k4v4"])
    p.add_argument("--no-dspark", action="store_true")
    p.add_argument("--drafter", default="auto", choices=["auto", "dflash2", "dspark", "photon", "phrase", "splice", "none"])
    p.add_argument("--dflash2-dir", default=None, help="Optional path to incoai/Inkling-2-Mini-DFlash2 snapshot")
    p.add_argument("--photon-draft-dir", default=None, help="Optional path to PHOTON-Draft v2 checkpoint dir")
    p.add_argument("--phrase-draft-dir", default=None, help="Optional path to Phrase-Tree Drafter checkpoint dir")
    p.add_argument("--use-splice", action="store_true", help="Enable 100%% lossless Splice Editor cursor drafting for code edits")
    p.add_argument("--photon-adaptive-k", action="store_true", help="Enable confidence-gated adaptive_k (K in {0,2,4,8}) for PHOTON-Draft v2")
    p.add_argument("--photon-fuse-bits", type=int, default=4, choices=[0, 4, 8], help="Deploy-time projection fusion quantization bits for PHOTON-Draft v2")
    p.add_argument("--no-prefix-cache", action="store_true")
    p.add_argument("--k-schedule", default=None, help="e.g. 8,6,8,10,8")
    p.add_argument("--bank-extrap", type=float, default=0.0)
    p.add_argument("--mxfp8-bits", type=int, default=5)
    p.add_argument("--soft-boundary", type=int, default=0)
    p.add_argument("--use-suffix", action="store_true")
    p.add_argument("--default-loop-cd", default=None, help="Optional default LoopCD mode (off, post_think, logits_skip_coda, logits)")
    p.add_argument("--expert-adapter", default=None, help="Optional path to compact KL-healed MoE router adapter (.safetensors or dir)")
    p.add_argument("--moespec-budget", type=int, default=None, help="Verification-time MoE-Spec expert budget for M>=24 NAX regime (default env APEX_MOESPEC_BUDGET=32; 0 disables)")
    args = p.parse_args()

    engine = InklingEngine(
        args.model_dir,
        default_loop_cd=parse_loopcd_config(args.default_loop_cd),
        expert_adapter=args.expert_adapter,
        moespec_budget=args.moespec_budget,
        max_lanes=args.max_lanes,
        kv_mode=args.kv_mode,
        sliding_kv_mode=args.sliding_kv_mode,
        use_dspark=not args.no_dspark,
        drafter_kind="none" if args.no_dspark else args.drafter,
        dflash2_dir=args.dflash2_dir,
        photon_draft_dir=args.photon_draft_dir,
        photon_adaptive_k=args.photon_adaptive_k,
        photon_fuse_bits=args.photon_fuse_bits,
        phrase_draft_dir=args.phrase_draft_dir,
        use_splice=args.use_splice,
        enable_prefix_cache=not args.no_prefix_cache,
        k_schedule=_parse_k_schedule(args.k_schedule),
        bank_extrap_alpha=args.bank_extrap,
        quantize_mxfp8_bits=args.mxfp8_bits if args.mxfp8_bits > 0 else None,
        soft_boundary_grace=args.soft_boundary,
        use_suffix=args.use_suffix,
        model_name=args.model_name,
    )
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_keep_alive=120)


if __name__ == "__main__":
    main()
