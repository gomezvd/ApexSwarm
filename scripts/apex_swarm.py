"""Plan, generate, execute and select a response using one local chat model."""

import argparse
import ast
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import time

import aiohttp

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import apex_brute_fuzzer
import apex_component_swarm
import apex_review
import apex_sandbox
import apex_v4_arena
import apex_verify_guards

try:
    from swarm_code_utils import (
        ANGLES,
        FAST_EXPLORE_K_SCHEDULE,
        FAST_EXPLORE_STAGES,
        SHARED_SYSTEM,
        STAGE_ROLES,
        Problem,
        WaveBlackboard,
        _is_suspicious_empty_zero_json,
        _normalize_probe_output,
        _parse_referee_verdict,
        _parse_valid_verdict,
        _speed_tier,
        _summarize_sandbox_error,
        apply_search_replace,
        extract_code_block,
        extract_embedded_source,
        extract_json_object,
        extract_stdio_examples,
        gather_with_quorum,
        is_valid_python_syntax,
        resolve_node_bin,
        split_python_test_suite,
    )
except ImportError:
    from .swarm_code_utils import (
        ANGLES,
        FAST_EXPLORE_K_SCHEDULE,
        FAST_EXPLORE_STAGES,
        SHARED_SYSTEM,
        STAGE_ROLES,
        Problem,
        WaveBlackboard,
        _is_suspicious_empty_zero_json,
        _normalize_probe_output,
        _parse_referee_verdict,
        _parse_valid_verdict,
        _speed_tier,
        _summarize_sandbox_error,
        apply_search_replace,
        extract_code_block,
        extract_embedded_source,
        extract_json_object,
        extract_stdio_examples,
        gather_with_quorum,
        is_valid_python_syntax,
        resolve_node_bin,
        split_python_test_suite,
    )


class Swarm:
    def __init__(
        self,
        session,
        endpoint,
        model,
        problem,
        lanes,
        on_progress=None,
        max_tokens_cap: int | None = None,
        fast_endpoint: str | None = None,
        fast_model: str | None = None,
        strict_fast_hit: bool = False,
        fast_cascade_exit: bool = False,
        fast_transcribe_endpoint: str | None = None,
        fast_transcribe_model: str | None = None,
        enable_inline_code_tir: bool = True,
        enable_brute_fuzz: bool = True,
        skip_stage_a: bool = False,
        specialist_endpoint: str | None = None,
        specialist_model: str | None = None,
        parallel_specialist: bool | None = None,
        accent_endpoint: str | None = None,
        accent_model: str | None = None,
    ):
        self.session, self.endpoint, self.model = session, endpoint, model
        self.fast_endpoint = fast_endpoint.rstrip("/") if fast_endpoint else None
        self.fast_model = fast_model or None
        self.fast_transcribe_endpoint = fast_transcribe_endpoint.rstrip("/") if fast_transcribe_endpoint else self.fast_endpoint
        self.fast_transcribe_model = fast_transcribe_model or self.fast_model
        self.specialist_endpoint = specialist_endpoint.rstrip("/") if specialist_endpoint else None
        self.specialist_model = specialist_model or None
        self._specialist_lock = asyncio.Lock()
        self.accent_endpoint = accent_endpoint.rstrip("/") if accent_endpoint else None
        self.accent_model = accent_model or None
        self._accent_lock = asyncio.Lock()
        self.parallel_specialist = (
            bool(parallel_specialist)
            if parallel_specialist is not None
            else (os.environ.get("APEX_PARALLEL_SPECIALIST", "").strip().lower() in ("1", "true", "yes"))
        )
        self.strict_fast_hit = bool(strict_fast_hit)
        self.fast_cascade_exit = bool(fast_cascade_exit)
        self.enable_inline_code_tir = bool(enable_inline_code_tir)
        self.enable_brute_fuzz = bool(enable_brute_fuzz)
        self.skip_stage_a = bool(skip_stage_a)
        self.p, self.lanes = problem, lanes
        self.on_progress = on_progress
        self.max_tokens_cap = max_tokens_cap
        self.v4_enabled = os.environ.get("APEX_V4_ENABLED", "").strip().lower() in ("1", "true", "yes")
        self.test_synth_model = os.environ.get("APEX_TEST_SYNTH_MODEL", "").strip() or None
        self.arbiter_model = os.environ.get("APEX_ARBITER_MODEL", "").strip() or None
        self.trace = []
        self.matrix = []
        self.blackboards = []
        self.node = resolve_node_bin()

    def _specialist_effort(self, aggressive: bool = False) -> str:
        sm = str(self.specialist_model or "").lower()
        if "qwen" in sm:
            return "none"
        if "muse" in sm:
            return "low"
        if "beam" in sm:
            return "low" if aggressive else "medium"
        if "deepseek-v4-1-flash" in sm:
            return "none"
        if aggressive and "deepseek" in sm:
            return "low"
        return "medium"

    async def _progress(self, text: str):
        if self.on_progress is not None:
            res = self.on_progress(text)
            if asyncio.iscoroutine(res):
                await res

    async def ask(
        self,
        stage,
        operation,
        limit,
        budget=96,
        direct=False,
        effort=None,
        k_schedule=None,
        use_specialist: bool = False,
        use_accent: bool = False,
        model_override: str | None = None,
        extra_req: dict | None = None,
    ):
        start = time.monotonic()
        if direct:
            messages = [
                dict(role="system", content=self.p.contract),
                dict(role="user", content=self.p.prompt),
            ]
        else:
            # Keep a single constant system prompt + <problem> prefix so every wave shares ONE Zero-Copy Prefix KV!
            role_spec = STAGE_ROLES.get(stage, self.p.contract)
            messages = [
                dict(role="system", content=SHARED_SYSTEM),
                dict(
                    role="user",
                    content="<problem>\n"
                    + self.p.prompt
                    + "\n</problem>\n\nRole:\n"
                    + role_spec
                    + "\n\nAssignment:\n"
                    + operation,
                ),
            ]
        # Note: on Splash 1.7.3 + Inkling-2-Mini, reasoning_effort="minimal" enforces a tight thinking budget
        # (5s for plan, 11-15s for blind_test with 0% truncation), whereas "none" falls back to unbounded thinking
        # on long prompts (causing judge/diff_referee/audit_test to truncate at 1024). Use "minimal" + temp=0.2!
        _no_think_stages: set[str] = set()
        _minimal_think_stages = {
            "plan",
            "judge",
            "blind_test",
            "diff_probe",
            "audit_test",
            "diff_referee",
            "discriminator",
            "fast_solver",
            "fast_program",
        }
        _sample_stages = {
            "fast_solver",
            "solver",
            "program",
            "fast_program",
            "direct_candidate",
            "audit_program",
            "independent",
            "spec_repair",
            "repair",
            "tir_repair",
            "fast_tir_repair",
            "inline_code_tir",
            "brute_fuzzer",
            "ce_repair",
            "exec_arbiter",
            "repair_clean_room",
            "patch",
        }
        if effort:
            eff = effort
        elif stage in _no_think_stages:
            eff = "none"
        elif stage in _minimal_think_stages or (stage in {"program", "direct_candidate"} and budget <= 640) or (stage == "audit_program" and budget <= 512):
            eff = "minimal"
        elif (
            stage in {"independent", "direct_high"}
            or (stage in {"solver", "spec_repair", "repair", "repair_clean_room"} and (budget >= 768 or self.skip_stage_a))
            or (budget >= 1280 and self.lanes > 8)
        ):
            eff = "medium"
        else:
            eff = "low"
        ks = k_schedule if k_schedule is not None else (FAST_EXPLORE_K_SCHEDULE if stage in FAST_EXPLORE_STAGES else None)
        if stage in {"headroom_solver", "headroom_harvest"}:
            eff_max_tok = int(limit)
        else:
            _deep_floor = 24576 if self.skip_stage_a else 16384
            eff_max_tok = (
                max(limit, _deep_floor)
                if eff in ("medium", "high", "xhigh")
                else (max(limit, 8192) if stage in _sample_stages else limit)
            )
            if self.max_tokens_cap is not None and stage in _sample_stages:
                eff_max_tok = min(eff_max_tok, int(self.max_tokens_cap))
        routed_specialist = bool(use_specialist and self.specialist_endpoint and self.specialist_model)
        use_fast_transcribe = bool(
            (not routed_specialist)
            and stage == "fast_harvest"
            and self.fast_transcribe_endpoint
            and self.fast_transcribe_model
        )
        use_fast_brain = bool(
            (not routed_specialist)
            and self.fast_endpoint
            and self.fast_model
            and (
                stage in {"fast_solver", "fast_program", "fast_tir_repair"}
                or (stage in {"program", "direct_candidate"} and budget <= 448 and not direct)
            )
        )
        routed_accent = bool(use_accent and self.accent_endpoint and self.accent_model)
        if model_override and self.v4_enabled:
            target_endpoint = self.specialist_endpoint or self.endpoint
            target_model = model_override
            routed_specialist = True
        elif self.v4_enabled and self.test_synth_model and stage in {"blind_test", "quant_sim", "diff_probe", "audit_test"}:
            target_endpoint = self.specialist_endpoint or self.endpoint
            target_model = self.test_synth_model
            routed_specialist = True
        elif self.v4_enabled and self.arbiter_model and stage in {"judge", "exec_arbiter", "structured_merge", "quant_referee"}:
            target_endpoint = self.specialist_endpoint or self.endpoint
            target_model = self.arbiter_model
            routed_specialist = True
        elif routed_accent:
            target_endpoint = self.accent_endpoint
            target_model = self.accent_model
        elif routed_specialist:
            target_endpoint = self.specialist_endpoint
            target_model = self.specialist_model
        elif use_fast_transcribe:
            target_endpoint = self.fast_transcribe_endpoint
            target_model = self.fast_transcribe_model
        elif use_fast_brain:
            target_endpoint = self.fast_endpoint
            target_model = self.fast_model
        else:
            target_endpoint = self.endpoint
            target_model = self.model
        tm_low = str(target_model or "").lower()
        is_clover = bool(use_fast_brain or use_fast_transcribe or ("clover" in tm_low))
        is_qwen_target = "qwen" in tm_low
        temp_val = (
            0.15
            if (routed_specialist and eff == "none")
            else (
                (0.6 if is_clover else 0.5)
                if (stage in _sample_stages or eff in ("medium", "high", "xhigh"))
                else (
                    0.35
                    if stage in {"blind_test", "discriminator"}
                    else (0.3 if stage in {"plan", "diff_probe"} else 0.2)
                )
            )
        )
        # Rely on clean per-stage max_tokens + quorum straggler cancellation rather than a blind char kill-switch
        # (a blind char cap kills ALL lanes on hard formal-systems tasks like L4).
        use_stream_watchdog = False
        think_char_cap = 0
        ctx_env_key = "APEX_SPECIALIST_MAX_CONTEXT" if routed_specialist else "APEX_MAX_CONTEXT"
        srv_ctx = int(os.environ.get(ctx_env_key) or os.environ.get("APEX_MAX_CONTEXT") or "0")
        if srv_ctx > 0:
            est_prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
            est_prompt_toks = max(256, est_prompt_chars // 3 + 256)
            eff_max_tok = max(256, min(eff_max_tok, srv_ctx - est_prompt_toks))
        _stage_a_eff_env = os.environ.get("APEX_FAST_STAGE_A_EFFORT", "").strip().lower()
        if stage == "fast_solver" and _stage_a_eff_env in ("none", "low", "medium") and "muse" not in tm_low:
            eff = _stage_a_eff_env
            if eff == "none":
                budget = 0
        req_eff = "none" if is_clover else ("minimal" if (eff == "none" and "exl3" in tm_low) else eff)
        if "muse" in tm_low and req_eff in ("none", "off", "minimal"):
            req_eff = "low"
        req = dict(
            model=target_model,
            messages=messages,
            max_tokens=eff_max_tok,
            temperature=temp_val,
            reasoning_effort=req_eff,
        )
        if extra_req and isinstance(extra_req, dict):
            req.update(extra_req)
        if use_stream_watchdog:
            req["stream"] = True
        if is_clover:
            req["top_p"] = 0.95
            req["top_k"] = 20
        else:
            eff_budget = int(budget)
            if eff == "none":
                if is_qwen_target:
                    req["chat_template_kwargs"] = {"enable_thinking": False}
                    req.pop("reasoning_effort", None)
                    eff_budget = 0
                elif "exl3" in tm_low:
                    eff_budget = min(max(32, eff_budget), 64)
            req["thinking_token_budget"] = eff_budget
            if eff_budget > 0 and (is_qwen_target or "exl3" in tm_low):
                req["thinking_budget"] = eff_budget
            if is_qwen_target:
                req["top_p"] = 0.95
                req["top_k"] = 20
            elif ks is not None:
                req["k_schedule"] = ks
        row = dict(
            stage=stage,
            operation=operation,
            model=target_model,
            specialist=routed_specialist,
            max_tokens=req["max_tokens"],
            thinking_budget=budget,
            output="",
            finish="cancelled",
        )
        self.trace.append(row)
        answer = ""
        reason_txt = ""
        usage = None
        fin_reason = "stop"

        async def _post_once():
            nonlocal answer, reason_txt, usage, fin_reason
            for _clamp_try in range(2):
                async with self.session.post(
                    target_endpoint + "/v1/chat/completions", json=req
                ) as response:
                    if response.status != 200:
                        err_txt = await response.text()
                        if response.status == 400 and _clamp_try == 0:
                            m_room = re.search(r"request at most (\d+) reply tokens", err_txt)
                            if m_room and int(m_room.group(1)) >= 128:
                                req["max_tokens"] = max(128, int(m_room.group(1)) - 64)
                                continue
                        raise RuntimeError(
                            f"HTTP {response.status}: {err_txt[:300]}"
                        )
                    ctype = str(response.headers.get("Content-Type") or "").lower()
                    if use_stream_watchdog and "text/event-stream" in ctype:
                        content_parts: list[str] = []
                        reason_parts: list[str] = []
                        reason_chars = 0
                        aborted_think = False
                        async for raw_line in response.content:
                            ln = raw_line.decode("utf-8", errors="ignore").strip()
                            if not ln.startswith("data: "):
                                continue
                            payload_s = ln[6:].strip()
                            if payload_s == "[DONE]":
                                break
                            try:
                                ev = json.loads(payload_s)
                            except Exception:
                                continue
                            if isinstance(ev.get("usage"), dict):
                                usage = ev["usage"]
                            ch0 = (ev.get("choices") or [{}])[0]
                            if ch0.get("finish_reason"):
                                fin_reason = str(ch0["finish_reason"])
                            delta = ch0.get("delta") or {}
                            c_chunk = delta.get("content")
                            if c_chunk:
                                content_parts.append(str(c_chunk))
                            r_chunk = delta.get("reasoning_content") or delta.get("reasoning")
                            if r_chunk and not content_parts:
                                rs = str(r_chunk)
                                reason_parts.append(rs)
                                reason_chars += len(rs)
                                if reason_chars > think_char_cap:
                                    aborted_think = True
                                    fin_reason = "think_cap"
                                    break
                        answer = "" if aborted_think else "".join(content_parts).strip()
                        reason_txt = "".join(reason_parts).strip()
                    else:
                        obj = await response.json()
                        choice = obj["choices"][0]
                        msg0 = choice.get("message") or {}
                        answer = (msg0.get("content") or "").strip()
                        reason_txt = str(msg0.get("reasoning_content") or msg0.get("reasoning") or "").strip()
                        usage = obj.get("usage")
                        fin_reason = choice.get("finish_reason") or "stop"
                    return

        for attempt_idx in range(3):
            try:
                if routed_specialist and not self.parallel_specialist:
                    async with self._specialist_lock:
                        await _post_once()
                else:
                    await _post_once()
                break
            except (aiohttp.ClientOSError, aiohttp.ServerDisconnectedError):
                if attempt_idx == 2:
                    if routed_specialist and use_specialist:
                        fin_reason = "specialist_skip"
                        break
                    raise
                await asyncio.sleep(0.25 * (attempt_idx + 1))
            except RuntimeError:
                if routed_accent:
                    fin_reason = "accent_skip"
                    break
                if routed_specialist:
                    if use_specialist:
                        fin_reason = "specialist_skip"
                        break
                    # Implicit specialist repair (e.g. >16K prompt exceeding specialist ctx): retry cleanly on primary brain
                    routed_specialist = False
                    target_endpoint = self.endpoint
                    target_model = self.model
                    req["model"] = target_model
                    req["max_tokens"] = min(max_tokens, self.max_tokens_cap)
                    req.pop("chat_template_kwargs", None)
                    req["reasoning_effort"] = eff
                    row["specialist"] = False
                    row["model"] = target_model
                    continue
                raise
        row.update(
            output=answer,
            usage=usage,
            finish=fin_reason,
            seconds=time.monotonic() - start,
        )
        if reason_txt:
            row["reasoning"] = reason_txt[-6000:]
        return answer

    async def judge(self, a, b):
        async def vote(left, right):
            return await self.ask(
                "judge",
                "Compare two possible answers against the original contract. "
                "Check correctness, edge cases and efficiency. "
                "Start immediately with ONLY the single capital letter A or B (no explanation, no other words).\nA:\n"
                + left[:14000]
                + "\nB:\n"
                + right[:14000],
                2560,
            )

        def _parse_vote(v: str) -> str:
            s = (v or "").strip()
            clean = s.strip(" .`*:\n").upper()
            if clean in ("A", "B"):
                return clean
            m_first = re.match(r"^\s*[\*`]*\b([AB])\b", s, flags=re.I)
            if m_first:
                return m_first.group(1).upper()
            m_verdict = re.findall(r"(?:winner|verdict|answer|better|choose)\s*(?:is|:|=)?\s*[\*`]*\b([AB])\b", s, flags=re.I)
            if m_verdict:
                return m_verdict[-1].upper()
            return ""

        votes = await asyncio.gather(vote(a, b), vote(b, a))
        normalized = [_parse_vote(v) for v in votes]
        return b if normalized == ["B", "A"] else a

    async def audit_test_suite(self, suite: str, observed_errs: list[str]) -> bool:
        """Dual-auditor gate for 0%-pass tests: audits asserts AND helper functions, requiring 2/2 VALID."""
        err_note = "\n".join(f"- {e}" for e in observed_errs[:3]) if observed_errs else "- AssertionError"
        foci = (
            "Check API signature, input types/shapes, fixtures, and any helper/reference functions (e.g. brute-force helpers) literally against <problem>.",
            "Recompute every asserted expected value and boundary/edge-case rule strictly from <problem> (reject if any helper or expected value has a bug).",
        )
        verdicts = await asyncio.gather(
            *(
                self.ask(
                    "audit_test",
                    "Every candidate implementation failed this test. Decide whether the test itself (including ALL fixtures and helper functions) "
                    "is 100% faithful to <problem>, or if the test has a bug/wrong assumption.\n"
                    f"Audit focus: {focus}\n"
                    f"Observed candidate failures:\n{err_note}\n"
                    f"Test code:\n{suite[:2400]}\n"
                    "Keep reasoning very brief (do NOT re-implement the solution). Start immediately with ONLY VALID or INVALID.",
                    4096,
                    64,
                )
                for focus in foci
            )
        )
        return all(_parse_valid_verdict(v) for v in verdicts)

    async def referee_diff(self, cand_a: str, cand_b: str, probe_code: str, out_a: str, out_b: str) -> str:
        """Position-swapped dual referee on an observed behavioral divergence -> 'A', 'B', 'NEITHER', or 'TIE'."""
        async def _call(left_c: str, right_c: str, left_o: str, right_o: str) -> str:
            raw = await self.ask(
                "diff_referee",
                "Two implementations passed all assertions but produced DIFFERENT outputs on a behavioral probe.\n"
                "Inspect the probe, both observed outputs, and both implementations against <problem>.\n"
                "Start immediately with ONLY one word: A (if A matches <problem> and B is wrong), "
                "B (if B matches <problem> and A is wrong), or NEITHER (if both have bugs on this probe).\n"
                f"Probe:\n{probe_code[:1800]}\n\n"
                f"Output A:\n{left_o[:1200]}\n\n"
                f"Output B:\n{right_o[:1200]}\n\n"
                f"Candidate A:\n{left_c[:3200]}\n\n"
                f"Candidate B:\n{right_c[:3200]}",
                2560,
                64,
            )
            return _parse_referee_verdict(raw)

        v_fwd, v_rev = await asyncio.gather(
            _call(cand_a, cand_b, out_a, out_b),
            _call(cand_b, cand_a, out_b, out_a),
        )
        if v_fwd == "A" and v_rev == "B":
            return "A"
        if v_fwd == "B" and v_rev == "A":
            return "B"
        if v_fwd == "NEITHER" and v_rev == "NEITHER":
            return "NEITHER"
        return "TIE"

    async def tournament(self, items: list[str]) -> str:
        """All-pairs parallel symmetric judge tournament (1 wave instead of N-1 sequential rounds!)."""
        uniq = list(dict.fromkeys(x for x in items if x))
        if not uniq:
            return ""
        if len(uniq) == 1:
            return uniq[0]
        top = uniq[:4]
        if len(top) == 2:
            return await self.judge(top[0], top[1])
        pairs = [(i, j) for i in range(len(top)) for j in range(i + 1, len(top))]
        winners = await asyncio.gather(*(self.judge(top[i], top[j]) for i, j in pairs))
        wins = Counter()
        for (i, j), w in zip(pairs, winners):
            wins[i if w == top[i] else j] += 1
        best_idx = max(range(len(top)), key=lambda i: (wins[i], -i))
        return top[best_idx]

    async def plans(self):
        count = min(6, max(2, self.lanes // 4))
        ideas = await asyncio.gather(
            *(
                self.ask(
                    "plan",
                    f"In 60 words {angle}. Suggest a concrete solution plan. "
                    "Do not output a final answer yet.",
                    1536,
                    32,
                )
                for angle in ANGLES[:count]
            )
        )
        return list(dict.fromkeys(s for s in ideas if s)) or list(ANGLES)

    async def structured(self, plans):
        async def execute(answer, label):
            source = extract_code_block(answer)
            proc = await asyncio.to_thread(apex_sandbox.execute, source, timeout=6)
            data = extract_json_object(proc.stdout) if proc.returncode == 0 else None
            self.trace.append(
                dict(
                    stage="execution",
                    candidate=label,
                    status=proc.returncode,
                    stdout=proc.stdout[-2048:],
                    error=proc.stderr[-512:],
                    source=source[:5500] if not isinstance(data, dict) else "",
                )
            )
            return source, data

        async def attempt(i, fast=False, blackboard: str = ""):
            plan = plans[i % len(plans)]
            # Long repository audit prompts already contain the evidence to quote directly.
            is_long = len(self.p.prompt) >= 40000
            tool = (not is_long) and (fast or i % 5 != 4)
            pkg_guidance = apex_verify_guards.get_sandbox_package_guidance()
            mpmath_hint = (
                " For nonlinear/geometric/optimization equations where symbolic sympy.solve may time out, "
                "use 50-digit mpmath (`mp.dps = 50`, `mp.findroot`/`mp.quad`/`mp.identify`) or numpy/scipy "
                "and verify by direct substitution."
                if (not fast and i % 3 == 2)
                else ""
            )
            instruction = (
                "Write a complete standalone Python 3 program to compute the exact requested answer. "
                "DO NOT calculate or solve the math by hand in your thoughts — immediately write concise Python 3 "
                "code to compute every field via exact enumeration, fractions, DP, or search. "
                f"{pkg_guidance}.{mpmath_hint} "
                "Print one JSON object using json.dumps. It will be executed offline. Embed all input; "
                "never use input(). Output code only."
                if tool
                else "Return only the final JSON object."
            )
            if fast:
                budget = (128, 224, 320, 448)[i % 4] if tool else (128, 192, 256, 384)[i % 4]
                stage_name = "program" if tool else "direct_candidate"
            else:
                budget = (512, 768, 896)[i % 3] if tool else (512, 640, 768)[i % 3]
                stage_name = "program" if tool else "direct_candidate"
            op_prefix = (blackboard + "\n\n") if blackboard else ""
            answer = await self.ask(
                stage_name,
                op_prefix
                + instruction
                + "\nPlan: "
                + plan
                + "\nCheck: "
                + ANGLES[(i // len(plans) + i) % len(ANGLES)],
                3072 if tool else 2304,
                budget,
            )
            if tool:
                t_exec_before = len(self.trace)
                source, data = await execute(answer, f"{'f' if fast else 'd'}{i}")
                fmt_reject = (
                    apex_verify_guards.check_answer_format_gate(self.p.prompt, data)
                    if isinstance(data, dict)
                    else ""
                )
                if fmt_reject:
                    self.trace.append(
                        dict(stage="format_gate_reject", candidate=f"{'f' if fast else 'd'}{i}", reason=fmt_reject)
                    )
                    data = None
                # Zero-Anchoring Executable TIR Self-Repair: 1 fast isolated turn on THIS lane's own stderr/stdout
                # or format/bounds rejection without leaking any other lane's answer.
                if source and not isinstance(data, dict):
                    last_exec = next(
                        (r for r in reversed(self.trace[t_exec_before:]) if r.get("stage") == "execution"),
                        None,
                    )
                    err_diag = (last_exec.get("error") or "").strip() if last_exec else ""
                    out_diag = (last_exec.get("stdout") or "").strip() if last_exec else ""
                    if fmt_reject:
                        diag_text = f"format/bounds gate rejected output: {fmt_reject}"
                    elif err_diag:
                        diag_text = f"stderr: {_summarize_sandbox_error(err_diag)}"
                    elif out_diag:
                        diag_text = f"stdout (not valid JSON dict): {out_diag[:240]}"
                    else:
                        diag_text = "empty stdout / non-zero exit"
                    tir_stage = "fast_tir_repair" if (fast and self.fast_endpoint and self.fast_model) else "tir_repair"
                    repaired = await self.ask(
                        tir_stage,
                        "Your Python 3 program failed execution or failed format/bounds validation.\n"
                        f"Diagnostic: {diag_text}\n"
                        f"{pkg_guidance}\n"
                        "Fix ONLY this bug cleanly and print one JSON object using json.dumps. Output Python code only.\n"
                        f"Broken code:\n```python\n{source[:4500]}\n```",
                        2048,
                        256,
                    )
                    rep_src = extract_code_block(repaired, "python")
                    if rep_src and rep_src.strip() != source.strip():
                        try:
                            ast.parse(rep_src)
                        except SyntaxError:
                            rep_src = ""
                    if rep_src:
                        rep_src2, rep_data = await execute(rep_src, f"{'f' if fast else 'd'}{i}-tir")
                        if isinstance(rep_data, dict):
                            rep_fmt_reject = apex_verify_guards.check_answer_format_gate(self.p.prompt, rep_data)
                            if not rep_fmt_reject:
                                source, data = rep_src2, rep_data
                            else:
                                self.trace.append(
                                    dict(
                                        stage="format_gate_reject",
                                        candidate=f"{'f' if fast else 'd'}{i}-tir",
                                        reason=rep_fmt_reject,
                                    )
                                )
            else:
                source, data = "", extract_json_object(answer)
                if isinstance(data, dict) and apex_verify_guards.check_answer_format_gate(self.p.prompt, data):
                    data = None
            result = (
                json.dumps(data, sort_keys=True, ensure_ascii=False)
                if isinstance(data, dict)
                else ""
            )
            return source, result

        eff_lanes = min(self.lanes, 8) if len(self.p.prompt) > 30000 else self.lanes
        is_hybrid_sv = bool(self.fast_endpoint and self.fast_model)
        answers = []
        evidence = {}
        # Adaptive 2-stage Cascade (Fast-4 probe -> Deep escalation ONLY on disagreement / missing consensus!)
        _aggr_struct = os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
        if eff_lanes >= 8 or (_aggr_struct and eff_lanes >= 6):
            fast_n = 3 if (_aggr_struct and eff_lanes < 8) else 4
            t0_fast_exec = len(self.trace)
            fast_gathered = await gather_with_quorum(
                [attempt(i, fast=True) for i in range(fast_n)],
                min_done=min(3, fast_n),
                grace_sec=12.0,
            )
            fast_raw = [a for a in fast_gathered if isinstance(a, tuple)]
            answers.extend(fast_raw)
            for source, result in fast_raw:
                if source and result:
                    try:
                        evidence.setdefault(ast.dump(ast.parse(source)), (source, result))
                    except SyntaxError:
                        pass
            fast_exec_all_votes = Counter(r for s, r in fast_raw if s and r)
            fast_exec_votes = Counter(r for _, r in evidence.values())
            fast_direct_votes = Counter(r for s, r in fast_raw if (not s) and r)
            sole_fast_exec = next(iter(fast_exec_all_votes)) if len(fast_exec_all_votes) == 1 else ""
            # Empty-Zero Sentinel Guard: never early-close on degenerate all-zero/empty JSON dicts
            empty_zero_blocked = bool(sole_fast_exec and _is_suspicious_empty_zero_json(sole_fast_exec))
            # SpecVerify in Hybrid mode (or 2-vote Turbo mode) requires >=2 distinct-AST executed solvers
            # so a single fast-brain or duplicate-AST error cannot bypass deep verification.
            min_votes_for_hit = 2 if (_aggr_struct and not is_hybrid_sv) else 3
            min_distinct_for_hit = 2 if (is_hybrid_sv or _aggr_struct) else 1
            fast_hit = (
                (
                    len(fast_exec_all_votes) == 1
                    and sum(fast_exec_all_votes.values()) >= min_votes_for_hit
                    and len(evidence) >= min_distinct_for_hit
                    and not empty_zero_blocked
                )
                or (
                    len(self.p.prompt) >= 40000
                    and fast_direct_votes
                    and fast_direct_votes.most_common(1)[0][1] >= min_votes_for_hit
                    and not _is_suspicious_empty_zero_json(fast_direct_votes.most_common(1)[0][0])
                )
            )
            if not fast_hit:
                bb = WaveBlackboard()
                if empty_zero_blocked:
                    bb.add_note(
                        f"Stage A unanimously returned degenerate zero/empty output {sole_fast_exec} — "
                        "verify non-empty input parsing, loop bounds, and filter predicates before returning zero."
                    )
                if is_hybrid_sv:
                    # SpecVerify Clean-Bypass Escalation: fast brain missed strict unanimous mechanical proof ->
                    # discard fast-brain answers/evidence so they NEVER contaminate Inkling's votes!
                    answers.clear()
                    evidence.clear()
                    self.trace.append(dict(stage="spec_verify_escalate", kind="structured"))
                for row in self.trace[t0_fast_exec:]:
                    if row.get("stage") == "execution" and row.get("status", 0) != 0 and row.get("error"):
                        bb.add_error(str(row["error"]))
                if len(fast_exec_votes) > 1:
                    bb.add_note(
                        f"Stage A split across {len(fast_exec_votes)} distinct executed JSON outputs — "
                        "re-check every quantifier, boundary, and equivalence rule in <problem>."
                    )
                elif len(evidence) == 0 and len(self.p.prompt) < 40000:
                    bb.add_note(
                        "0/4 Stage A programs produced valid JSON stdout — ensure standalone Python 3 stdlib code "
                        "prints exactly one JSON object via json.dumps."
                    )
                bb_text = bb.render()
                rem_n = eff_lanes - fast_n
                n_clean = max(1, rem_n // 3) if (bb_text and rem_n >= 3) else 0
                n_informed = (rem_n - n_clean) if bb_text else 0
                if bb_text:
                    bb_rec = dict(stage="blackboard", kind="structured", informed=n_informed, clean_room=n_clean, text=bb_text)
                    self.blackboards.append(bb_rec)
                    self.trace.append(bb_rec)
                bb_note = f" + blackboard ({n_informed}/{rem_n} informed, {n_clean} clean-room)" if bb_text else ""
                await self._progress(
                    f"[ApexSwarm · Cascade] Stage A fast-4 had {len(evidence)} exec / {len(fast_exec_votes)} distinct -> "
                    f"escalating {rem_n} deep lanes{bb_note}...\n"
                )
                quorum = max(3, (rem_n * 7 + 9) // 10)
                deep_raw = await gather_with_quorum(
                    [
                        attempt(fast_n + i, fast=False, blackboard=(bb_text if i < n_informed else ""))
                        for i in range(rem_n)
                    ],
                    min_done=quorum,
                    grace_sec=10.0,
                )
                deep_valid = [a for a in deep_raw if isinstance(a, tuple)]
                answers.extend(deep_valid)
                for source, result in deep_valid:
                    if source and result:
                        try:
                            evidence.setdefault(ast.dump(ast.parse(source)), (source, result))
                        except SyntaxError:
                            pass
            else:
                await self._progress(
                    f"[ApexSwarm · Cascade Fast-Hit] Closed on Stage A (4 fast lanes, {len(evidence)} executed programs)!\n"
                )
        else:
            raw_answers = await asyncio.gather(*(attempt(i, fast=False) for i in range(eff_lanes)))
            answers.extend(raw_answers)
            for source, result in raw_answers:
                if source and result:
                    try:
                        evidence.setdefault(ast.dump(ast.parse(source)), (source, result))
                    except SyntaxError:
                        pass
        votes = Counter(result for _, result in evidence.values())
        await self._progress(
            f"[ApexSwarm · Wave 2] Executed {len(evidence)} distinct Python programs -> {len(votes)} distinct result(s).\n"
        )
        _wording_trap_re = re.compile(
            r"\b(?:in any order|up to|rotations?|reflections?|symmetr\w*|labeled|unlabeled|"
            r"isomorph\w*|necklace\w*|bracelet\w*|coloring\w*|equivalence|half-open)\b",
            re.I,
        )
        if len(votes) == 1 and evidence and len(self.p.prompt) < 12000 and _wording_trap_re.search(self.p.prompt):
            # Break correlated-misread unanimous consensus (e.g. fixing color frequencies instead of
            # 'in any order', or merging labeled permutations when forbidden) via adversarial literal audit!
            sole_result = next(iter(votes))
            sole_src = next(s for s, r in evidence.values() if r == sole_result)
            await self._progress(
                "[ApexSwarm · Wave 2b] Running adversarial literal-spec audit against unanimous consensus...\n"
            )
            spec_audits = await asyncio.gather(
                *(
                    self.ask(
                        "audit_program",
                        "ADVERSARIAL LITERAL-SPEC AUDIT: Every previous program agreed on "
                        f"{sole_result}, which can happen from a shared misreading of the wording.\n"
                        "Re-read EVERY clause of <problem> word by word: especially 'in any order', "
                        "'distinct', 'labeled vs unlabeled', 'color permutations do / do not identify', "
                        "'rotations and reflections', 'half-open', and boundary inequalities.\n"
                        "Specifically check if the candidate program below silently fixed an arbitrary order, "
                        "collapsed non-equivalent labelings, or miscounted symmetry classes. "
                        "DO NOT calculate by hand in your thoughts — immediately write an independent concise Python 3 "
                        "program implementing the STRICT LITERAL wording and print JSON.\n"
                        f"Focus: {focus}\n"
                        f"Candidate program to audit:\n{sole_src[:5000]}",
                        3072,
                        512,
                    )
                    for focus in (
                        "quantifiers, 'in any order', and whether label/color permutations are counted separately or collapsed",
                        "exact equivalence relation (rotations, reflections, wrap-around, distinctness, boundary inequalities)",
                    )
                )
            )
            audit_execs = await asyncio.gather(
                *(execute(a, f"literal-audit-{i}") for i, a in enumerate(spec_audits))
            )
            audit_results = [
                (src, json.dumps(r, sort_keys=True, ensure_ascii=False))
                for src, r in audit_execs
                if src and isinstance(r, dict)
            ]
            alt_results = [(s, r) for s, r in audit_results if r != sole_result]
            if alt_results:
                alt_votes = Counter(r for _, r in alt_results)
                top_alt_res, top_alt_cnt = alt_votes.most_common(1)[0]
                top_alt_src = next(s for s, r in alt_results if r == top_alt_res)
                if top_alt_cnt >= 2:
                    await self._progress(
                        f"[ApexSwarm · Wave 2b] Both literal-spec audits overturned consensus: {sole_result} -> {top_alt_res}\n"
                    )
                    return top_alt_res
                # 1 audit found a concrete alternative -> let strict pairwise judge compare both programs!
                cand_sole = f"Result: {sole_result}\nProgram:\n{sole_src[:3000]}"
                cand_alt = f"Result: {top_alt_res}\nProgram:\n{top_alt_src[:3000]}"
                picked = await self.judge(cand_sole, cand_alt)
                if picked == cand_alt:
                    await self._progress(
                        f"[ApexSwarm · Wave 2b] Literal judge preferred audit correction: {sole_result} -> {top_alt_res}\n"
                    )
                    return top_alt_res
        if len(votes) > 1:
            alternatives = []
            for result, _ in votes.most_common(3):
                src = next(s for s, r in evidence.values() if r == result)
                alternatives.append(
                    f"Observed output: {result}\nProgram:\n{src[:5000]}"
                )
            audits = await asyncio.gather(
                *(
                    self.ask(
                        "audit_program",
                        "The programs disagree. Check the interpretation of every quantifier, symmetry, unit and boundary. "
                        "DO NOT solve or compute by hand in your thoughts — immediately write concise Python 3 stdlib "
                        "code implementing an independent exact calculation and print one JSON object. Output Python only.\n"
                        + "\n\n".join(alternatives[i:] + alternatives[:i]),
                        3072,
                        384,
                    )
                    for i in range(len(alternatives))
                )
            )
            reviewed = await asyncio.gather(
                *(execute(a, f"audit-{i}") for i, a in enumerate(audits))
            )
            audit_votes = Counter(
                json.dumps(r, sort_keys=True, ensure_ascii=False)
                for _, r in reviewed
                if isinstance(r, dict)
            )
            if audit_votes and audit_votes.most_common(1)[0][1] > len(reviewed) // 2:
                return audit_votes.most_common(1)[0][0]
            votes.update(audit_votes)
        if not votes:
            votes.update(a for _, a in answers if a)
        if not votes:
            result = await self.ask(
                "repair",
                "Independent programs failed to produce JSON. Use this plan and "
                "return the final JSON directly:\n" + plans[0],
                3072,
                768,
            )
            return result
        if self.v4_enabled and self.parallel_specialist and (self.specialist_model or self.accent_model):
            _v4_s_jobs = []
            if self.specialist_endpoint and self.specialist_model:
                _v4_s_jobs.append(
                    self.ask(
                        "solver",
                        "Solve <problem> thoroughly and return ONLY the required valid JSON object adhering strictly to every schema and evidence requirement.",
                        8192,
                        512,
                        effort=self._specialist_effort(aggressive=True),
                        use_specialist=True,
                    )
                )
            if self.accent_endpoint and self.accent_model:
                _v4_s_jobs.append(
                    self.ask(
                        "solver",
                        "Solve <problem> independently from first principles, checking every subtle contradiction, edge case, or mathematical detail, and return ONLY the required valid JSON object.",
                        8192,
                        512,
                        effort="low",
                        use_accent=True,
                    )
                )
            if _v4_s_jobs:
                _v4_s_res = await asyncio.gather(*_v4_s_jobs, return_exceptions=True)
                for _idx_v4s, _raw_v4s in enumerate(_v4_s_res):
                    if isinstance(_raw_v4s, str) and _raw_v4s.strip():
                        _d_v4s = extract_json_object(_raw_v4s)
                        if isinstance(_d_v4s, dict) and not apex_verify_guards.check_answer_format_gate(self.p.prompt, _d_v4s):
                            _j_v4s = json.dumps(_d_v4s, sort_keys=True, ensure_ascii=False)
                            votes[_j_v4s] += 1
                            evidence[f"v4-cross-{_idx_v4s}"] = ("", _j_v4s)

        ranked = votes.most_common()
        if (
            self.v4_enabled
            and len(ranked) >= 2
            and apex_v4_arena.classify_task_regime(self.p.prompt, "json") == "STRUCTURED_AUDIT"
        ):
            top_cands_json = [r_j for r_j, _ in ranked[:3]]
            merge_raw = await self.ask(
                "structured_merge",
                "EVIDENCE-VERIFIED UNION & PRUNE MERGER: Below are independent JSON audit/analysis candidates from distinct model families for <problem>.\n"
                + "\n\n".join(f"Candidate {ci+1}:\n{cj[:6500]}" for ci, cj in enumerate(top_cands_json))
                + "\n\nSynthesize ONE complete, strictly valid JSON object matching the exact schema requested in <problem> by:\n"
                "1) Keeping every concrete bug, contradiction, invariant break, or edge case backed by verifiable evidence in <problem>,\n"
                "2) Pruning speculative or unsupported false positives, and\n"
                "3) Preserving exact required field names and types. Output ONLY the final JSON object.",
                6144,
                512,
                effort="low",
            )
            merged_obj = extract_json_object(merge_raw)
            if isinstance(merged_obj, dict) and not apex_verify_guards.check_answer_format_gate(self.p.prompt, merged_obj):
                merged_str = json.dumps(merged_obj, sort_keys=True, ensure_ascii=False)
                self.trace.append(dict(stage="v4_structured_merge_hit"))
                return merged_str
        if len(ranked) > 1 and ranked[0][1] < ranked[1][1] + 2:
            top_a, top_b = ranked[0][0], ranked[1][0]
            src_a = next((s for s, r in evidence.values() if r == top_a), "")
            src_b = next((s for s, r in evidence.values() if r == top_b), "")
            if src_a and src_b:
                arb_raw = await self.ask(
                    "exec_arbiter",
                    "EXECUTABLE ARBITER: Two candidate Python programs produced different JSON answers.\n"
                    f"Candidate A ({ranked[0][1]} votes): {top_a}\n```python\n{src_a[:2600]}\n```\n"
                    f"Candidate B ({ranked[1][1]} votes): {top_b}\n```python\n{src_b[:2600]}\n```\n"
                    "Identify the exact mathematical/logic bug between A and B and write ONE concise, independent "
                    "exact verification Python 3 script (using fractions/decimal/50-digit mpmath/brute-force on small cases or exact DP; "
                    + apex_verify_guards.get_sandbox_package_guidance()
                    + ") that prints the true JSON object via json.dumps. Output Python code only.",
                    3072,
                    768,
                )
                arb_src, arb_data = await execute(arb_raw, "exec-arbiter")
                if arb_src and isinstance(arb_data, dict):
                    arb_json = json.dumps(arb_data, sort_keys=True, ensure_ascii=False)
                    if arb_json in (top_a, top_b):
                        self.trace.append(dict(stage="exec_arbiter_hit", picked=arb_json))
                        await self._progress(f"[ApexSwarm · Exec Arbiter] Mechanical tie-break selected: {arb_json}\n")
                        return arb_json
            return await self.judge(ranked[0][0], ranked[1][0])
        return ranked[0][0]

    async def code(self, plans):
        kind = self.p.kind
        js = kind == "js"
        lang = "JavaScript" if js else "Python"
        ntests = max(2, self.lanes // 3)
        nsol = self.lanes - ntests
        if js and not self.node:
            raise RuntimeError("Node is required for a JavaScript task")
        node = self.node if js else None
        sentinel = "APEX_TEST_COMPLETED"
        end = f"console.log('{sentinel}')" if js else f"print('{sentinel}')"
        gate = asyncio.Semaphore(4)

        _v4_regime = apex_v4_arena.classify_task_regime(self.p.prompt, kind) if self.v4_enabled else "DISCRETE_EXACT"
        cand_unsafe_imp: dict[str, bool] = {}

        def _sanitize_cand(c_str: str) -> str:
            if not c_str or js or not self.v4_enabled:
                return c_str
            cleaned, s_notes = apex_v4_arena.sanitize_python_candidate(c_str, self.p.prompt)
            cand_unsafe_imp[cleaned] = apex_v4_arena.has_unsafe_sandbox_imports(s_notes)
            return cleaned

        async def check_timed(candidate, suite):
            src = candidate + "\n\n" + suite + "\n" + end
            if not js and not self.v4_enabled and "from __future__ import annotations" not in candidate:
                src = "from __future__ import annotations\n" + src
            async with gate:
                # Measure pure sandbox execution time INSIDE gate (not semaphore queue wait!)
                t0_s = time.monotonic()
                proc = await asyncio.to_thread(apex_sandbox.execute, src, node=node)
                dt_ms = (time.monotonic() - t0_s) * 1000.0
            ok = proc.returncode == 0 and proc.stdout.rstrip().endswith(sentinel)
            return ok, proc.stderr, dt_ms

        stdio_public_ex = extract_stdio_examples(self.p.prompt) if not js else []

        async def check_stdio_example(candidate: str, inp_s: str, exp_s: str):
            async with gate:
                t0_s = time.monotonic()
                proc = await asyncio.to_thread(
                    apex_sandbox.execute, candidate, node=None, timeout=4, input_text=inp_s
                )
                dt_ms = (time.monotonic() - t0_s) * 1000.0
            if proc.returncode != 0:
                return False, proc.stderr or f"exit_code={proc.returncode}", dt_ms
            got_l = [ln.rstrip() for ln in proc.stdout.strip().splitlines()]
            exp_l = [ln.rstrip() for ln in exp_s.strip().splitlines()]
            if got_l != exp_l:
                return False, f"Expected stdout {exp_l!r}, got {got_l!r}", dt_ms
            return True, "", dt_ms

        async def check_detail(candidate, suite):
            ok, err, _ = await check_timed(candidate, suite)
            return ok, err

        async def check(candidate, suite):
            ok, _, _ = await check_timed(candidate, suite)
            return ok

        async def suite_is_valid(s):
            if not s or not s.strip():
                return False
            if not js and not is_valid_python_syntax(s):
                return False
            ok, err = await check_detail("", s)
            if ok or "SyntaxError" in err:
                return False
            return True

        def _make_solver_coro(idx: int, bud: int, fast: bool, blackboard: str = "", effort_override: str | None = None):
            op_prefix = (blackboard + "\n\n") if blackboard else ""
            kw = {"effort": effort_override} if effort_override is not None else {}
            return self.ask(
                "fast_solver" if fast else "solver",
                op_prefix
                + "Implement the requested solution. Keep the code concise, clean, and complete "
                "(avoid verbose boilerplate or long comments so it never truncates). Deliver only the final source.\nPlan: "
                + plans[idx % len(plans)]
                + "\nCheck: "
                + ANGLES[idx % len(ANGLES)],
                max(4608, bud + 3840),
                bud,
                **kw,
            )

        def _make_test_coro(idx: int):
            return self.ask(
                "blind_test",
                f"Write a short, rock-solid executable {lang} test snippet (15-35 lines max) APPENDED after the "
                "candidate implementation. Use its exact interface directly in the same scope. No solution "
                "implementation, imports of a solution file, logging, mock API, or test framework. Use "
                + (
                    "require('node:assert/strict')"
                    if js
                    else "top-level assert statements"
                )
                + f". Write 2-3 SMALL concrete examples whose expected answers are 100% certain by simple hand calculation. Focus: {ANGLES[(2 * idx + 1) % len(ANGLES)]}. Output code only.",
                3072,
                128,
            )

        def _ingest_solvers(raw_list, buds, rows, cand_list, cand_trunc, cand_budget):
            for idx_s, raw_s in enumerate(raw_list):
                if not raw_s:
                    continue
                code_s = extract_code_block(raw_s, kind)
                if js:
                    code_s = re.sub(r"^\s*export\s+(?:default\s+)?", "", code_s, flags=re.M)
                elif code_s:
                    code_s = _sanitize_cand(code_s)
                if not code_s:
                    continue
                is_trunc = idx_s < len(rows) and rows[idx_s].get("finish") == "length"
                bud_s = buds[idx_s]
                if code_s not in cand_trunc:
                    cand_list.append(code_s)
                    cand_trunc[code_s] = is_trunc
                    cand_budget[code_s] = bud_s
                else:
                    cand_trunc[code_s] = cand_trunc[code_s] and is_trunc
                    cand_budget[code_s] = max(cand_budget[code_s], bud_s)

        def _expand_suites(raw_test_list, existing=None):
            seen = list(existing or [])
            for x in raw_test_list:
                if not x:
                    continue
                s = extract_code_block(x, kind)
                if not s:
                    continue
                if not js:
                    seen.extend(split_python_test_suite(s))
                else:
                    seen.append(s)
            return list(dict.fromkeys(s for s in seen if s))[:14]

        candidates: list[str] = []
        cand_trunc: dict[str, bool] = {}
        cand_budget: dict[str, int] = {}
        specialist_cands: set[str] = set()
        suites: list[str] = []
        _specialist_sniper_ran = False
        _stage_a_has_perfect = False

        # ---- DIRECT DEEP WAVE (v0.2.0+: jev:strong_direct & no public stdio oracle -> 2 deep 24K lanes: Clean-Direct + PlanSearch, high tok/s, zero premature kill) ----
        use_cascade = (self.lanes >= 8 or self.fast_cascade_exit) and nsol >= 4
        _is_quant_sim = bool(self.v4_enabled and _v4_regime == "QUANTITATIVE_SIM")
        _saved_q_harnesses: list[str] = []
        if (self.skip_stage_a or _is_quant_sim) and len(stdio_public_ex) < 2:
            deep_n = 3 if _is_quant_sim else 2
            nt_direct = min(3 if _is_quant_sim else 2, max(3 if _is_quant_sim else 2, ntests))
            deep_buds = [2048, 1536, 1280][:deep_n] if _is_quant_sim else [1536, 1280][:deep_n]
            _dw_eff = os.environ.get("APEX_DEEP_WAVE_EFFORT", "").strip().lower() or "medium"
            _par_ddw_spec = bool(self.parallel_specialist and self.specialist_endpoint and self.specialist_model)
            _par_ddw_acc = bool(self.v4_enabled and self.parallel_specialist and self.accent_endpoint and self.accent_model)
            _spec_note = f" + parallel specialist ({self.specialist_model})" if _par_ddw_spec else ""
            if _par_ddw_acc:
                _spec_note += f" + accent ({self.accent_model})"
            await self._progress(
                f"[ApexSwarm · Direct Deep Wave ({_v4_regime})] Clean-direct + PlanSearch ({deep_n}x {_dw_eff}) + {nt_direct} tests{_spec_note}...\n"
            )
            t0_direct = len(self.trace)
            _use_anchor = bool(_is_quant_sim and "muse" in (self.model or "").lower())
            _clean_instruction = (
                "Implement the complete requested solution cleanly and thoroughly using ONLY standard pure-Python deterministic modules "
                "(do NOT import `time`, `os`, `sys`, or `__future__`; write explicit `__init__` methods rather than `@dataclass`). "
                "Optimize the exact objective, constraints, safety, and active liveness/information-gain criteria specified in <problem>. "
                "Output ONLY the final executable code."
                if self.v4_enabled and not js
                else "Implement the complete requested solution cleanly and thoroughly. Output ONLY the final executable code."
            )
            clean_direct_coro = self.ask(
                "solver",
                _clean_instruction,
                32768 if _use_anchor else 24576,
                deep_buds[0],
                effort="medium" if _use_anchor else _dw_eff,
                extra_req={"x_apex_anchor": True} if _use_anchor else None,
            )
            d_sol_tasks = [asyncio.create_task(clean_direct_coro)] + [
                asyncio.create_task(_make_solver_coro(i, deep_buds[i], False, effort_override=_dw_eff))
                for i in range(1, deep_n)
            ]
            d_test_tasks = [asyncio.create_task(_make_test_coro(i)) for i in range(nt_direct)]
            d_spec_tasks: list[asyncio.Task] = []
            if _par_ddw_spec:
                _specialist_sniper_ran = True
                _ddw_spec_eff = self._specialist_effort(
                    aggressive=(os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes"))
                )
                try:
                    _n_ddw_spec = max(1, min(3, int(os.environ.get("APEX_DDW_SPECIALISTS", "1") or "1")))
                except Exception:
                    _n_ddw_spec = 1
                _spec_prompts = [
                    "Implement the complete requested solution cleanly and thoroughly from scratch (pure deterministic stdlib only; no `time`/`os`/`__future__`), adhering literally to every edge case and environment constraint in <problem>. Output ONLY the final executable code.",
                    "Design an independent, mathematically principled, high-robustness implementation from scratch using an orthogonal strategy from naive heuristics (pure deterministic stdlib only; no `time`/`os`/`__future__`), optimizing both mean and worst-regime performance in <problem>. Output ONLY the final executable code.",
                    "Write a rigorously verified, edge-case-proof implementation from first principles with clean defensive numerical stability and zero extraneous imports. Output ONLY the final executable code.",
                ]
                for _si in range(_n_ddw_spec):
                    _slot_eff = (
                        ("low" if _si == 0 else "medium")
                        if (_is_quant_sim and "beam" in str(self.specialist_model or "").lower())
                        else _ddw_spec_eff
                    )
                    d_spec_tasks.append(
                        asyncio.create_task(
                            self.ask(
                                "solver",
                                _spec_prompts[_si % len(_spec_prompts)],
                                24576 if _is_quant_sim else 16384,
                                0 if _slot_eff == "none" else 1280,
                                effort=_slot_eff,
                                use_specialist=True,
                            )
                        )
                    )
            if _par_ddw_acc:
                _n_acc = 2 if _is_quant_sim else 1
                _acc_prompts = [
                    "Design a mathematically sound, non-stationary & adversarial-robust implementation from first principles for <problem> (pure deterministic Python stdlib only; never import `time`, `os`, `sys`, or `__future__`). Explicitly guard against regime shifts, false positives on healthy confounders, and lock-in states. Output ONLY the final executable code.",
                    "Implement an orthogonal game-theoretic / Bayesian state-estimation solution for <problem> (pure deterministic stdlib only; explicit `__init__`, no `@dataclass` or `__future__`), optimizing worst-case multi-world payoff and strict constraint satisfaction. Output ONLY the final executable code.",
                ]
                for _ai in range(_n_acc):
                    d_spec_tasks.append(
                        asyncio.create_task(
                            self.ask(
                                "solver",
                                _acc_prompts[_ai % len(_acc_prompts)],
                                20480,
                                1024,
                                effort="low",
                                use_accent=True,
                            )
                        )
                    )
            if _is_quant_sim and self.arbiter_model:
                d_spec_tasks.append(
                    asyncio.create_task(
                        self.ask(
                            "solver",
                            "Derive the exact mathematical/statistical formulation required by <problem> and implement a clean, bug-free, deterministic stdlib solution (no `time`/`os`/`__future__`). Output ONLY the final executable code.",
                            20480,
                            1024,
                            effort="low",
                            model_override=self.arbiter_model,
                        )
                    )
                )
            d_quant_tasks: list[asyncio.Task] = []
            if _is_quant_sim and not js:
                d_quant_tasks.append(
                    asyncio.create_task(
                        self.ask("quant_sim", apex_v4_arena.QUANT_HARNESS_PROMPT, 4096, 256, effort="low")
                    )
                )
                if self.arbiter_model:
                    d_quant_tasks.append(
                        asyncio.create_task(
                            self.ask(
                                "quant_sim",
                                apex_v4_arena.QUANT_HARNESS_PROMPT,
                                4096,
                                256,
                                effort="low",
                                model_override=self.arbiter_model,
                            )
                        )
                    )
            p_dsol, p_dtest = set(d_sol_tasks), set(d_test_tasks)
            p_dspec = set(d_spec_tasks)
            p_dquant = set(d_quant_tasks)
            done_dsol = done_dtest = 0
            while (p_dsol and done_dsol < 1) or (p_dtest and done_dtest < nt_direct):
                done_d, _ = await asyncio.wait(p_dsol | p_dtest | p_dspec | p_dquant, return_when=asyncio.FIRST_COMPLETED)
                for t in done_d:
                    if t in p_dsol:
                        p_dsol.remove(t)
                        _r_txt = "" if (t.cancelled() or t.exception() is not None) else (t.result() or "")
                        if extract_code_block(_r_txt, kind) or (len(_r_txt.strip()) >= 80):
                            done_dsol += 1
                    elif t in p_dtest:
                        p_dtest.remove(t)
                        done_dtest += 1
                    elif t in p_dspec:
                        p_dspec.remove(t)
                    elif t in p_dquant:
                        p_dquant.remove(t)
            rem_d = p_dsol | p_dtest | p_dspec | p_dquant
            if rem_d:
                _ddw_wait_s = 165.0 if _is_quant_sim else 120.0
                _, rem_d = await asyncio.wait(rem_d, timeout=_ddw_wait_s)
                for t in rem_d:
                    t.cancel()
                if rem_d:
                    await asyncio.gather(*rem_d, return_exceptions=True)

            def _dval(t):
                if t.cancelled():
                    return ""
                exc = t.exception()
                return "" if exc is not None else t.result()

            direct_rows = [r for r in self.trace[t0_direct:] if r.get("stage") == "solver" and r.get("model") == self.model]
            _ingest_solvers([_dval(t) for t in d_sol_tasks], deep_buds, direct_rows, candidates, cand_trunc, cand_budget)
            if d_spec_tasks:
                for _st in d_spec_tasks:
                    _s_raw = _dval(_st)
                    _s_code = extract_code_block(_s_raw, kind)
                    if js and _s_code:
                        _s_code = re.sub(r"^\s*export\s+(?:default\s+)?", "", _s_code, flags=re.M)
                    elif _s_code:
                        _s_code = _sanitize_cand(_s_code)
                    if _s_code:
                        specialist_cands.add(_s_code)
                        if _s_code not in candidates:
                            candidates.append(_s_code)
                            cand_trunc[_s_code] = False
                            cand_budget[_s_code] = 1536
                        else:
                            cand_budget[_s_code] = max(cand_budget[_s_code], 1536)
            suites = _expand_suites([_dval(t) for t in d_test_tasks])

            # V4 QUANTITATIVE PAYOFF ARENA (replaces binary fast-hit on continuous/stochastic/Byzantine tasks!)
            if _is_quant_sim and candidates and not js:
                _dv_flags_q = await asyncio.gather(*(suite_is_valid(s) for s in suites)) if suites else []
                _q_useful = [s for s, keep in zip(suites, _dv_flags_q) if keep]

                async def _q_vec(c_src: str) -> tuple[bool, ...]:
                    chk = await asyncio.gather(*(check_detail(c_src, s) for s in ["", *_q_useful]))
                    return tuple(bool(ok) for ok, _ in chk)

                _q_vecs = list(await asyncio.gather(*(_q_vec(c) for c in candidates)))
                _q_harnesses = []
                for _qt in d_quant_tasks:
                    _qh_code = extract_code_block(_dval(_qt), "python")
                    if _qh_code and is_valid_python_syntax(_qh_code) and "APEX_QUANT_SCORES" in _qh_code:
                        _qh_clean, _ = apex_v4_arena.sanitize_python_candidate(_qh_code, "")
                        _q_harnesses.append(_qh_clean)
                        _saved_q_harnesses.append(_qh_clean)

                async def _eval_quant_harness(c_src: str, h_src: str) -> float | None:
                    full_q_src = c_src + "\n\n" + h_src
                    async with gate:
                        proc = await asyncio.to_thread(apex_sandbox.execute, full_q_src, node=None, timeout=5)
                    if proc.returncode != 0:
                        return None
                    m_sc = re.search(r"APEX_QUANT_SCORES:\s*(\[[^\]]+\])", proc.stdout)
                    if not m_sc:
                        return None
                    try:
                        arr = json.loads(m_sc.group(1))
                        if isinstance(arr, list) and arr:
                            return apex_v4_arena.compute_maximin_cvar_score([float(x) for x in arr])
                    except Exception:
                        pass
                    return None

                cand_cvar: list[float] = [0.0 for _ in candidates]
                valid_harnesses_used = 0
                for _hs in _q_harnesses:
                    h_scores = await asyncio.gather(*(_eval_quant_harness(c, _hs) for c in candidates))
                    valid_vals = [v for v in h_scores if v is not None and v > -1e8]
                    if len(valid_vals) >= 2 and (max(valid_vals) - min(valid_vals) > 1e-6 or max(valid_vals) > 0):
                        valid_harnesses_used += 1
                        vmin, vmax = min(valid_vals), max(valid_vals)
                        span = max(1e-6, vmax - vmin)
                        for ci, sc in enumerate(h_scores):
                            if sc is not None and sc > -1e8:
                                cand_cvar[ci] += (sc - vmin) / span
                            else:
                                cand_cvar[ci] -= 0.5

                _prefer_prim_q = os.environ.get("APEX_CROSS_FAMILY_PREFER", "specialist").strip().lower() == "primary"
                viable_q = [
                    i for i in range(len(candidates))
                    if _q_vecs[i] and _q_vecs[i][0] and not cand_trunc.get(candidates[i], False)
                ]
                if viable_q:
                    def _q_rank_key(i: int):
                        c_s = candidates[i]
                        v_s = _q_vecs[i]
                        pass_frac = (sum(v_s[1:]) / max(1, len(v_s) - 1)) if len(v_s) > 1 else 1.0
                        fam_pref = (c_s not in specialist_cands) if _prefer_prim_q else (c_s in specialist_cands)
                        return (
                            not cand_unsafe_imp.get(c_s, False),
                            round(pass_frac, 2),
                            round(cand_cvar[i], 4),
                            fam_pref,
                            cand_budget.get(c_s, 0),
                            -i,
                        )

                    q_ranked = sorted(viable_q, key=_q_rank_key, reverse=True)
                    top_q = q_ranked[0]
                    top_pass_frac = (sum(_q_vecs[top_q][1:]) / max(1, len(_q_vecs[top_q]) - 1)) if len(_q_vecs[top_q]) > 1 else 1.0
                    if len(_q_vecs[top_q]) >= 2 and top_pass_frac >= 0.999 and valid_harnesses_used >= 1:
                        chosen_q = top_q
                        if (
                            len(q_ranked) >= 2
                            and candidates[q_ranked[0]] != candidates[q_ranked[1]]
                            and sum(_q_vecs[q_ranked[1]][1:]) >= sum(_q_vecs[q_ranked[0]][1:])
                        ):
                            ia, ib = q_ranked[0], q_ranked[1]
                            ref_raw = await self.ask(
                                "quant_referee",
                                "QUANTITATIVE & SPEC INVARIANT REFEREE: Compare Finalist A vs Finalist B for <problem>.\n"
                                f"Arena stats -> A: tests={sum(_q_vecs[ia][1:])}/{len(_q_vecs[ia])-1}, cvar={cand_cvar[ia]:.3f} | "
                                f"B: tests={sum(_q_vecs[ib][1:])}/{len(_q_vecs[ib])-1}, cvar={cand_cvar[ib]:.3f}.\n"
                                "Check strictly against <problem>:\n"
                                "1) Clean standalone Python execution with zero forbidden imports (`time`, `os`, `sys`, `__future__`),\n"
                                "2) Exact adherence to every signature, return type, and formal invariant/liveness/optimality criterion in <problem> (never pick a passive no-op policy over an active mathematically principled policy),\n"
                                "3) Superior expected and worst-world quantitative performance on the exact objective in <problem>.\n\n"
                                f"=== FINALIST A ===\n```python\n{candidates[ia][:11000]}\n```\n\n"
                                f"=== FINALIST B ===\n```python\n{candidates[ib][:11000]}\n```\n\n"
                                "Reply with ONLY a single letter `A` or `B` on the final line.",
                                2048,
                                512,
                                effort="low",
                            )
                            m_pick = re.findall(r"\b([AB])\b", (ref_raw or "").strip()[-40:])
                            if m_pick and m_pick[-1] == "B":
                                chosen_q = ib
                        self.matrix.append(
                            dict(
                                stage="v4_quantitative_arena",
                                suites=_q_useful,
                                candidates=list(candidates),
                                vectors=_q_vecs,
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=q_ranked,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · v4 Quantitative Arena] Selected finalist #{chosen_q} across {len(viable_q)} viable Tri-Family candidates (harnesses={valid_harnesses_used})!\n"
                        )
                        return candidates[chosen_q]

            # Parallel Cross-Family Fast-Hit right after Direct Deep Wave (DISCRETE_EXACT only!)
            if (not _is_quant_sim) and self.parallel_specialist and specialist_cands and candidates and suites:
                _ddw_aggr = os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
                _dv_flags = await asyncio.gather(*(suite_is_valid(s) for s in suites))
                _ddw_useful = [s for s, keep in zip(suites, _dv_flags) if keep]
                if (len(_ddw_useful) + len(stdio_public_ex)) >= 3:
                    async def _dvec_check(c_src: str) -> tuple[bool, ...]:
                        chk = await asyncio.gather(*(check_detail(c_src, s) for s in ["", *_ddw_useful]))
                        vec = [bool(ok) for ok, _ in chk]
                        if stdio_public_ex:
                            st_res = await asyncio.gather(
                                *(check_stdio_example(c_src, inp_s, exp_s) for inp_s, exp_s in stdio_public_ex)
                            )
                            vec.extend(bool(ok) for ok, _, _ in st_res)
                        return tuple(vec)
                    _d_vecs = list(await asyncio.gather(*(_dvec_check(c) for c in candidates)))
                    _d_perf = [i for i, v in enumerate(_d_vecs) if v and all(v) and not cand_trunc.get(candidates[i], False)]
                    _d_spec_perf = [i for i in _d_perf if candidates[i] in specialist_cands]
                    _d_prim_perf = [i for i in _d_perf if candidates[i] not in specialist_cands]
                    _prefer_prim = os.environ.get("APEX_CROSS_FAMILY_PREFER", "specialist").strip().lower() == "primary"
                    if _d_spec_perf and _d_prim_perf:
                        _pick_pool = _d_prim_perf if _prefer_prim else _d_spec_perf
                        best_ds = max(_pick_pool, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                        self.matrix.append(
                            dict(
                                stage="cross_family_fast_hit",
                                suites=_ddw_useful,
                                specialist_model=self.specialist_model,
                                candidates=list(candidates),
                                vectors=_d_vecs,
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=_d_perf,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · Direct Deep Cross-Family Fast-Hit] {self.specialist_model} + Primary agreed on 100% of {len(_ddw_useful) + len(stdio_public_ex)} tests (prefer={"primary" if _prefer_prim else "specialist"}) -> instant close!\n"
                        )
                        return candidates[best_ds]
                    if _d_spec_perf and (not _prefer_prim) and _ddw_aggr and (len(_ddw_useful) + len(stdio_public_ex)) >= 4:
                        best_ds = max(_d_spec_perf, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                        self.matrix.append(
                            dict(
                                stage="cross_family_specialist_verified",
                                suites=_ddw_useful,
                                specialist_model=self.specialist_model,
                                candidates=list(candidates),
                                vectors=_d_vecs,
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=_d_perf,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · Direct Deep Specialist Verified] {self.specialist_model} passed 100% of {len(_ddw_useful) + len(stdio_public_ex)} independent blind tests -> instant close!\n"
                        )
                        return candidates[best_ds]
        elif use_cascade:
            fast_buds = [192, 320, 448, 640]
            _aggr_nt = os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
            fast_nt = min(2, ntests) if (_aggr_nt and self.fast_cascade_exit and not self.strict_fast_hit) else min(3, ntests)
            t0_fast = len(self.trace)
            bb = WaveBlackboard()
            is_hybrid_code = bool(self.fast_endpoint and self.fast_model)
            # On strict_fast_hit (Jev STRONG_DIRECT), promote upper Stage-A slots to medium effort in parallel
            # so shallow minimal-effort misreadings (e.g. index vs value) cannot trigger premature cascade_fast_hit.
            def _stage_a_effort(slot_idx: int) -> str | None:
                if self.strict_fast_hit and not is_hybrid_code and slot_idx >= 2:
                    return "medium"
                return None
            cand_non_minimal: set[str] = set()
            # Streaming Sample-First Early-Abort (Cortheon CodeForge v7 pattern):
            # When the prompt already includes >=2 literal Sample Input/Output examples (Python),
            # dedicate all 4 Stage-A slots to diverse solvers, verify each in the sandbox the instant
            # it completes via FIRST_COMPLETED, cancel slow stragglers as soon as >=2 pass 100%,
            # and rank by _speed_tier to avoid O(N^2) TLE traps!
            if (not js) and len(stdio_public_ex) >= 2:
                async def _check_stdio_timed(cand_src: str) -> tuple[bool, float, list[dict[str, str]]]:
                    tot_ms = 0.0
                    diffs: list[dict[str, str]] = []
                    for j_ex, (inp_s, exp_s) in enumerate(stdio_public_ex):
                        async with gate:
                            t_s0 = time.perf_counter()
                            proc = await asyncio.to_thread(
                                apex_sandbox.execute, cand_src, node=None, timeout=4, input_text=inp_s
                            )
                            tot_ms += (time.perf_counter() - t_s0) * 1000.0
                        if proc.returncode != 0:
                            if proc.stderr:
                                bb.add_error(proc.stderr)
                            diffs.append(
                                dict(
                                    name=f"sample_{j_ex + 1}",
                                    inp=inp_s[:300],
                                    expected=exp_s[:200],
                                    got=(proc.stdout or "")[:200],
                                    error=_summarize_sandbox_error(proc.stderr or f"exit={proc.returncode}"),
                                )
                            )
                            return False, tot_ms, diffs
                        got_l = [ln.rstrip() for ln in proc.stdout.strip().splitlines()]
                        exp_l = [ln.rstrip() for ln in exp_s.strip().splitlines()]
                        if got_l != exp_l:
                            bb.add_stdio_mismatch(j_ex, exp_s, proc.stdout)
                            diffs.append(
                                dict(
                                    name=f"sample_{j_ex + 1}",
                                    inp=inp_s[:300],
                                    expected=exp_s.strip()[:200],
                                    got=proc.stdout.strip()[:200],
                                    error="",
                                )
                            )
                            return False, tot_ms, diffs
                    return True, tot_ms, diffs

                async def _run_stream_slot(slot_i: int) -> tuple[str, bool, bool, float]:
                    raw_ans = await _make_solver_coro(slot_i, fast_buds[slot_i], True, effort_override=_stage_a_effort(slot_i))
                    fast_rows_now = [r for r in self.trace[t0_fast:] if r.get("stage") == "fast_solver"]
                    trunc_now = bool(fast_rows_now and fast_rows_now[-1].get("finish") == "length")
                    code_s = extract_code_block(raw_ans, kind)
                    if not code_s:
                        return "", trunc_now, False, 0.0
                    ok_io, ms_io, diffs = await _check_stdio_timed(code_s)
                    # CodeForge v8 Inline Wave-1 Executable TIR Self-Repair (zero cross-slot anchoring):
                    # Cancelled immediately if >=2 other slots already pass 100% first.
                    if (not ok_io) and self.enable_inline_code_tir and diffs and not trunc_now:
                        tir_prompt = apex_brute_fuzzer.build_inline_tir_repair_prompt(
                            self.p.prompt, code_s, diffs, stdin_mode=True
                        )
                        repaired_raw = await self.ask("inline_code_tir", tir_prompt, 3072, 256)
                        rep_code = extract_code_block(repaired_raw, kind)
                        if rep_code and rep_code.strip() != code_s.strip() and is_valid_python_syntax(rep_code):
                            rep_ok, rep_ms, _ = await _check_stdio_timed(rep_code)
                            self.trace.append(
                                dict(stage="inline_code_tir_eval", slot=slot_i, passed=rep_ok, ms=round(rep_ms, 2))
                            )
                            if rep_ok:
                                code_s, ok_io, ms_io = rep_code, True, rep_ms
                    return code_s, trunc_now, ok_io, ms_io

                fsol_map = {
                    asyncio.create_task(_run_stream_slot(i)): i
                    for i in range(len(fast_buds))
                }
                pending_stream = set(fsol_map.keys())
                stream_ok_idx: list[int] = []
                stream_ms: dict[int, float] = {}
                stream_vecs: list[tuple[bool]] = []
                while pending_stream:
                    done_s, pending_stream = await asyncio.wait(
                        pending_stream, return_when=asyncio.FIRST_COMPLETED
                    )
                    for t in done_s:
                        slot_i = fsol_map[t]
                        if t.cancelled() or t.exception() is not None:
                            continue
                        code_s, trunc_now, ok_io, ms_io = t.result()
                        if not code_s or code_s in candidates:
                            continue
                        idx_c = len(candidates)
                        candidates.append(code_s)
                        cand_trunc[code_s] = trunc_now
                        cand_budget[code_s] = fast_buds[slot_i]
                        stream_ms[idx_c] = ms_io
                        stream_vecs.append((ok_io,))
                        if _stage_a_effort(slot_i) == "medium":
                            cand_non_minimal.add(code_s)
                        if ok_io and not trunc_now:
                            stream_ok_idx.append(idx_c)
                    _stream_ready = (
                        len(stream_ok_idx) >= 2
                        and (
                            not self.strict_fast_hit
                            or len(stream_ok_idx) >= 3
                            or any(candidates[i] in cand_non_minimal for i in stream_ok_idx)
                        )
                    )
                    if _stream_ready:
                        for pt in pending_stream:
                            pt.cancel()
                        if pending_stream:
                            await asyncio.gather(*pending_stream, return_exceptions=True)
                        pending_stream.clear()
                        break

                if len(stream_ok_idx) >= 2 and (
                    not self.strict_fast_hit
                    or len(stream_ok_idx) >= 3
                    or any(candidates[i] in cand_non_minimal for i in stream_ok_idx)
                ):
                    best_f = max(
                        stream_ok_idx,
                        key=lambda i: (
                            _speed_tier(stream_ms.get(i, 9999.0)),
                            cand_budget.get(candidates[i], 0),
                            -stream_ms.get(i, 9999.0),
                            -i,
                        ),
                    )
                    self.matrix.append(
                        dict(
                            stage="cascade_fast_hit",
                            suites=[f"stdio_example_{j}" for j in range(len(stdio_public_ex))],
                            candidates=candidates,
                            vectors=stream_vecs,
                            truncated=[cand_trunc.get(c, False) for c in candidates],
                            ranking=stream_ok_idx,
                            streaming_early_abort=True,
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Streaming Fast-Hit STDIN] {len(stream_ok_idx)}/{len(candidates)} solvers passed all "
                        f"{len(stdio_public_ex)} public I/O samples (speed_tier={_speed_tier(stream_ms.get(best_f, 0.0))}) -> instant close!\n"
                    )
                    return candidates[best_f]
                # Streaming sample-first did not reach >=2 passing solvers -> let Stage B generate full blind tests
                fast_nt = 0
            elif is_hybrid_code and not self.parallel_specialist:
                # Zero-GPU-Contention Sequential Waves for Apple Silicon Dual-Brain (SpecVerify Stage A):
                # Wave 1A: 100% Clover bandwidth (4 fast drafts) -> Wave 1B: 100% Inkling bandwidth (3 adversarial blind tests)
                await self._progress(
                    "[ApexSwarm · SpecVerify Wave 1A] Running 4 fast Clover drafts at 100% GPU bandwidth...\n"
                )
                fast_sol_res = await asyncio.gather(*(_make_solver_coro(i, fast_buds[i], True) for i in range(len(fast_buds))))
                fast_rows = [r for r in self.trace[t0_fast:] if r.get("stage") == "fast_solver"]
                _ingest_solvers(fast_sol_res, fast_buds, fast_rows, candidates, cand_trunc, cand_budget)
                if candidates:
                    await self._progress(
                        f"[ApexSwarm · SpecVerify Wave 1B] Running {fast_nt} Inkling adversarial blind tests at 100% GPU bandwidth...\n"
                    )
                    fast_test_res = await asyncio.gather(*(_make_test_coro(i) for i in range(fast_nt)))
                    suites = _expand_suites(fast_test_res)
            else:
                _par_stage_a_spec = bool(self.parallel_specialist and self.specialist_endpoint and self.specialist_model)
                fsol_tasks = [asyncio.create_task(_make_solver_coro(i, fast_buds[i], True, effort_override=_stage_a_effort(i))) for i in range(len(fast_buds))]
                ftest_tasks = [asyncio.create_task(_make_test_coro(i)) for i in range(fast_nt)]
                fspec_task = None
                if _par_stage_a_spec:
                    _specialist_sniper_ran = True
                    _s1_eff = self._specialist_effort(aggressive=_aggr_nt)
                    await self._progress(
                        f"[ApexSwarm · Parallel Wave 1+S1] Launching {len(fast_buds)} fast solvers + {fast_nt} blind tests + clean-room specialist ({self.specialist_model}, effort={_s1_eff}) simultaneously...\n"
                    )
                    fspec_task = asyncio.create_task(
                        self.ask(
                            "solver",
                            "Implement the complete requested solution cleanly and thoroughly from scratch, adhering literally to every edge case in <problem>. Output ONLY the final executable code.",
                            16384,
                            0 if _s1_eff == "none" else 768,
                            effort=_s1_eff,
                            use_specialist=True,
                        )
                    )
                p_fsol, p_ftest = set(fsol_tasks), set(ftest_tasks)
                p_fspec = {fspec_task} if fspec_task is not None else set()
                d_fsol = d_ftest = 0
                fsol_quorum = min(3, len(fast_buds))
                while (p_fsol and d_fsol < fsol_quorum) or (p_ftest and d_ftest < fast_nt):
                    done_f, _ = await asyncio.wait(p_fsol | p_ftest | p_fspec, return_when=asyncio.FIRST_COMPLETED)
                    for t in done_f:
                        if t in p_fsol:
                            p_fsol.remove(t)
                            d_fsol += 1
                        elif t in p_ftest:
                            p_ftest.remove(t)
                            d_ftest += 1
                        elif t in p_fspec:
                            p_fspec.remove(t)
                if p_fsol | p_ftest:
                    _, rem_ft = await asyncio.wait(p_fsol | p_ftest, timeout=12.0)
                    for t in rem_ft:
                        t.cancel()
                    if rem_ft:
                        await asyncio.gather(*rem_ft, return_exceptions=True)
                if p_fspec:
                    _, rem_sp = await asyncio.wait(p_fspec, timeout=55.0)
                    for t in rem_sp:
                        t.cancel()
                    if rem_sp:
                        await asyncio.gather(*rem_sp, return_exceptions=True)

                def _ftval(t):
                    if t.cancelled():
                        return ""
                    exc = t.exception()
                    return "" if exc is not None else t.result()

                fast_rows = [r for r in self.trace[t0_fast:] if r.get("stage") == "fast_solver"]
                fsol_vals = [_ftval(t) for t in fsol_tasks]
                _ingest_solvers(fsol_vals, fast_buds, fast_rows, candidates, cand_trunc, cand_budget)
                for slot_i, raw_v in enumerate(fsol_vals):
                    if _stage_a_effort(slot_i) == "medium" and raw_v:
                        cs_m = extract_code_block(raw_v, kind)
                        if js and cs_m:
                            cs_m = re.sub(r"^\s*export\s+(?:default\s+)?", "", cs_m, flags=re.M)
                        if cs_m:
                            cand_non_minimal.add(cs_m)
                if fspec_task is not None:
                    _p_sraw = _ftval(fspec_task)
                    _p_srows = [r for r in self.trace[t0_fast:] if r.get("specialist")]
                    _p_strunc = bool(_p_srows and _p_srows[-1].get("finish") == "length")
                    _p_scode = extract_code_block(_p_sraw, kind)
                    if js and _p_scode:
                        _p_scode = re.sub(r"^\s*export\s+(?:default\s+)?", "", _p_scode, flags=re.M)
                    if _p_scode:
                        specialist_cands.add(_p_scode)
                        cand_non_minimal.add(_p_scode)
                        if _p_scode not in candidates:
                            candidates.append(_p_scode)
                            cand_trunc[_p_scode] = _p_strunc
                            cand_budget[_p_scode] = 1280
                        else:
                            cand_trunc[_p_scode] = cand_trunc[_p_scode] and _p_strunc
                            cand_budget[_p_scode] = max(cand_budget[_p_scode], 1280)
                suites = _expand_suites([_ftval(t) for t in ftest_tasks])
            if candidates:
                v_flags = await asyncio.gather(*(suite_is_valid(s) for s in suites))
                fast_useful = [s for s, keep in zip(suites, v_flags) if keep]

                async def _fvec_detail(c):
                    return list(await asyncio.gather(*(check_detail(c, s) for s in ["", *fast_useful])))

                fast_details = await asyncio.gather(*(_fvec_detail(c) for c in candidates))
                fast_vecs = [tuple(ok for ok, _ in det) for det in fast_details]
                valid_f = [v for v in fast_vecs if v and v[0]]
                if fast_useful and valid_f:
                    keep_j = [j for j in range(len(fast_useful)) if any(v[1 + j] for v in valid_f)]
                    fast_useful = [fast_useful[j] for j in keep_j]
                    fast_details = [[det[0], *(det[1 + j] for j in keep_j)] for det in fast_details]
                    fast_vecs = [tuple([v[0], *(v[1 + j] for j in keep_j)]) for v in fast_vecs]

                # Populate Stage A execution-grounded blackboard before deciding escalation
                for ci, det in enumerate(fast_details):
                    if det and not det[0][0] and det[0][1]:
                        bb.add_error(det[0][1])
                if any(cand_trunc.get(c, False) for c in candidates):
                    bb.add_note(
                        "Some Stage A implementations truncated at max_tokens — keep code concise and complete."
                    )
                for j, suite_s in enumerate(fast_useful):
                    # Only share genuinely discriminating blind tests (some valid cand passed AND some valid cand failed)
                    failed_errs = [
                        det[1 + j][1]
                        for det in fast_details
                        if det and det[0][0] and not det[1 + j][0]
                    ]
                    any_passed = any(det and det[0][0] and det[1 + j][0] for det in fast_details)
                    if any_passed and failed_errs:
                        bb.add_disputed_test(suite_s)
                        for ferr in failed_errs:
                            if ferr:
                                bb.add_error(ferr)

                # Strict lossless early-exit: >=4 valid atomic tests AND >=3 non-truncated fast candidates pass 100%!
                perfect_idx = [
                    i
                    for i, v in enumerate(fast_vecs)
                    if v and all(v) and not cand_trunc.get(candidates[i], False)
                ]
                if perfect_idx and (len(fast_useful) + len(stdio_public_ex)) >= 3:
                    _stage_a_has_perfect = True
                _aggr = os.environ.get("APEX_AGGRESSIVE_CASCADE_EXIT", "").strip().lower() in ("1", "true", "yes")
                _min_tests_hit = 3 if (_aggr and self.fast_cascade_exit and not self.strict_fast_hit) else 4
                _min_solvers_hit = 2 if (_aggr and self.fast_cascade_exit and not self.strict_fast_hit) else 3
                _spec_perfect_idx = [i for i in perfect_idx if candidates[i] in specialist_cands]
                _prim_perfect_idx = [i for i in perfect_idx if candidates[i] not in specialist_cands]
                _prefer_prim_sa = os.environ.get("APEX_CROSS_FAMILY_PREFER", "specialist").strip().lower() == "primary"
                if _spec_perfect_idx and _prim_perfect_idx and (len(fast_useful) + len(stdio_public_ex)) >= 3:
                    _pick_pool_sa = _prim_perfect_idx if _prefer_prim_sa else _spec_perfect_idx
                    best_s = max(_pick_pool_sa, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                    self.matrix.append(
                        dict(
                            stage="cross_family_fast_hit",
                            suites=fast_useful,
                            specialist_model=self.specialist_model,
                            candidates=list(candidates),
                            vectors=fast_vecs,
                            truncated=[cand_trunc.get(c, False) for c in candidates],
                            ranking=perfect_idx,
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Parallel Cross-Family Fast-Hit] {self.specialist_model} + Stage-A agreed on 100% of {len(fast_useful) + len(stdio_public_ex)} tests in Wave 1 (prefer={"primary" if _prefer_prim_sa else "specialist"}) -> instant close!\n"
                    )
                    return candidates[best_s]
                if _spec_perfect_idx and (not _prefer_prim_sa) and self.parallel_specialist and _aggr and (len(fast_useful) + len(stdio_public_ex)) >= 4:
                    best_s = max(_spec_perfect_idx, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                    self.matrix.append(
                        dict(
                            stage="cross_family_specialist_verified",
                            suites=fast_useful,
                            specialist_model=self.specialist_model,
                            candidates=list(candidates),
                            vectors=fast_vecs,
                            truncated=[cand_trunc.get(c, False) for c in candidates],
                            ranking=perfect_idx,
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Cross-Family Specialist Verified] {self.specialist_model} passed 100% of {len(fast_useful) + len(stdio_public_ex)} independent blind tests in Wave 1 -> instant close!\n"
                    )
                    return candidates[best_s]
                _strict_ok = (not self.strict_fast_hit) or any(candidates[i] in cand_non_minimal for i in perfect_idx)
                if len(fast_useful) >= _min_tests_hit and len(perfect_idx) >= _min_solvers_hit and _strict_ok:
                    best_f = max(perfect_idx, key=lambda i: (cand_budget.get(candidates[i], 0), -i))
                    self.matrix.append(
                        dict(
                            stage="cascade_fast_hit",
                            suites=fast_useful,
                            candidates=candidates,
                            vectors=fast_vecs,
                            truncated=[cand_trunc.get(c, False) for c in candidates],
                            ranking=perfect_idx,
                        )
                    )
                    await self._progress(
                        f"[ApexSwarm · Cascade Fast-Hit] {len(perfect_idx)}/4 fast solvers passed all {len(fast_useful)} atomic tests -> instant close!\n"
                    )
                    return candidates[best_f]

                # STDIN/STDOUT fast-hit (1-sample fallback): verify fast_solvers and rank by _speed_tier!
                if not js and len(fast_useful) < 4 and len(stdio_public_ex) == 1:
                    stdio_ex = stdio_public_ex
                    async def _check_stdio(cand_src):
                        tot_ms = 0.0
                        for j_ex, (inp_s, exp_s) in enumerate(stdio_ex):
                            async with gate:
                                t_s0 = time.perf_counter()
                                proc = await asyncio.to_thread(
                                    apex_sandbox.execute, cand_src, node=None, timeout=4, input_text=inp_s
                                )
                                tot_ms += (time.perf_counter() - t_s0) * 1000.0
                            if proc.returncode != 0:
                                if proc.stderr:
                                    bb.add_error(proc.stderr)
                                return False, tot_ms
                            got_l = [ln.rstrip() for ln in proc.stdout.strip().splitlines()]
                            exp_l = [ln.rstrip() for ln in exp_s.strip().splitlines()]
                            if got_l != exp_l:
                                bb.add_stdio_mismatch(j_ex, exp_s, proc.stdout)
                                return False, tot_ms
                        return True, tot_ms

                    stdio_res = await asyncio.gather(*(_check_stdio(c) for c in candidates))
                    stdio_ok = [ok for ok, _ in stdio_res]
                    stdio_ms = [ms for _, ms in stdio_res]
                    stdio_perfect = [
                        i for i, ok in enumerate(stdio_ok) if ok and not cand_trunc.get(candidates[i], False)
                    ]
                    if stdio_perfect and (len(fast_useful) + len(stdio_ex)) >= 3:
                        _stage_a_has_perfect = True
                    if len(stdio_perfect) >= 3:
                        best_f = max(
                            stdio_perfect,
                            key=lambda i: (_speed_tier(stdio_ms[i]), cand_budget.get(candidates[i], 0), -stdio_ms[i], -i),
                        )
                        self.matrix.append(
                            dict(
                                stage="cascade_fast_hit",
                                suites=[f"stdio_example_{j}" for j in range(len(stdio_ex))],
                                candidates=candidates,
                                vectors=[(ok,) for ok in stdio_ok],
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=stdio_perfect,
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · Cascade Fast-Hit STDIN] {len(stdio_perfect)}/{len(candidates)} fast solvers passed all {len(stdio_ex)} public I/O examples -> instant close!\n"
                        )
                        return candidates[best_f]

            # SpecVerify Clean-Bypass Escalation for Hybrid mode:
            # If the fast draft brain (Clover) failed to pass the strict mechanical Stage-A gate,
            # discard Clover's drafts before Stage B so Inkling solves cleanly without weak-draft contamination
            # (preserving verified Inkling blind tests and sandbox error facts in WaveBlackboard).
            if is_hybrid_code and candidates:
                _kept_spec = [(c, cand_trunc.get(c, False), cand_budget.get(c, 1280)) for c in candidates if c in specialist_cands]
                dropped_n = len(candidates) - len(_kept_spec)
                candidates.clear()
                cand_trunc.clear()
                cand_budget.clear()
                for _kc, _kt, _kb in _kept_spec:
                    candidates.append(_kc)
                    cand_trunc[_kc] = _kt
                    cand_budget[_kc] = _kb
                _stage_a_has_perfect = False
                self.trace.append(dict(stage="spec_verify_escalate", kind=kind, dropped_fast_drafts=dropped_n))
                await self._progress(
                    f"[ApexSwarm · SpecVerify Escalation] Discarded {dropped_n} unverified fast drafts -> running clean Inkling Stage B...\n"
                )

            # Cross-Family Specialist Sniper (Wave S1, sequential 0-contention before Stage B):
            # Launches 1 clean-room high-precision candidate on specialist_model (e.g. Qwen3.8-27B Q4/G64)
            # ONLY when >=1 Stage-A solver passed 100% of >=3 tests so cross_family_fast_hit can close immediately!
            # Otherwise Stage B runs first and the post-wave sniper runs once right after Stage B.
            if self.specialist_endpoint and self.specialist_model and (not _specialist_sniper_ran) and _stage_a_has_perfect and candidates:
                _specialist_sniper_ran = True
                await self._progress(
                    f"[ApexSwarm · Specialist Sniper Wave S1] Launching 1 clean-room candidate on {self.specialist_model}...\n"
                )
                t0_spec = len(self.trace)
                spec_eff = self._specialist_effort(aggressive=_aggr_nt)
                spec_raw = await self.ask(
                    "solver",
                    "Implement the complete requested solution cleanly and thoroughly from scratch, adhering literally to every edge case in <problem>. Output ONLY the final executable code.",
                    8192,
                    0 if spec_eff == "none" else 768,
                    effort=spec_eff,
                    use_specialist=True,
                )
                spec_rows = [r for r in self.trace[t0_spec:] if r.get("specialist")]
                spec_trunc = bool(spec_rows and spec_rows[-1].get("finish") == "length")
                spec_code = extract_code_block(spec_raw, kind)
                if js and spec_code:
                    spec_code = re.sub(r"^\s*export\s+(?:default\s+)?", "", spec_code, flags=re.M)
                if spec_code:
                    s_vflags = await asyncio.gather(*(suite_is_valid(s) for s in suites))
                    s_useful = [s for s, keep in zip(suites, s_vflags) if keep]
                    s_checks = await asyncio.gather(*(check_detail(spec_code, s) for s in ["", *s_useful]))
                    s_stdio_ok = True
                    if stdio_public_ex:
                        s_stdio_res = await asyncio.gather(
                            *(check_stdio_example(spec_code, inp_s, exp_s) for inp_s, exp_s in stdio_public_ex)
                        )
                        s_stdio_ok = all(ok for ok, _, _ in s_stdio_res)
                    s_all_ok = (not spec_trunc) and s_stdio_ok and all(ok for ok, _ in s_checks)
                    # Check if any existing Stage-A candidate also passed 100% of these tests
                    prior_agree = False
                    if s_all_ok and candidates and (len(s_useful) + len(stdio_public_ex)) >= 3:
                        for pc in candidates:
                            if cand_trunc.get(pc, False):
                                continue
                            pc_checks = await asyncio.gather(*(check_detail(pc, s) for s in ["", *s_useful]))
                            if all(ok for ok, _ in pc_checks):
                                prior_agree = True
                                break
                    specialist_cands.add(spec_code)
                    if spec_code not in candidates:
                        candidates.append(spec_code)
                        cand_trunc[spec_code] = spec_trunc
                        cand_budget[spec_code] = 1280
                    else:
                        cand_trunc[spec_code] = cand_trunc[spec_code] and spec_trunc
                        cand_budget[spec_code] = max(cand_budget[spec_code], 1280)
                    if s_all_ok and prior_agree:
                        _s1_vec = tuple(bool(ok) for ok, _ in s_checks)
                        self.matrix.append(
                            dict(
                                stage="cross_family_fast_hit",
                                suites=s_useful,
                                specialist_model=self.specialist_model,
                                candidates=list(candidates),
                                vectors=[_s1_vec for _ in candidates],
                                truncated=[cand_trunc.get(c, False) for c in candidates],
                                ranking=[len(candidates) - 1],
                            )
                        )
                        await self._progress(
                            f"[ApexSwarm · Cross-Family Fast-Hit] {self.specialist_model} + Stage-A agreed on 100% of {len(s_useful) + len(stdio_public_ex)} tests -> instant close!\n"
                        )
                        return spec_code

            # Stage B: Escalate to deep full-k=8 solvers reusing the SAME warmed Zero-Copy Shared Prefix KV!
            deep_n = max(4, nsol - len(fast_buds))
            extra_nt = max(1, ntests - fast_nt)
            deep_ladder = (768, 896, 1024, 1152) if self.lanes <= 8 else (768, 1024, 1280, 1536)
            deep_buds = [deep_ladder[i % len(deep_ladder)] for i in range(deep_n)]
            bb_text = bb.render()
            n_clean = max(1, deep_n // 3) if (bb_text and deep_n >= 3) else 0
            n_informed = (deep_n - n_clean) if bb_text else 0
            if bb_text:
                bb_rec = dict(stage="blackboard", kind=kind, informed=n_informed, clean_room=n_clean, text=bb_text)
                self.blackboards.append(bb_rec)
                self.trace.append(bb_rec)
            bb_note = f" + blackboard ({n_informed}/{deep_n} informed, {n_clean} clean-room)" if bb_text else ""
            await self._progress(
                f"[ApexSwarm · Cascade Stage B] Escalating {deep_n} deep full-k8 solvers + {extra_nt} tests over warmed prefix{bb_note}...\n"
            )
            t0_deep = len(self.trace)
            sol_tasks = [
                asyncio.create_task(
                    _make_solver_coro(
                        len(fast_buds) + i,
                        deep_buds[i],
                        False,
                        blackboard=(bb_text if i < n_informed else ""),
                    )
                )
                for i in range(deep_n)
            ]
            test_tasks = [asyncio.create_task(_make_test_coro(fast_nt + i)) for i in range(extra_nt)]
            deep_sol_tasks = {sol_tasks[i] for i in range(deep_n) if deep_buds[i] >= 1024}
            sol_quorum = max(3, (deep_n * 7 + 9) // 10)
            test_quorum = extra_nt
            pending_sol = set(sol_tasks)
            pending_test = set(test_tasks)
            done_sol = done_deep = done_test = 0
            while (
                (pending_sol and (done_sol < sol_quorum or (deep_sol_tasks and done_deep < 1)))
                or (pending_test and done_test < test_quorum)
            ):
                done, _ = await asyncio.wait(pending_sol | pending_test, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    if t in pending_sol:
                        pending_sol.remove(t)
                        done_sol += 1
                        if t in deep_sol_tasks:
                            done_deep += 1
                    elif t in pending_test:
                        pending_test.remove(t)
                        done_test += 1
            rem_all = pending_sol | pending_test
            if rem_all:
                _, rem_all = await asyncio.wait(rem_all, timeout=5.0)
                for t in rem_all:
                    t.cancel()
                if rem_all:
                    await asyncio.gather(*rem_all, return_exceptions=True)

            def _tval(t):
                if t.cancelled():
                    return ""
                exc = t.exception()
                return "" if exc is not None else t.result()

            deep_rows = [r for r in self.trace[t0_deep:] if r.get("stage") == "solver"]
            _ingest_solvers([_tval(t) for t in sol_tasks], deep_buds, deep_rows, candidates, cand_trunc, cand_budget)
            suites = _expand_suites([_tval(t) for t in test_tasks], existing=suites)
        else:
            # Small-lane direct path (< 8 lanes)
            ladder = (192, 384, 768, 1280)
            buds = [ladder[i % len(ladder)] for i in range(nsol)]
            trace_start = len(self.trace)
            res = await asyncio.gather(
                *(_make_solver_coro(i, buds[i], False) for i in range(nsol)),
                *(_make_test_coro(i) for i in range(ntests)),
            )
            solver_rows = [r for r in self.trace[trace_start:] if r.get("stage") == "solver"]
            _ingest_solvers(res[:nsol], buds, solver_rows, candidates, cand_trunc, cand_budget)
            suites = _expand_suites(res[nsol:])

        if self.specialist_endpoint and self.specialist_model and not _specialist_sniper_ran:
            _specialist_sniper_ran = True
            await self._progress(
                f"[ApexSwarm · Specialist Sniper] Launching 1 sequential clean-room 4-bit candidate on {self.specialist_model} (0 Metal contention)...\n"
            )
            t0_spec2 = len(self.trace)
            spec_eff2 = self._specialist_effort()
            spec_raw2 = await self.ask(
                "solver",
                "Implement the complete requested solution cleanly and thoroughly from scratch, adhering literally to every edge case in <problem>. Output ONLY the final executable code.",
                8192,
                0 if spec_eff2 == "none" else 896,
                effort=spec_eff2,
                use_specialist=True,
            )
            spec_rows2 = [r for r in self.trace[t0_spec2:] if r.get("specialist")]
            spec_trunc2 = bool(spec_rows2 and spec_rows2[-1].get("finish") == "length")
            spec_code2 = extract_code_block(spec_raw2, kind)
            if js and spec_code2:
                spec_code2 = re.sub(r"^\s*export\s+(?:default\s+)?", "", spec_code2, flags=re.M)
            if spec_code2:
                specialist_cands.add(spec_code2)
                if spec_code2 not in candidates:
                    candidates.append(spec_code2)
                    cand_trunc[spec_code2] = spec_trunc2
                    cand_budget[spec_code2] = 1280
                else:
                    cand_trunc[spec_code2] = cand_trunc[spec_code2] and spec_trunc2
                    cand_budget[spec_code2] = max(cand_budget[spec_code2], 1280)

        def _extract_or_raw_code(raw_text: str) -> str:
            extracted = extract_code_block(raw_text, kind)
            if js and extracted:
                extracted = re.sub(r"^\s*export\s+(?:default\s+)?", "", extracted, flags=re.M)
            if extracted:
                return extracted
            cleaned = (raw_text or "").strip()
            if not cleaned:
                return ""
            if not js and is_valid_python_syntax(cleaned) and any(k in cleaned for k in ("def ", "class ", "import ", "print(", "input(")):
                return cleaned
            if js and any(k in cleaned for k in ("function ", "const ", "let ", "class ", "=>")):
                return re.sub(r"^\s*export\s+(?:default\s+)?", "", cleaned, flags=re.M)
            return ""

        if not candidates:
            # Step 1: Collect longest captured reasoning trace from truncated solvers
            best_reason = ""
            for r in self.trace:
                if r.get("stage") in ("solver", "fast_solver") and r.get("reasoning"):
                    r_str = str(r["reasoning"])
                    if len(r_str) > len(best_reason):
                        best_reason = r_str
            # Step 2: Code Headroom Escalation (16,384 tokens UNCAPPED, bypassing 8192 cap!)
            # On Splash 1.7.3, Inkling opens its own <think> even with effort=none, so hard algorithmic
            # problems need >8192 tokens to finish reasoning and emit code cleanly.
            tried_headroom = False
            if best_reason:
                tried_headroom = True
                await self._progress(
                    "[ApexSwarm · Code Headroom + Thought-Harvest] Solvers hit 8K cap -> escalating uncapped 16K harvest lane with captured analysis...\n"
                )
                th_raw = await self.ask(
                    "headroom_harvest",
                    "You already derived the core algorithm in the partial reasoning trace below, but hit the token limit before emitting code. "
                    "Finish the final step concisely without restarting from scratch, and output ONLY the complete, clean, runnable final code:\n\n"
                    "<partial_analysis>\n" + best_reason[-6000:] + "\n</partial_analysis>",
                    24576,
                    512,
                    effort="none",
                )
                th_code = _extract_or_raw_code(th_raw)
                if th_code:
                    candidates.append(th_code)
                    cand_trunc[th_code] = False
                    cand_budget[th_code] = 1536
                    self.trace.append(dict(stage="thought_harvest_hit", kind=kind, reason_chars=len(best_reason)))
                else:
                    for r in reversed(self.trace):
                        if r.get("stage") == "headroom_harvest" and r.get("reasoning"):
                            if len(str(r["reasoning"])) > len(best_reason):
                                best_reason = str(r["reasoning"])
                            break
            if not candidates and not tried_headroom:
                await self._progress(
                    "[ApexSwarm · Code Headroom Escalation] Launching 1 uncapped 16K solver lane...\n"
                )
                hr_raw = await self.ask(
                    "headroom_solver",
                    "Implement the complete requested solution cleanly and concisely. Output ONLY the final executable code.",
                    24576,
                    1536,
                    effort="medium",
                )
                hr_code = _extract_or_raw_code(hr_raw)
                if hr_code:
                    candidates.append(hr_code)
                    cand_trunc[hr_code] = False
                    cand_budget[hr_code] = 1536
                    self.trace.append(dict(stage="code_headroom_hit", kind=kind))
                else:
                    for r in reversed(self.trace):
                        if r.get("stage") in ("headroom_solver", "headroom_harvest") and r.get("reasoning"):
                            if len(str(r["reasoning"])) > len(best_reason):
                                best_reason = str(r["reasoning"])
                            break
            # Step 3: Guaranteed zero-thinking transcriber on fast Kapitsa backend (strictly obeys reasoning_effort="none"!)
            if not candidates and self.fast_transcribe_endpoint and self.fast_transcribe_model:
                await self._progress(
                    "[ApexSwarm · Fast Transcriber] Transcribing captured Inkling analysis into executable code (reasoning_effort=none)...\n"
                )
                ft_prompt = (
                    "Transcribe the algorithm and solution from the analysis below into clean, complete, runnable code. "
                    "Output ONLY the final code block.\n\n<partial_analysis>\n" + best_reason[-5500:] + "\n</partial_analysis>"
                    if best_reason
                    else "Implement the complete requested solution directly and concisely. Output only the final code."
                )
                ft_raw = await self.ask("fast_harvest", ft_prompt, 4096, 0, effort="none")
                ft_code = _extract_or_raw_code(ft_raw)
                if ft_code:
                    candidates.append(ft_code)
                    cand_trunc[ft_code] = False
                    cand_budget[ft_code] = 192
                    self.trace.append(dict(stage="fast_harvest_hit", kind=kind))
        if not candidates:
            raise RuntimeError("All solver responses were empty")

        valid_flags = await asyncio.gather(*(suite_is_valid(s) for s in suites))
        useful = [s for s, keep in zip(suites, valid_flags) if keep]

        # Mandatory protected checks: public STDIN/STDOUT examples from <problem> are ALWAYS evaluated
        # across every lane/stage (including 4L, Stage B, and final repair) and NEVER auto-dropped!
        def _format_stdio_label(j_ex: int, inp_s: str, exp_s: str) -> str:
            return f"# PUBLIC STDIN EXAMPLE #{j_ex + 1}\n# Input: {inp_s.strip()[:120]!r}\n# Expected stdout: {exp_s.strip()[:120]!r}"

        async def vector_timed(c):
            suite_res = await asyncio.gather(*(check_timed(c, s) for s in ["", *useful]))
            if stdio_public_ex:
                stdio_res = await asyncio.gather(
                    *(check_stdio_example(c, inp_s, exp_s) for inp_s, exp_s in stdio_public_ex)
                )
            else:
                stdio_res = []
            all_res = [*suite_res, *stdio_res]
            vec = tuple(ok for ok, _, _ in all_res)
            errs = [err for _, err, _ in all_res]
            total_ms = sum(ms for _, _, ms in all_res)
            return vec, errs, total_ms

        v_results = await asyncio.gather(*(vector_timed(c) for c in candidates))
        vectors = [r[0] for r in v_results]
        cand_errs = [r[1] for r in v_results]
        cand_ms = [r[2] for r in v_results]

        # Conditioned 0%-pass test audit: instead of blindly dropping every test that fails on 100%
        # of valid candidates, audit semantic AssertionError suites (2/2 VALID required) to rescue
        # legitimate bug-catchers exposing a bug shared across all candidates!
        # Public STDIN/STDOUT example slots at the tail of `vectors` are ALWAYS protected.
        n_stdio = len(stdio_public_ex)
        valid_cands_idx = [i for i, v in enumerate(vectors) if v and v[0]]
        rescued_suites: list[str] = []
        if useful and valid_cands_idx:
            passing_idx = [
                j
                for j in range(len(useful))
                if any(vectors[ci][1 + j] for ci in valid_cands_idx)
            ]
            all_fail_idx = [j for j in range(len(useful)) if j not in passing_idx]
            rescued_idx: list[int] = []
            if all_fail_idx:
                _struct_err_re = re.compile(
                    r"(SyntaxError|NameError|ImportError|ModuleNotFoundError|AttributeError|"
                    r"time limit exceeded|missing \d+ required positional|takes \d+ positional argument|unexpected keyword argument)",
                    re.I,
                )
                audit_candidates: list[tuple[int, list[str]]] = []
                for j in all_fail_idx:
                    errs_j = [_summarize_sandbox_error(cand_errs[ci][1 + j]) for ci in valid_cands_idx]
                    errs_j = [e for e in errs_j if e and not _struct_err_re.search(e)]
                    if not errs_j:
                        continue
                    audit_candidates.append((j, errs_j))
                if audit_candidates:
                    to_audit = audit_candidates[:2]
                    audit_flags = await asyncio.gather(
                        *(self.audit_test_suite(useful[j], errs_j) for j, errs_j in to_audit)
                    )
                    for (j, _), keep_valid in zip(to_audit, audit_flags):
                        if keep_valid:
                            rescued_idx.append(j)
                            rescued_suites.append(useful[j])
                    if rescued_idx:
                        self.trace.append(
                            dict(stage="audit_test_rescued", count=len(rescued_idx), indices=rescued_idx)
                        )
                        await self._progress(
                            f"[ApexSwarm · Test Audit] Rescued {len(rescued_idx)} verified 0%-pass test(s) exposing a shared bug!\n"
                        )
            keep_idx = sorted(set(passing_idx) | set(rescued_idx))
            if len(keep_idx) < len(useful):
                n_old_useful = len(useful)
                useful = [useful[j] for j in keep_idx]
                vectors = [
                    tuple([v[0], *(v[1 + j] for j in keep_idx), *(v[1 + n_old_useful :] if n_stdio else ())])
                    for v in vectors
                ]

        groups = Counter(vectors)
        trunc_flags = [cand_trunc.get(c, False) for c in candidates]
        budget_scores = [cand_budget.get(c, 0) for c in candidates]

        w2_cvar: list[float] = [0.0 for _ in candidates]
        w2_quant_used = 0
        if _is_quant_sim and os.environ.get("APEX_V4_W2_CVAR", "").strip() == "1" and _saved_q_harnesses and candidates and not js:
            async def _eval_w2_qharness(c_src: str, h_src: str) -> float | None:
                full_q_src = c_src + "\n\n" + h_src
                async with gate:
                    proc = await asyncio.to_thread(apex_sandbox.execute, full_q_src, node=None, timeout=5)
                if proc.returncode != 0:
                    return None
                m_sc = re.search(r"APEX_QUANT_SCORES:\s*(\[[^\]]+\])", proc.stdout)
                if not m_sc:
                    return None
                try:
                    arr = json.loads(m_sc.group(1))
                    if isinstance(arr, list) and arr:
                        return apex_v4_arena.compute_maximin_cvar_score([float(x) for x in arr])
                except Exception:
                    pass
                return None

            for _hs in _saved_q_harnesses:
                h_scores = await asyncio.gather(*(_eval_w2_qharness(c, _hs) for c in candidates))
                valid_vals = [v for v in h_scores if v is not None and v > -1e8]
                if len(valid_vals) >= 2 and (max(valid_vals) - min(valid_vals) > 1e-6 or max(valid_vals) > 0):
                    w2_quant_used += 1
                    vmin, vmax = min(valid_vals), max(valid_vals)
                    span = max(1e-6, vmax - vmin)
                    for ci, sc in enumerate(h_scores):
                        if sc is not None and sc > -1e8:
                            w2_cvar[ci] += (sc - vmin) / span
                        else:
                            w2_cvar[ci] -= 0.5

        def _rank_key(i: int):
            # Prioritize: syntax valid -> non-truncated -> safe imports (v4) -> public stdio passes -> total passes -> Wave-2 CVaR (v4) -> deep budget -> consensus -> speed tier
            v = vectors[i]
            stdio_passes = sum(v[-n_stdio:]) if n_stdio else 0
            safe_ok = (not cand_unsafe_imp.get(candidates[i], False)) if self.v4_enabled else True
            return (
                v[0],
                not trunc_flags[i],
                safe_ok,
                stdio_passes,
                sum(v),
                round(w2_cvar[i], 4) if w2_quant_used > 0 else 0.0,
                budget_scores[i] >= 1024,
                groups[v],
                _speed_tier(cand_ms[i]),
            )

        ranked = sorted(range(len(candidates)), key=_rank_key, reverse=True)
        best = ranked[0]

        # Behavioral Differential Probe (CodeForge v7): when >=2 distinct valid candidates tie on
        # the top pass vector, probe observed outputs WITHOUT asserts to uncover hidden disagreements!
        diff_info: dict | None = None
        diff_diverged = False
        diff_other_idx: int | None = None
        top_tied = [
            i for i in ranked
            if vectors[i] == vectors[best] and vectors[i][0] and not trunc_flags[i]
        ]
        if len(top_tied) >= 2:
            probe_sentinel = "APEX_PROBE_DONE"
            probe_end = f"console.log('{probe_sentinel}')" if js else f"print('{probe_sentinel}')"
            raw_probe = await self.ask(
                "diff_probe",
                f"Write a short, assertion-free {lang} behavioral probe (under 30 lines) APPENDED after the "
                "candidate implementation. Call the required API on 6-10 diverse concrete and edge-case inputs "
                "(including empty/boundary/tie/nested/ordering cases) and print each observed result on its own line "
                + ("using console.log(JSON.stringify(...))" if js else "using print(repr(...))")
                + ". Wrap each call in try/except so one error does not abort later cases. NO assert statements, "
                "NO expected answers, NO solution implementation. Output code only.",
                2560,
                128,
            )
            probe_code = extract_code_block(raw_probe, kind)
            if probe_code and (js or is_valid_python_syntax(probe_code)):
                async def _run_probe(cand_src: str) -> tuple[bool, str]:
                    src = cand_src + "\n\n" + probe_code + "\n" + probe_end
                    if not js and "from __future__ import annotations" not in cand_src:
                        src = "from __future__ import annotations\n" + src
                    async with gate:
                        proc = await asyncio.to_thread(apex_sandbox.execute, src, node=node, timeout=5)
                    ok_p = proc.returncode == 0 and proc.stdout.rstrip().endswith(probe_sentinel)
                    if not ok_p:
                        return False, ""
                    body_out = proc.stdout.rstrip()[: -len(probe_sentinel)]
                    return True, _normalize_probe_output(body_out)

                probe_targets = top_tied[:4]
                probe_res = await asyncio.gather(*(_run_probe(candidates[i]) for i in probe_targets))
                valid_probe_outs = [
                    (i, out_s) for i, (ok_p, out_s) in zip(probe_targets, probe_res) if ok_p and out_s
                ]
                distinct_outs: dict[str, int] = {}
                for ci, out_s in valid_probe_outs:
                    distinct_outs.setdefault(out_s, ci)
                if len(distinct_outs) >= 2:
                    items_d = list(distinct_outs.items())
                    (out_a, idx_a), (out_b, idx_b) = items_d[0], items_d[1]
                    ref_verdict = await self.referee_diff(
                        candidates[idx_a], candidates[idx_b], probe_code, out_a, out_b
                    )
                    diff_info = dict(
                        probe=probe_code[:1600],
                        pair=[idx_a, idx_b],
                        outputs={str(idx_a): out_a[:800], str(idx_b): out_b[:800]},
                        referee=ref_verdict,
                    )
                    self.trace.append(dict(stage="diff_probe_divergence", **diff_info))
                    await self._progress(
                        f"[ApexSwarm · DiffProbe] Exposed hidden behavioral divergence between tied candidates ({idx_a} vs {idx_b}) -> referee={ref_verdict}\n"
                    )
                    if ref_verdict == "A":
                        best = idx_a
                        diff_other_idx = idx_b
                    elif ref_verdict == "B":
                        best = idx_b
                        diff_other_idx = idx_a
                    else:
                        best = idx_a
                        diff_other_idx = idx_b
                        diff_diverged = True

        matrix_entry = dict(
            suites=useful,
            candidates=candidates,
            vectors=vectors,
            elapsed_ms=cand_ms,
            truncated=trunc_flags,
            ranking=ranked,
            rescued_suites=list(rescued_suites),
            stdio_examples=stdio_public_ex,
            diff_diverged=diff_diverged,
        )
        if diff_info is not None:
            matrix_entry["diff_probe"] = diff_info
        self.matrix.append(matrix_entry)

        # Only early-exit without discriminator/review when >=3 valid tests, a deep (>=768) candidate
        # agrees on 100% pass (including ALL public STDIN/STDOUT examples!), AND no unresolved diff_probe divergence or rescued shared-bug test exists!
        deep_agrees = any(
            vectors[i] == vectors[best] and budget_scores[i] >= 768 and not trunc_flags[i]
            for i in range(len(candidates))
        )
        _brute_fuzz_ran = False

        async def _maybe_sound_brute_fuzz(cur_best_idx: int, extra_candidates: list[str] | None = None) -> str | None:
            nonlocal _brute_fuzz_ran
            if _brute_fuzz_ran or js or (not self.enable_brute_fuzz) or len(stdio_public_ex) < 2 or not candidates:
                return None
            _brute_fuzz_ran = True
            fuzz_raw = await self.ask(
                "brute_fuzzer",
                apex_brute_fuzzer.build_brute_fuzzer_prompt(self.p.prompt, stdio_public_ex),
                2560,
                512,
            )
            fuzz_src = extract_code_block(fuzz_raw, "python")
            if not fuzz_src:
                return None
            oracle = await asyncio.to_thread(
                apex_brute_fuzzer.run_sound_brute_oracle, fuzz_src, stdio_public_ex
            )
            self.trace.append(
                dict(
                    stage="brute_oracle",
                    sound=oracle.sound,
                    samples_passed=oracle.samples_passed,
                    samples_total=oracle.samples_total,
                    pairs=len(oracle.oracle_pairs),
                    error=oracle.error[:200],
                )
            )
            if not (oracle.sound and oracle.oracle_pairs):
                return None
            pool_codes: list[tuple[str, float]] = [(candidates[cur_best_idx], cand_ms[cur_best_idx])]
            for extra_c in (extra_candidates or []):
                if extra_c and all(extra_c != pc for pc, _ in pool_codes):
                    pool_codes.append((extra_c, cand_ms[cur_best_idx]))
            for idx in range(len(candidates)):
                if len(pool_codes) >= 4:
                    break
                if (
                    idx != cur_best_idx
                    and not trunc_flags[idx]
                    and (not n_stdio or sum(vectors[idx][-n_stdio:]) == n_stdio)
                    and all(candidates[idx] != pc for pc, _ in pool_codes)
                ):
                    pool_codes.append((candidates[idx], cand_ms[idx]))
            fuzz_results = await asyncio.gather(
                *(
                    asyncio.to_thread(
                        apex_brute_fuzzer.eval_candidate_on_oracle_pairs,
                        code_c,
                        oracle.oracle_pairs,
                    )
                    for code_c, _ in pool_codes
                )
            )
            best_pos, best_f_res = max(
                enumerate(fuzz_results),
                key=lambda item: (item[1].passed, _speed_tier(pool_codes[item[0]][1]), -item[1].runtime_ms),
            )
            best_f_code = pool_codes[best_pos][0]
            if best_pos != 0 and best_f_res.passed > fuzz_results[0].passed:
                self.trace.append(
                    dict(
                        stage="brute_fuzz_promote_sibling",
                        old_passed=fuzz_results[0].passed,
                        new_passed=best_f_res.passed,
                        total=best_f_res.total,
                    )
                )
                await self._progress(
                    f"[ApexSwarm · Sound Brute Fuzzer] Promoted sibling ({best_f_res.passed}/{best_f_res.total} vs {fuzz_results[0].passed}/{best_f_res.total}).\n"
                )
                return best_f_code
            if (not best_f_res.perfect) and best_f_res.minimal_ce is not None:
                ce_prompt = apex_brute_fuzzer.build_counterexample_repair_prompt(
                    self.p.prompt, best_f_code, best_f_res.minimal_ce, mode="surgical"
                )
                ce_raw = await self.ask(
                    "ce_repair",
                    ce_prompt,
                    4096,
                    768,
                    use_specialist=bool(self.specialist_endpoint and self.specialist_model),
                )
                ce_src = extract_code_block(ce_raw, "python")
                if ce_src and is_valid_python_syntax(ce_src):
                    ce_vec, _, _ = await vector_timed(ce_src)
                    ce_stdio_ok = (not n_stdio) or (sum(ce_vec[-n_stdio:]) == n_stdio)
                    if ce_stdio_ok:
                        ce_fuzz = await asyncio.to_thread(
                            apex_brute_fuzzer.eval_candidate_on_oracle_pairs,
                            ce_src,
                            oracle.oracle_pairs,
                        )
                        self.trace.append(
                            dict(
                                stage="brute_fuzz_ce_repair",
                                old_passed=best_f_res.passed,
                                new_passed=ce_fuzz.passed,
                                total=ce_fuzz.total,
                            )
                        )
                        if ce_fuzz.passed > best_f_res.passed:
                            await self._progress(
                                f"[ApexSwarm · Sound Brute Fuzzer] Counterexample repair rescued solution ({best_f_res.passed}->{ce_fuzz.passed}/{ce_fuzz.total}).\n"
                            )
                            return ce_src
            return None

        top_agree_idxs = [
            i for i in range(len(candidates)) if vectors[i] == vectors[best] and not trunc_flags[i]
        ]
        cross_family_agrees = bool(
            specialist_cands
            and len(top_agree_idxs) >= 2
            and any(candidates[i] in specialist_cands for i in top_agree_idxs)
            and any(candidates[i] not in specialist_cands for i in top_agree_idxs)
        )
        if (
            (len(useful) + n_stdio) >= 2
            and (
                ((len(useful) + n_stdio) >= 3 and groups[vectors[best]] >= 3)
                or cross_family_agrees
            )
            and all(vectors[best])
            and not trunc_flags[best]
            and deep_agrees
            and not diff_diverged
            and not rescued_suites
        ):
            fuzz_pick = await _maybe_sound_brute_fuzz(best)
            return fuzz_pick if fuzz_pick is not None else candidates[best]

        if len(candidates) > 1 or rescued_suites or (n_stdio and not all(vectors[best][-n_stdio:])):
            other = None
            if len(candidates) > 1:
                other = (
                    diff_other_idx
                    if diff_other_idx is not None and diff_other_idx != best
                    else next((i for i in ranked[1:] if vectors[i] != vectors[best]), ranked[1])
                )
            def probe_note(a, b):
                if diff_info is None or {a, b} != set(diff_info["pair"]):
                    return ""
                out_map = diff_info["outputs"]
                verdict = diff_info["referee"]
                if a != diff_info["pair"][0] and verdict in ("A", "B"):
                    verdict = "A" if verdict == "B" else "B"
                return (
                    "\nObserved behavioral divergence on probe:\n"
                    f"Probe:\n{diff_info['probe'][:1000]}\n"
                    f"Candidate A output:\n{out_map[str(a)][:500]}\n"
                    f"Candidate B output:\n{out_map[str(b)][:500]}\n"
                    f"Referee verdict: {verdict}\n"
                )
            if len(candidates) > 1 and other is not None:
                # This test writer sees both parents (clipped to prevent prompt bloat) + any concrete diff_probe counterexample.
                discriminant = await self.ask(
                    "discriminator",
                    f"Write one concise runnable {lang} regression test (under 35 lines) for the "
                    "original API that distinguishes the following candidates. Derive expected result from the "
                    "spec. The test will be appended to each solution. Code only.\nA:\n"
                    + candidates[best][:12000]
                    + "\nB:\n"
                    + candidates[other][:12000]
                    + probe_note(best, other),
                    3072,
                    128,
                )
                extra = extract_code_block(discriminant, kind)
                if extra and await suite_is_valid(extra):
                    extra_res = await asyncio.gather(*(check_timed(c, extra) for c in candidates))
                    extra_passes = [ok for ok, _, _ in extra_res]
                    if any(extra_passes[i] for i in range(len(candidates)) if vectors[i][0]):
                        useful.append(extra)
                        if n_stdio:
                            vectors = [
                                tuple([*v[:-n_stdio], ep, *v[-n_stdio:]])
                                for v, ep in zip(vectors, extra_passes)
                            ]
                        else:
                            vectors = [tuple([*v, ep]) for v, ep in zip(vectors, extra_passes)]
                        cand_ms = [m + r[2] for m, r in zip(cand_ms, extra_res)]
                        groups = Counter(vectors)
                        ranked = sorted(range(len(candidates)), key=_rank_key, reverse=True)
                        best = ranked[0]

            parents = [best, *(i for i in ranked if i != best)][:3]
            if diff_info is not None and best in diff_info["pair"]:
                probe_peer = next(i for i in diff_info["pair"] if i != best)
                parents = [best, probe_peer, *(i for i in ranked if i not in (best, probe_peer))][:3]
            diff_note = probe_note(best, parents[1]) if len(parents) > 1 else ""
            n_u = len(useful)
            failures = [s for s, ok in zip(useful, vectors[best][1 : 1 + n_u]) if not ok]
            if n_stdio:
                for j_ex, (inp_s, exp_s) in enumerate(stdio_public_ex):
                    if not vectors[best][1 + n_u + j_ex]:
                        failures.insert(0, _format_stdio_label(j_ex, inp_s, exp_s))
            for rs in rescued_suites:
                if rs not in failures:
                    failures.insert(0, rs)
            fail_block = "\n".join(failures)[:2800]

            # Parallel Diverse Repair (or Sequential Cross-Family Repair when specialist is active to avoid Metal contention):
            # (1) surgical synthesis seeing top parents + (2) clean-room rewrite WITHOUT leader code!
            repair_start = len(self.trace)
            _surg_prompt = (
                "Synthesize a concise, complete, bug-free implementation (no truncation, no verbose comments) using the contract and these "
                "alternative implementations. Verified failing/disputed tests must be checked strictly against <problem>. Output only complete code.\n"
                + "\n\n".join(candidates[i][:14000] for i in parents)
                + "\nDisputed/failing tests:\n"
                + fail_block
                + diff_note
            )
            _clean_prompt = (
                "Write a clean, concise, independent bug-free implementation FROM SCRATCH adhering literally to <problem> "
                "(do not repeat common bugs). Pay special attention to the failing/disputed tests and observed edge cases below. "
                "Output only complete code.\n"
                + ("Failing/disputed tests to satisfy (verify against <problem>):\n" + fail_block if fail_block else "")
                + diff_note
            )
            if self.specialist_endpoint and self.specialist_model:
                _rep_eff = self._specialist_effort()
                _clean_coro = self.ask(
                    "repair_clean_room",
                    _clean_prompt,
                    8192 if self.parallel_specialist else 5632,
                    0 if _rep_eff == "none" else 768,
                    effort=_rep_eff,
                    use_specialist=True,
                )
                if self.parallel_specialist:
                    raw_surgical, raw_clean = await asyncio.gather(
                        self.ask("repair", _surg_prompt, 8192, 640),
                        _clean_coro,
                    )
                else:
                    raw_surgical = await self.ask("repair", _surg_prompt, 5632, 640)
                    raw_clean = await _clean_coro
            else:
                raw_surgical, raw_clean = await asyncio.gather(
                    self.ask("repair", _surg_prompt, 5632, 640),
                    self.ask("repair_clean_room", _clean_prompt, 5632, 640),
                )
            rep_rows = self.trace[repair_start:]
            surg_rows = [r for r in rep_rows if r.get("stage") == "repair"]
            clean_rows = [r for r in rep_rows if r.get("stage") == "repair_clean_room"]
            children_info: list[tuple[str, bool]] = []
            for raw_c, rows_c in ((raw_surgical, surg_rows), (raw_clean, clean_rows)):
                c_src = extract_code_block(raw_c, kind)
                if js and c_src:
                    c_src = re.sub(r"^\s*export\s+(?:default\s+)?", "", c_src, flags=re.M)
                elif c_src:
                    c_src = _sanitize_cand(c_src)
                c_trunc = bool(rows_c and rows_c[0].get("finish") == "length")
                if c_src:
                    children_info.append((c_src, c_trunc))

            if children_info:
                c_evals = await asyncio.gather(*(vector_timed(c_src) for c_src, _ in children_info))
                c_srcs = [c_src for c_src, _ in children_info]
                c_truncs = [c_trunc for _, c_trunc in children_info]
                c_vecs = [ev[0] for ev in c_evals]
                c_mss = [ev[2] for ev in c_evals]
                self.matrix.append(
                    dict(
                        suites=useful,
                        candidates=candidates + c_srcs,
                        vectors=[*vectors, *c_vecs],
                        elapsed_ms=[*cand_ms, *c_mss],
                        truncated=[*trunc_flags, *c_truncs],
                        rescued_suites=list(rescued_suites),
                        stdio_examples=stdio_public_ex,
                        diff_diverged=diff_diverged,
                    )
                )
                valid_children = [
                    (c_srcs[k], c_vecs[k], c_mss[k])
                    for k in range(len(c_srcs))
                    if c_vecs[k] and c_vecs[k][0] and not c_truncs[k]
                ]
                if valid_children:
                    valid_children.sort(
                        key=lambda item: (
                            sum(item[1][-n_stdio:]) if n_stdio else 0,
                            sum(item[1]),
                            _speed_tier(item[2]),
                        ),
                        reverse=True,
                    )
                    best_child, best_cv, best_cms = valid_children[0]
                    best_stdio_c = sum(best_cv[-n_stdio:]) if n_stdio else 0
                    best_stdio_b = sum(vectors[best][-n_stdio:]) if n_stdio else 0
                    if trunc_flags[best] or (best_stdio_c, sum(best_cv)) > (best_stdio_b, sum(vectors[best])):
                        fuzz_pick = await _maybe_sound_brute_fuzz(best, extra_candidates=[best_child])
                        return fuzz_pick if fuzz_pick is not None else best_child
                    if (best_stdio_c, sum(best_cv)) == (best_stdio_b, sum(vectors[best])) and best_child != candidates[best]:
                        fuzz_pick = await _maybe_sound_brute_fuzz(best, extra_candidates=[best_child])
                        if fuzz_pick is not None:
                            return fuzz_pick
                        return await self.judge(candidates[best], best_child)

        fuzz_pick = await _maybe_sound_brute_fuzz(best)
        return fuzz_pick if fuzz_pick is not None else candidates[best]

    async def patch(self, plans):
        base_code, base_kind = extract_embedded_source(self.p.prompt)
        js = base_kind == "js"
        lang = "JavaScript" if js else "Python"
        n_patch = min(8, max(4, self.lanes // 2))
        n_tests = min(6, max(3, self.lanes // 4)) if base_code else 0
        ladder = (256, 512, 1024, 1536)

        patch_jobs = [
            self.ask(
                "patch",
                "Audit the code in <problem> thoroughly and produce ALL required exact SEARCH/REPLACE blocks. "
                "Plan: " + plans[i % len(plans)]
                + "\nCheck: " + ANGLES[i % len(ANGLES)],
                4608,
                ladder[i % len(ladder)],
            )
            for i in range(n_patch)
        ]
        test_jobs = [
            self.ask(
                "blind_test",
                f"Write a concise executable {lang} behavioral test snippet (under 50 lines) APPENDED directly after the "
                "fixed module from <problem>. Test edge cases, concurrency/state invariants, and subtle bugs described "
                "by the specification. Use "
                + ("require('node:assert/strict')" if js else "top-level assert statements")
                + f". Focus: {ANGLES[(2 * i + 1) % len(ANGLES)]}. Output code only.",
                1600,
                192,
            )
            for i in range(n_tests)
        ]
        await self._progress(
            f"[ApexSwarm · Wave 2] Generating {n_patch} candidate patches + {n_tests} sandbox tests in parallel...\n"
        )
        extra_patch_jobs = []
        if self.specialist_endpoint and self.specialist_model:
            spec_p_eff = "none" if "qwen" in str(self.specialist_model).lower() else "medium"
            extra_patch_jobs.append(
                self.ask(
                    "patch",
                    "Produce clean minimal SEARCH/REPLACE blocks fixing every bug in <problem>. Check all boundary and concurrency invariants.",
                    4608,
                    0 if spec_p_eff == "none" else 512,
                    effort=spec_p_eff,
                    use_specialist=True,
                )
            )
        if self.accent_endpoint and self.accent_model:
            extra_patch_jobs.append(
                self.ask(
                    "patch",
                    "Produce clean minimal SEARCH/REPLACE blocks fixing every bug in <problem>. Double-check subtle state transitions.",
                    4608,
                    512,
                    effort="medium",
                    use_accent=True,
                )
            )
        results = await asyncio.gather(*patch_jobs, *extra_patch_jobs, *test_jobs)
        n_total_patch = n_patch + len(extra_patch_jobs)
        raw_patches = list(dict.fromkeys(x for x in results[:n_total_patch] if x and x.strip()))
        raw_suites = list(
            dict.fromkeys(extract_code_block(x, base_kind or "python") for x in results[n_total_patch:] if x)
        )
        if not raw_patches:
            raise RuntimeError("All patch responses were empty")

        if base_code and (not js or self.node):
            applied_items = []
            for ptxt in raw_patches:
                patched, ok_cnt, fail_cnt = apply_search_replace(base_code, ptxt)
                if ok_cnt > 0 and fail_cnt <= 1 and (js or is_valid_python_syntax(patched)):
                    applied_items.append((ptxt, patched, ok_cnt, fail_cnt))
            if applied_items:
                node = self.node if js else None
                sentinel = "APEX_PATCH_TEST_OK"
                end = f"console.log('{sentinel}')" if js else f"print('{sentinel}')"
                gate = asyncio.Semaphore(4)

                async def check_detail(mod_src, suite):
                    src = mod_src + "\n\n" + suite + "\n" + end
                    if not js and "from __future__ import annotations" not in mod_src:
                        src = "from __future__ import annotations\n" + src
                    async with gate:
                        proc = await asyncio.to_thread(apex_sandbox.execute, src, node=node)
                    return (proc.returncode == 0 and proc.stdout.rstrip().endswith(sentinel)), proc.stderr

                async def suite_ok(s):
                    if not s or not s.strip():
                        return False
                    if not js and not is_valid_python_syntax(s):
                        return False
                    ok_base, err_base = await check_detail(base_code, s)
                    if "SyntaxError" in err_base:
                        return False
                    # Keep suites that either catch a bug in base_code OR verify non-regression!
                    return True

                s_flags = await asyncio.gather(*(suite_ok(s) for s in raw_suites))
                useful = [s for s, keep in zip(raw_suites, s_flags) if keep]

                async def vec(mod_src):
                    res = await asyncio.gather(*(check_detail(mod_src, s) for s in ["", *useful]))
                    return tuple(ok for ok, _ in res)

                vectors = await asyncio.gather(*(vec(mod) for _, mod, _, _ in applied_items))
                valid_vecs = [v for v in vectors if v and v[0]]
                if useful and valid_vecs:
                    # Drop broken suites that fail on 100% of patched modules AND base_code
                    base_res = await asyncio.gather(*(check_detail(base_code, s) for s in useful))
                    keep_idx = [
                        j
                        for j in range(len(useful))
                        if any(v[1 + j] for v in valid_vecs)
                    ]
                    useful = [useful[j] for j in keep_idx]
                    # Weight suites that fail on buggy base_code (bug-catchers!) 2x vs regression checks 1x!
                    bug_catcher = [not base_res[j][0] for j in keep_idx]
                    vectors = [tuple([v[0], *(v[1 + j] for j in keep_idx)]) for v in vectors]
                else:
                    bug_catcher = [False] * len(useful)

                def score(i):
                    v = vectors[i]
                    _, _, ok_cnt, fail_cnt = applied_items[i]
                    weighted = sum((2 if bc else 1) for ok, bc in zip(v[1:], bug_catcher) if ok)
                    return (v[0], weighted, sum(v[1:]), fail_cnt == 0, min(ok_cnt, 6), Counter(vectors)[v])

                ranked = sorted(range(len(applied_items)), key=score, reverse=True)
                self.matrix.append(
                    dict(
                        stage="patch_sandbox",
                        suites=useful,
                        bug_catchers=bug_catcher,
                        candidates=[p for p, _, _, _ in applied_items],
                        vectors=vectors,
                        ranking=ranked,
                    )
                )
                top_score = score(ranked[0])[:5]
                tied = [i for i in ranked if score(i)[:5] == top_score]
                if len(tied) == 1:
                    return applied_items[tied[0]][0]
                return await self.tournament([applied_items[i][0] for i in tied[:4]])

        return await self.tournament(raw_patches[:4])

    async def draft(self):
        await self._progress(f"[ApexSwarm · Wave 1] Generating orthogonal plans ({self.lanes} lanes, kind={self.p.kind})...\n")
        plans = await self.plans()
        if self.p.kind == "json":
            return await self.structured(plans)
        if self.p.kind == "patch":
            return await self.patch(plans)
        await self._progress(f"[ApexSwarm · Wave 2] Running {self.lanes} solver + blind-test lanes in parallel...\n")
        return await self.code(plans)

    async def solve(self):
        if self.lanes >= 6 and apex_component_swarm.should_use_component_swarm(self.p.prompt, self.p.kind):
            comp_swarm = apex_component_swarm.ComponentSwarm(
                endpoint=self.endpoint,
                model=self.model,
                session=self.session,
                lanes=min(self.lanes, 10),
                on_progress=self.on_progress,
                skip_monolith_fallback=True,
            )
            comp_res = await comp_swarm.solve_detailed(self.p.prompt)
            self.trace.append(
                dict(
                    stage="component_swarm",
                    decomposable=comp_res.decomposable,
                    components=comp_res.components,
                    repaired_component=comp_res.repaired_component,
                    usage=comp_res.usage,
                    wall_sec=comp_res.wall_sec,
                    finish="stop",
                )
            )
            if comp_res.decomposable and comp_res.code.strip() and ("NotImplementedError" not in comp_res.code or "NotImplementedError" in self.p.prompt):
                self.matrix.append(dict(stage="component_swarm", stats=comp_res.wave_stats))
                _comp_out = comp_res.code
                if self.v4_enabled and self.p.kind in ("py", "python"):
                    _comp_out, _ = apex_v4_arena.sanitize_python_candidate(_comp_out, self.p.prompt)
                return _comp_out
        draft = await self.draft()
        await self._progress("[ApexSwarm · Wave 3] Running execution-grounded contract review...\n")
        reviewed_out = await apex_review.review(self, draft)
        if self.v4_enabled and self.p.kind in ("py", "python") and reviewed_out:
            reviewed_out, _ = apex_v4_arena.sanitize_python_candidate(reviewed_out, self.p.prompt)
        return reviewed_out


async def solve_prompt(args, prompt):
    contracts = {
        "json": "Return only a JSON object as specified.",
        "python": "Return only self-contained Python 3 code using the standard library.",
        "js": "Return only self-contained JavaScript for Node.js.",
        "patch": "Return exact SEARCH/REPLACE blocks using <<<<<<< SEARCH, =======, and >>>>>>> REPLACE.",
    }
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=900)
    ) as session:
        swarm = Swarm(
            session,
            args.endpoint,
            args.model,
            Problem(contracts[args.format], prompt),
            args.lanes,
        )
        answer = await swarm.solve()
        if args.trace:
            args.trace.write_text(
                json.dumps(dict(trace=swarm.trace, matrix=swarm.matrix), indent=2)
            )
        if not answer.strip():
            raise RuntimeError("Swarm produced an empty answer")
        print(answer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "file", nargs="?", type=Path, help="Problem specification (defaults to stdin)"
    )
    parser.add_argument(
        "--format", choices=("json", "python", "js", "patch"), default="json"
    )
    parser.add_argument("--model", default="inkling-apex-0325")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18936")
    parser.add_argument(
        "--lanes", type=int, default=20, choices=range(4, 65), metavar="4..64"
    )
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    prompt = args.file.read_text() if args.file else sys.stdin.read()
    if not prompt.strip():
        parser.error("Provide a nonempty problem specification")
    asyncio.run(solve_prompt(args, prompt))
