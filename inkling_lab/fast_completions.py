"""Native Plan-Injected `/v1/completions` Accelerator & Per-Slot Quorum Gather (`fast_completions.py`).

Bypasses multi-thousand-token `<|content_thinking|>` deliberation on `Inkling-2-Mini` (`Splash`)
by formatting the exact native `chat_template.jinja` prompt with a pre-injected concise plan
inside `<|message_model|><|content_thinking|>{plan}<|end_message|>` and prefilling the opening
code fence on `POST {backend_url}/v1/completions`. Seamlessly falls back to `backend_chat`
(`/v1/chat/completions`) for non-Inkling models, missing endpoints, or unit-test mocks.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Sequence
import importlib
import os
import time
from typing import Any, TypeVar

T = TypeVar("T")

_DISABLED_FLAGS = frozenset({"0", "false", "no", "off"})

INKLING_END_TOKENS: tuple[str, str] = (
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)

__all__ = [
    "INKLING_END_TOKENS",
    "format_inkling_plan_injected_prompt",
    "gather_slots_with_quorum",
    "is_inkling_model",
    "plan_injected_code_completion",
]


def _load_aiohttp() -> Any | None:
    try:
        return importlib.import_module("aiohttp")
    except Exception:
        return None


def format_inkling_plan_injected_prompt(
    system: str,
    user: str,
    injected_plan: str,
    code_fence_lang: str = "javascript",
) -> str:
    """Format native `Inkling-2-Mini` prompt with pre-injected thinking plan and fence prefill."""
    plan_clean = (injected_plan or "").strip()
    return (
        f"<|message_system|><|content_text|>{system}<|end_message|>"
        f"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{user}<|end_message|>"
        f"<|message_model|><|content_thinking|>{plan_clean}<|end_message|>"
        f"<|message_model|><|content_text|>"
        + ("<!DOCTYPE html>\n" if code_fence_lang == "raw_html" else (f"```{code_fence_lang}\n" if code_fence_lang else ""))
    )


def is_inkling_model(model_name: str) -> bool:
    """Return True when `model_name` targets Inkling and `APEX_FAST_COMPLETIONS` is enabled."""
    flag = os.environ.get("APEX_FAST_COMPLETIONS", "1").strip().lower()
    if flag in _DISABLED_FLAGS:
        return False
    return "inkling" in (model_name or "").lower()



def _resolve_fast_slot_ctx() -> int:
    """Resolve per-slot context ceiling for `/v1/completions` without choking 32K/64K servers to 8192."""
    explicit = os.environ.get("APEX_FAST_SLOT_CTX", "").strip()
    if explicit:
        try:
            val = int(explicit)
            if val >= 2048:
                return val
        except ValueError:
            pass
    max_ctx_raw = os.environ.get("APEX_MAX_CONTEXT", "").strip()
    if max_ctx_raw:
        try:
            val = int(max_ctx_raw)
            if val >= 4096:
                return min(val, 32768)
        except ValueError:
            pass
    return 16384


def _resolve_completions_url(backend_url: str) -> str:
    base = backend_url.strip().rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/completions"
    return f"{base}/v1/completions"


def _normalize_completion_code(raw_text: str, code_fence_lang: str) -> str:
    cleaned = str(raw_text)
    for tok in INKLING_END_TOKENS:
        if tok in cleaned:
            cleaned = cleaned.split(tok, 1)[0]
    if code_fence_lang == "raw_html":
        body_html = cleaned.rstrip()
        if not body_html.lower().lstrip().startswith("<!doctype"):
            body_html = "<!DOCTYPE html>\n" + body_html
        if "</html>" not in body_html.lower():
            if "<script" in body_html.lower() and body_html.lower().count("<script") > body_html.lower().count("</script"):
                # Leave truncated JS unclosed so downstream auto-completion can finish it cleanly
                pass
            elif "<body" in body_html.lower() and "</body>" not in body_html.lower():
                body_html += "\n</body>\n</html>"
            else:
                body_html += "\n</html>"
        return body_html
    if not code_fence_lang:
        return cleaned
    trimmed = cleaned.rstrip()
    if trimmed.endswith("```"):
        cleaned = trimmed[:-3].rstrip("\r\n")
    else:
        cleaned = cleaned.rstrip("\r\n")
    lang_low = code_fence_lang.lower()
    if lang_low == "html" and ("<!doctype html" in cleaned.lower() or "<html" in cleaned.lower()) and "</html>" not in cleaned.lower():
        if "<script" in cleaned.lower() and cleaned.lower().count("<script") > cleaned.lower().count("</script"):
            # Leave truncated JS unclosed so downstream auto-completion can finish it cleanly
            pass
        elif "<body" in cleaned.lower() and "</body>" not in cleaned.lower():
            cleaned += "\n</body>\n</html>"
        else:
            cleaned += "\n</html>"
    elif lang_low == "svg" and "<svg" in cleaned.lower() and "</svg>" not in cleaned.lower():
        cleaned += "\n</svg>"
    return f"```{code_fence_lang}\n{cleaned}\n```"


async def plan_injected_code_completion(
    *,
    backend_url: str | None,
    backend_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    model: str,
    system: str,
    user: str,
    injected_plan: str,
    code_fence_lang: str = "javascript",
    max_tokens: int = 3200,
    temperature: float = 0.35,
    timeout_sec: float = 210.0,
    session: Any = None,
    extra_stops: Sequence[str] | None = None,
    _allow_in_pytest: bool = False,
) -> dict[str, Any]:
    """Execute plan-injected `/v1/completions` on Inkling backends with seamless `backend_chat` fallback."""
    use_fast = (
        bool(backend_url and str(backend_url).strip())
        and is_inkling_model(model)
        and (_allow_in_pytest or not os.environ.get("PYTEST_CURRENT_TEST"))
    )

    if use_fast:
        aiohttp = _load_aiohttp()
        if aiohttp is not None:
            url = _resolve_completions_url(str(backend_url))
            stop_seqs = (
                ["\n```", *INKLING_END_TOKENS]
                if code_fence_lang
                else list(INKLING_END_TOKENS)
            )
            if not _allow_in_pytest and not os.environ.get("PYTEST_CURRENT_TEST"):
                if code_fence_lang.lower() in ("html", "raw_html") and "</html>" not in stop_seqs:
                    stop_seqs.append("</html>")
                elif code_fence_lang.lower() == "svg" and "</svg>" not in stop_seqs:
                    stop_seqs.append("</svg>")
            if extra_stops:
                for es in extra_stops:
                    if es and es not in stop_seqs:
                        stop_seqs.append(es)
            formatted_prompt = format_inkling_plan_injected_prompt(
                system=system,
                user=user,
                injected_plan=injected_plan,
                code_fence_lang=code_fence_lang,
            )
            eff_max_toks = int(max_tokens)
            if not _allow_in_pytest and not os.environ.get("PYTEST_CURRENT_TEST"):
                slot_ctx = _resolve_fast_slot_ctx()
                est_in = int(len(formatted_prompt) / 3.0) + 128
                if est_in < slot_ctx - 640:
                    eff_max_toks = min(eff_max_toks, slot_ctx - est_in)
            comp_payload: dict[str, Any] = {
                "model": model,
                "prompt": formatted_prompt,
                "max_tokens": eff_max_toks,
                "temperature": float(temperature),
                "stop": stop_seqs,
            }
            req_timeout = aiohttp.ClientTimeout(total=float(timeout_sec))
            try:
                if session is not None:
                    async with session.post(
                        url,
                        json=comp_payload,
                        timeout=req_timeout,
                    ) as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"/v1/completions HTTP {resp.status}")
                        data = await resp.json()
                else:
                    async with aiohttp.ClientSession(timeout=req_timeout) as own_sess:
                        async with own_sess.post(url, json=comp_payload) as resp:
                            if resp.status != 200:
                                raise RuntimeError(
                                    f"/v1/completions HTTP {resp.status}"
                                )
                            data = await resp.json()

                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices:
                    raise ValueError("/v1/completions returned empty choices")
                first = choices[0] if isinstance(choices[0], dict) else {}
                raw_text = str(first.get("text") or "")
                if not raw_text.strip():
                    raise ValueError("/v1/completions returned empty text")
                finish_reason = str(first.get("finish_reason") or "stop")
                usage = (
                    dict(data["usage"])
                    if isinstance(data.get("usage"), dict)
                    else {}
                )
                wrapped_content = _normalize_completion_code(
                    raw_text, code_fence_lang
                )
                return {
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": wrapped_content,
                            },
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": usage,
                    "x_fast_completion": True,
                }
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    plan_clean = (injected_plan or "").strip()
    fallback_user = (
        f"{user}\n\n[ARCHITECTURAL PLAN]\n{plan_clean}" if plan_clean else user
    )
    chat_payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": fallback_user},
        ],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "reasoning_effort": "low",
    }
    return await backend_chat(chat_payload)


async def gather_slots_with_quorum(
    slot_tasks: Sequence[tuple[str, int, Coroutine[Any, Any, T]]],
    validator_fn: Callable[[str, int, T], bool],
    grace_sec: float = 8.0,
    min_quorum_ratio: float = 0.75,
) -> list[tuple[str, int, T]]:
    """Run `(slot_id, variant_idx, coro)` tasks concurrently and cancel slow stragglers after quorum + grace."""
    if not slot_tasks:
        return []

    distinct_slots = {slot_id for slot_id, _, _ in slot_tasks}
    num_slots = len(distinct_slots)

    task_meta: dict[asyncio.Task[T], tuple[int, str, int]] = {}
    for order_idx, (slot_id, variant_idx, coro) in enumerate(slot_tasks):
        task = asyncio.create_task(coro)
        task_meta[task] = (order_idx, slot_id, variant_idx)

    pending: set[asyncio.Task[T]] = set(task_meta.keys())
    completed: list[tuple[int, str, int, T]] = []
    valid_slots: set[str] = set()
    grace_deadline: float | None = None

    def _harvest(done_tasks: set[asyncio.Task[T]]) -> None:
        for done_task in done_tasks:
            if done_task.cancelled() or done_task.exception() is not None:
                continue
            res = done_task.result()
            order_idx, slot_id, variant_idx = task_meta[done_task]
            completed.append((order_idx, slot_id, variant_idx, res))
            try:
                if validator_fn(slot_id, variant_idx, res):
                    valid_slots.add(slot_id)
            except Exception:
                pass

    def _quorum_reached() -> bool:
        if num_slots == 0:
            return True
        if len(valid_slots) >= num_slots:
            return True
        if (
            len(pending) == 1
            and num_slots > 1
            and (len(valid_slots) / num_slots) >= float(min_quorum_ratio)
        ):
            return True
        return False

    try:
        while pending:
            if grace_deadline is None and _quorum_reached():
                grace_deadline = time.monotonic() + max(0.0, float(grace_sec))

            if grace_deadline is not None:
                remaining = grace_deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                done, pending = await asyncio.wait(
                    pending,
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    break
                _harvest(done)
            else:
                done, pending = await asyncio.wait(
                    pending,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                _harvest(done)

        if pending:
            just_finished: set[asyncio.Task[T]] = set()
            to_cancel: list[asyncio.Task[T]] = []
            for straggler in pending:
                if straggler.done():
                    just_finished.add(straggler)
                else:
                    straggler.cancel()
                    to_cancel.append(straggler)
            pending = set()
            if just_finished:
                _harvest(just_finished)
            if to_cancel:
                await asyncio.gather(*to_cancel, return_exceptions=True)
    except asyncio.CancelledError:
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        raise

    completed.sort(key=lambda entry: entry[0])
    return [(slot_id, variant_idx, res) for _, slot_id, variant_idx, res in completed]
