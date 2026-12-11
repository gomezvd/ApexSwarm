"""Exclusive Metal VRAM swap coordinator for <= 48 GB Apple Silicon Macs.

On 48 GB unified-memory Macs running desktop macOS, keeping two large engines
resident simultaneously (e.g. Inkling-2-Mini NVFP4 ~22 GiB + Qwen3.8-27B ~17 GiB)
triggers macOS critical memory pressure, Splash `Memory: growth paused` stalls,
and swap thrashing.

Splash 1.7.3+ exposes `POST /v1/memory/release`, which drops resident weights to
< 0.5 GiB in ~50 ms while keeping the HTTP server healthy and ready to reload on
the next request (~6-8 s). When `APEX_EXCLUSIVE_SWAP=1`, this coordinator enforces
strict role-level mutual exclusion across the proxy and Swarm orchestrator:
  - Multiple concurrent requests for the SAME role (e.g. 4L Inkling burst) run
    in parallel with zero overhead.
  - Before any request for the OTHER role runs, in-flight requests of the active
    role drain cleanly and `POST {peer_base_url}/v1/memory/release` frees Metal
    memory before the incoming role loads.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
import time
from typing import Any, AsyncIterator
import weakref

import aiohttp


def is_exclusive_swap_enabled() -> bool:
    return os.environ.get("APEX_EXCLUSIVE_SWAP", "").strip().lower() in ("1", "true", "yes", "on")


class MetalSwapCoordinator:
    """Loop-safe Reader-Writer style role coordinator backed by Splash `/v1/memory/release`."""

    def __init__(self) -> None:
        self._active_role: str | None = None
        self._in_flight: int = 0
        self._switching: bool = False
        self._swaps: int = 0
        self._release_ms_total: float = 0.0
        self._last_release_status: int | None = None
        self._cond_by_loop: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Condition] = (
            weakref.WeakKeyDictionary()
        )

    def _get_cond(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        cond = self._cond_by_loop.get(loop)
        if cond is None:
            cond = asyncio.Condition()
            self._cond_by_loop[loop] = cond
        return cond

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": is_exclusive_swap_enabled(),
            "active_role": self._active_role,
            "in_flight": self._in_flight,
            "switching": self._switching,
            "swaps": self._swaps,
            "release_ms_total": round(self._release_ms_total, 1),
            "last_release_status": self._last_release_status,
        }

    def reset_state(self, active_role: str | None = "primary") -> None:
        self._active_role = active_role
        self._in_flight = 0
        self._switching = False
        self._swaps = 0
        self._release_ms_total = 0.0
        self._last_release_status = None

    async def _release_peer(self, session: aiohttp.ClientSession, peer_base_url: str | None) -> None:
        base = str(peer_base_url or "").strip().rstrip("/")
        if not base:
            return
        t0 = time.perf_counter()
        try:
            timeout = aiohttp.ClientTimeout(total=15)
            async with session.post(f"{base}/v1/memory/release", json={}, timeout=timeout) as resp:
                self._last_release_status = int(resp.status)
                await resp.read()
            # Strata Control 0.1.78+ (Windows/Linux/Mac) exposes POST /v1/unload instead of Splash /v1/memory/release
            if self._last_release_status in (404, 405):
                async with session.post(f"{base}/v1/unload", json={}, timeout=timeout) as resp2:
                    self._last_release_status = int(resp2.status)
                    await resp2.read()
        except Exception:
            self._last_release_status = -1
        finally:
            self._release_ms_total += (time.perf_counter() - t0) * 1000.0

    @asynccontextmanager
    async def lease(
        self,
        role: str,
        session: aiohttp.ClientSession,
        *,
        peer_base_url: str | None = None,
        enabled: bool | None = None,
    ) -> AsyncIterator[None]:
        active = is_exclusive_swap_enabled() if enabled is None else bool(enabled)
        if not active or not peer_base_url:
            yield
            return

        cond = self._get_cond()
        acquired = False
        try:
            async with cond:
                while True:
                    if not self._switching and (self._active_role is None or self._active_role == role):
                        if self._active_role is None:
                            self._active_role = role
                        self._in_flight += 1
                        acquired = True
                        break
                    if not self._switching and self._active_role != role:
                        # Claim the exclusive switch; wait for active role's wave to drain.
                        self._switching = True
                        try:
                            while self._in_flight > 0:
                                await cond.wait()
                            await self._release_peer(session, peer_base_url)
                            self._active_role = role
                            self._swaps += 1
                            self._in_flight = 1
                            acquired = True
                        finally:
                            self._switching = False
                            cond.notify_all()
                        break
                    await cond.wait()
            yield
        finally:
            if acquired:
                async with cond:
                    self._in_flight = max(0, self._in_flight - 1)
                    if self._in_flight == 0:
                        cond.notify_all()


_GLOBAL_COORDINATOR = MetalSwapCoordinator()


def get_metal_swap_coordinator() -> MetalSwapCoordinator:
    return _GLOBAL_COORDINATOR
