"""20-64 Lane Continuous Batching Engine with Zero-Copy Shared Prefix KV & Auto Single-Lane DSpark Speculation.

Key capabilities:
1. Pooled quantized KV across all 48 visits (Global: tiered/k4v4/k8v4 Hadamard; Sliding: k8v4/k4v4 Hadamard)
2. Zero-copy Shared Prefix KV (automatic Longest Common Prefix detection for multi-agent swarms -> up to 64x less prefix RAM & TTFT!)
3. Heterogeneous per-lane context lengths in ONE Metal dispatch (`relative_decode_attention_qkv_batched`)
4. Seamless hybrid dispatch:
   - Single active request -> Full-speed lossless DSpark Top-128 speculation (~80-103 tok/s)
   - 2..64 concurrent requests -> True continuous batching (466-800+ aggregate tok/s on M5 Max 128GB)
   - Automatic live promotion from single-lane DSpark -> pooled multi-lane if new requests arrive mid-stream!
"""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from dataclasses import dataclass, field
import queue
import threading
import time
from typing import Any, Sequence

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList

from .dflash2 import BatchedDFlash2Pool, DFlash2Drafter
from .dspark import BatchedDSparkPool, DSparkDrafter
from .kv_cache import HadamardQuantKVCache, PooledQuantKVCache, QuantRotatingKVCache
from .layers import SlidingDecoderLayer
from .model import Model
from .spec_decode import (
    DEFAULT_TAPS,
    GenStats,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_END_SAMPLING,
    TOK_MESSAGE_MODEL,
    _sample_token,
    generate_stream,
)


class PooledConvCache:
    """Pooled 4-tap ShortConvolution state for up to `max_slots` concurrent lanes."""

    lengths = None

    def __init__(self, max_slots: int, kv_dim: int = 1024, hidden_dim: int = 2304):
        self.max_slots = max_slots
        self.dims = (kv_dim, kv_dim, hidden_dim, hidden_dim)
        self.pools: list[mx.array | None] = [None, None, None, None]
        self.active_slots: list[int] = []
        self._step_cache: list[mx.array | None] = [None, None, None, None]

    def _ensure_pools(self, dtype=mx.bfloat16):
        if self.pools[0] is not None:
            return
        for i, d in enumerate(self.dims):
            self.pools[i] = mx.zeros((self.max_slots, 3, d), dtype=dtype)

    def load_slot_from_single(self, slot: int, single_conv: ArraysCache):
        dtype = single_conv[0].dtype if single_conv[0] is not None else mx.bfloat16
        self._ensure_pools(dtype)
        for i in range(4):
            if single_conv[i] is not None:
                self.pools[i][slot] = single_conv[i][0]

    def load_slots_from_batch(self, slots: list[int], batch_conv: ArraysCache):
        dtype = batch_conv[0].dtype if batch_conv[0] is not None else mx.bfloat16
        self._ensure_pools(dtype)
        M = len(slots)
        s_idx = mx.array(slots, dtype=mx.int32)
        for i in range(4):
            if batch_conv[i] is not None:
                self.pools[i][s_idx] = batch_conv[i][:M]

    def load_slots_from_prefix(self, slots: list[int], conv_tuple: tuple[mx.array, ...]):
        if not slots:
            return
        dtype = conv_tuple[0].dtype if conv_tuple[0] is not None else mx.bfloat16
        self._ensure_pools(dtype)
        M = len(slots)
        is_contig = slots == list(range(M))
        s_idx = None if is_contig else mx.array(slots, dtype=mx.int32)
        for i in range(4):
            if conv_tuple[i] is not None:
                src = mx.broadcast_to(conv_tuple[i], (M, conv_tuple[i].shape[1], conv_tuple[i].shape[2]))
                if is_contig:
                    self.pools[i][:M] = src
                else:
                    self.pools[i][s_idx] = src

    def prepare_step(self, active_slots: list[int]):
        self.active_slots = active_slots
        self._ensure_pools()
        B = len(active_slots)
        self._is_contig = active_slots == list(range(B))
        if self._is_contig:
            self._step_cache = [p[:B] for p in self.pools]
        else:
            idx = mx.array(active_slots, dtype=mx.int32)
            self._step_cache = [mx.take(p, idx, axis=0) for p in self.pools]

    @property
    def cache(self) -> list[mx.array | None]:
        return self._step_cache

    def make_mask(self, L: int) -> None:
        return None

    def __getitem__(self, i: int) -> mx.array | None:
        return self._step_cache[i]

    def __setitem__(self, i: int, val: mx.array):
        self._step_cache[i] = val
        if getattr(self, "_is_contig", False):
            self.pools[i][: len(self.active_slots)] = val
        else:
            idx = mx.array(self.active_slots, dtype=mx.int32)
            self.pools[i][idx] = val

    def advance(self, n: int):
        pass

    def rollback_from_windows(
        self,
        active_slots: list[int],
        wins: tuple[Any, ...],
        n_accepts: list[int],
    ):
        """Vectorized per-lane bit-exact ShortConv rollback when lane i accepts n_accepts[i] of L tokens."""
        B = len(active_slots)
        t_idx = mx.array(n_accepts, dtype=mx.int32)[:, None] + mx.arange(3, dtype=mx.int32)[None, :]  # [B, 3]
        is_contig = active_slots == list(range(B))
        s_idx = None if is_contig else mx.array(active_slots, dtype=mx.int32)
        for i in range(4):
            w = wins[i]
            if isinstance(w, tuple):
                w = mx.concatenate([w[0], w[1]], axis=1)  # [B, 3 + L, D]
            new_st = mx.take_along_axis(w, t_idx[:, :, None], axis=1)  # [B, 3, D]
            if is_contig:
                self.pools[i][:B] = new_st
            else:
                self.pools[i][s_idx] = new_st


@dataclass
class SharedPrefixEntry:
    tokens: tuple[int, ...]
    global_kvs: dict[int, HadamardQuantKVCache]
    sliding_kvs: dict[int, QuantRotatingKVCache]
    conv_states: list[tuple[mx.array, ...]]
    dspark_pk: list[mx.array] | None = None
    dspark_pv: list[mx.array] | None = None
    dspark_last_taps: mx.array | None = None
    created_at: float = field(default_factory=time.time)

    @property
    def length(self) -> int:
        return len(self.tokens)

    @property
    def nbytes(self) -> int:
        tot = sum(kv.nbytes for kv in self.global_kvs.values())
        tot += sum(kv.nbytes for kv in self.sliding_kvs.values())
        for tup in self.conv_states:
            for arr in tup:
                if arr is not None:
                    tot += arr.nbytes
        for lst in (self.dspark_pk, self.dspark_pv):
            if lst is not None:
                tot += sum(a.nbytes for a in lst if a is not None)
        if self.dspark_last_taps is not None:
            tot += self.dspark_last_taps.nbytes
        return tot


@dataclass
class BatchRequest:
    req_id: str
    prompt_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float | None
    thinking_token_budget: int | None
    loop: asyncio.AbstractEventLoop
    out_queue: asyncio.Queue  # receives ("tok", int) or ("done", finish_reason, GenStats) or ("err", str)
    cancelled: threading.Event = field(default_factory=threading.Event)
    k_schedule: tuple[int, int, int, int, int] | None = None
    moe_top_k: int | None = None
    loop_cd: Any = None
    query_text: str | None = None


@dataclass
class ActiveLane:
    slot: int
    req: BatchRequest
    next_tok: int
    stats: GenStats
    p_len: int = 0
    prefill_queue: list[int] = field(default_factory=list)
    prefill_done: bool = True
    dspark_ready: bool = False
    t_submit: float = field(default_factory=time.perf_counter)
    in_thinking: bool = False
    thinking_closed: bool = False
    pending_inject: list[int] = field(default_factory=list)
    t_dec0: float = field(default_factory=time.perf_counter)

    def track_thinking(self, tid: int):
        if tid == TOK_CONTENT_THINKING:
            self.in_thinking = True
        elif self.in_thinking and tid == TOK_END_MESSAGE:
            self.in_thinking = False
            self.thinking_closed = True
        elif self.in_thinking:
            self.stats.thinking_tokens += 1




class ContinuousBatchEngine:
    """Dedicated single-MLX-thread continuous batching engine supporting 1..64 concurrent lanes."""

    def __init__(
        self,
        model: Model,
        tok: Any,
        dspark: DSparkDrafter | None = None,
        *,
        max_lanes: int = 64,
        kv_mode: str = "tiered",
        sliding_kv_mode: str = "k8v4",
        k_schedule: tuple[int, int, int, int, int] | None = None,
        bank_extrap_alpha: float = 0.0,
        enable_prefix_cache: bool = True,
        max_prefix_entries: int = 8,
        max_prefix_bytes: int = 2 * 1024**3,
        soft_boundary_grace: int = 0,
        use_suffix: bool = False,
        photon_drafter: Any | None = None,
        photon_adaptive_k: bool = False,
        phrase_drafter: Any | None = None,
        drafter_kind: str = "auto",
        use_splice: bool = False,
        ipc_nvme_dir: str | None = None,
        ipc_encryption_key: bytes | str | None = None,
        ipc_model_sig: str = "inkling-2-mini",
    ):
        self.model = model
        self.tok = tok
        self.dspark = dspark
        self.photon_drafter = photon_drafter
        self.photon_adaptive_k = bool(photon_adaptive_k)
        self.phrase_drafter = phrase_drafter
        self.drafter_kind = str(drafter_kind or "auto")
        self.use_splice = bool(
            use_splice
            or self.drafter_kind == "splice"
            or os.environ.get("APEX_SPLICE_DRAFT", "").strip().lower() in ("1", "true", "yes", "on")
        )
        self.max_lanes = max_lanes
        self.kv_mode = kv_mode
        self.sliding_kv_mode = sliding_kv_mode if sliding_kv_mode != "bf16" else "k8v4"
        self.single_sliding_kv_mode = sliding_kv_mode
        self.k_schedule = k_schedule
        self.bank_extrap_alpha = bank_extrap_alpha
        self.enable_prefix_cache = enable_prefix_cache
        self.max_prefix_entries = max(1, int(max_prefix_entries))
        self.max_prefix_bytes = max(64 * 1024**2, int(max_prefix_bytes))
        self.soft_boundary_grace = soft_boundary_grace
        self.use_suffix = use_suffix
        self.eos_ids = {model.args.eos_token_id, TOK_END_SAMPLING}
        self.soft_boundary_token_ids: set[int] | None = (
            {
                tid
                for tid in range(model.args.text.unpadded_vocab_size)
                if (s := tok.decode([tid])) and (s.endswith("\n") or s.endswith(".") or s.endswith(".\n"))
            }
            if soft_boundary_grace > 0
            else None
        )

        # Pooled 48-visit caches & BatchedDSparkPool (allocated inside the MLX worker thread!)
        self.pooled_cache: list[CacheList] = []
        self.dspark_pool: BatchedDSparkPool | None = None
        self.free_slots: list[int] = list(range(max_lanes))
        self.active_lanes: list[ActiveLane] = []

        # Multi-entry LRU Radix Prefix Cache (zero-copy active root + incremental delta extensions!)
        self.prefix_cache: OrderedDict[tuple[int, ...], SharedPrefixEntry] = OrderedDict()
        self.active_prefix: SharedPrefixEntry | None = None

        # Live telemetry counters (lock-free atomic-style snapshots for 4Hz /v1/metrics)
        self._t_last_step: float = time.perf_counter()
        self.aggregate_tps_ema: float = 0.0
        self.dflash2_tok_per_step_ema: float = 0.0
        self.step_ms_ema: float = 0.0
        self.total_tokens_emitted: int = 0
        # ConvexHierarchicalKVCache + Auto Byte-Engram telemetry
        self.convex_total_requests: int = 0
        self.convex_total_promotions: int = 0
        self.convex_last_promoted_blocks: list[int] = []
        self.convex_last_global_kv_mb: float = 0.0
        self.convex_last_compression_vs_bf16: float = 1.0
        self.convex_last_agg_tps: float = 0.0
        # Vía 8: 3-Tier Content-Addressed IPC-PHOTON Radix Cache (VRAM Tier-0 + NVMe k8v4 + Fork-on-Query)
        self.ipc_radix: Any | None = None
        if self.kv_mode in ("convex", "tiered_convex") and self.enable_prefix_cache:
            import os as _os
            from .ipc_photon import IPCPhotonRadixCache

            _nvme = ipc_nvme_dir if ipc_nvme_dir is not None else (_os.environ.get("APEX_IPC_PHOTON_DIR", "").strip() or None)
            self.ipc_radix = IPCPhotonRadixCache(
                nvme_dir=_nvme,
                max_ram_entries=self.max_prefix_entries,
                encryption_key=ipc_encryption_key,
                model_sig=ipc_model_sig,
            )
        self.prefix_hits: int = 0
        self.prefix_misses: int = 0
        self.prefix_tree_extensions: int = 0
        self.prefix_delta_tokens_saved: int = 0
        self.idle_shrink_events: int = 0
        self.peak_memory_gb: float = 0.0
        self.weights_memory_gb: float = round(mx.get_active_memory() / 1e9, 2)

        self._ingress: queue.Queue[BatchRequest | None] = queue.Queue()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._worker = threading.Thread(target=self._run_loop, name="inkling-mlx-worker", daemon=True)
        self._worker.start()
        self._ready.wait()

    def _make_pooled_cache(self, max_slots: int) -> list[CacheList]:
        args = self.model.args.text
        visits = self.model.language_model.layer_visits_for(args.num_passes)
        core = args.loop_core
        core_len = len(core)
        s_kb = 8 if self.sliding_kv_mode == "k8v4" else 4
        s_rk = self.sliding_kv_mode == "k4v4"

        caches: list[CacheList] = []
        for v_idx, layer in enumerate(visits):
            if isinstance(layer, SlidingDecoderLayer):
                kv = PooledQuantKVCache(
                    max_slots,
                    k_bits=s_kb,
                    v_bits=4,
                    rotate_k=s_rk,
                    rotate_v=True,
                    window=args.sliding_window_size,
                    hkv=args.swa_num_key_value_heads,
                    head_dim=args.swa_head_dim,
                )
                conv = PooledConvCache(max_slots, kv_dim=args.swa_num_key_value_heads * args.swa_head_dim, hidden_dim=args.hidden_size)
            else:
                in_early = core.start <= v_idx < core.start + (args.num_passes - 1) * core_len
                if self.kv_mode == "k4v4" or (self.kv_mode == "tiered" and in_early):
                    kb, vb, rk, rv = 4, 4, True, True
                elif self.kv_mode == "q8":
                    kb, vb, rk, rv = 8, 8, False, False
                else:
                    kb, vb, rk, rv = 8, 4, False, True
                kv = PooledQuantKVCache(
                    max_slots,
                    k_bits=kb,
                    v_bits=vb,
                    rotate_k=rk,
                    rotate_v=rv,
                    window=0,
                    hkv=args.num_key_value_heads,
                    head_dim=args.head_dim,
                )
                conv = PooledConvCache(max_slots, kv_dim=args.num_key_value_heads * args.head_dim, hidden_dim=args.hidden_size)
            caches.append(CacheList(kv, conv))
        return caches

    def submit(self, req: BatchRequest):
        self._ingress.put(req)

    def shutdown(self):
        self._stop.set()
        self._ingress.put(None)

    def _emit(self, req: BatchRequest, item: tuple):
        req.loop.call_soon_threadsafe(req.out_queue.put_nowait, item)

    def _activate_prefix(self, entry: SharedPrefixEntry | None) -> None:
        """Attach `entry` as the zero-copy read-only shared prefix for the pooled global KV caches."""
        if self.active_lanes:
            return
        self.active_prefix = entry
        if entry is not None and entry.tokens in self.prefix_cache:
            self.prefix_cache.move_to_end(entry.tokens)
        for v_idx, pair in enumerate(self.pooled_cache):
            if entry is not None and v_idx in entry.global_kvs:
                pair[0].set_shared_prefix(entry.global_kvs[v_idx])
            else:
                pair[0].set_shared_prefix(None)

    def _find_longest_cached_prefix(
        self,
        tokens: list[int] | tuple[int, ...],
        *,
        strict: bool = False,
    ) -> SharedPrefixEntry | None:
        """Find the deepest cached ancestor in the LRU prefix tree matching `tokens`."""
        n = len(tokens)
        best: SharedPrefixEntry | None = None
        for entry in self.prefix_cache.values():
            el = entry.length
            if (el < n if strict else el <= n) and (best is None or el > best.length):
                if tuple(tokens[:el]) == entry.tokens:
                    best = entry
        return best

    def _put_prefix_entry(self, entry: SharedPrefixEntry) -> None:
        """Insert a prefix node into the bounded LRU cache without ever evicting the active prefix."""
        key = entry.tokens
        self.prefix_cache[key] = entry
        self.prefix_cache.move_to_end(key)
        active_key = self.active_prefix.tokens if self.active_prefix is not None else None
        evicted = False
        while len(self.prefix_cache) > 1 and (
            len(self.prefix_cache) > self.max_prefix_entries
            or sum(e.nbytes for e in self.prefix_cache.values()) > self.max_prefix_bytes
        ):
            victim = next((k for k in self.prefix_cache if k != key and k != active_key), None)
            if victim is None:
                break
            del self.prefix_cache[victim]
            evicted = True
        if evicted:
            mx.clear_cache()

    def _prefill_prefix(
        self,
        prefix_tokens: list[int],
        *,
        parent: SharedPrefixEntry | None = None,
    ) -> SharedPrefixEntry:
        """Prefill a shared prefix ONCE (or extend a cached ancestor incrementally!) into compact quantized KV."""
        key = tuple(prefix_tokens)
        if key in self.prefix_cache:
            entry = self.prefix_cache[key]
            self._activate_prefix(entry)
            return entry

        n = len(prefix_tokens)
        if parent is not None and parent.length < n and key[: parent.length] == parent.tokens:
            cache = self._clone_single_from_prefix(parent)
            start_pos = parent.length
            self.prefix_delta_tokens_saved += start_pos
            self.prefix_tree_extensions += 1
        else:
            cache = self.model.make_cache(kv_mode=self.kv_mode, sliding_kv_mode=self.sliding_kv_mode)
            start_pos = 0

        chunk = 512
        dspark_pk = dspark_pv = dspark_last = None
        tap_set = set(DEFAULT_TAPS)
        for s0 in range(start_pos, n, chunk):
            s1 = min(n, s0 + chunk)
            is_last = s1 >= n
            xc = mx.array([prefix_tokens[s0:s1]], dtype=mx.int32)
            taps_d: dict[int, mx.array] | None = {} if (is_last and self.dspark_pool is not None) else None
            self.model(
                xc,
                cache=cache,
                k_schedule=self.k_schedule,
                return_logits=False,
                tap_indices=tap_set if taps_d is not None else None,
                taps=taps_d,
            )
            if taps_d is not None:
                tail_taps = mx.stack([taps_d[t] for t in DEFAULT_TAPS], axis=2)  # [1, Lc, 4, D]
                mx.eval(cache, tail_taps)
                dspark_pk, dspark_pv, dspark_last = self.dspark_pool.encode_prefix_tail(tail_taps, s0)
            else:
                mx.eval(cache)

        global_kvs: dict[int, HadamardQuantKVCache] = {}
        sliding_kvs: dict[int, QuantRotatingKVCache] = {}
        conv_states: list[tuple[mx.array, ...]] = []
        for v_idx, pair in enumerate(cache):
            kv_c, conv_c = pair[0], pair[1]
            if isinstance(kv_c, QuantRotatingKVCache):
                sliding_kvs[v_idx] = kv_c
            else:
                global_kvs[v_idx] = kv_c
            conv_states.append(tuple(conv_c[i] for i in range(4)))

        entry = SharedPrefixEntry(
            tokens=key,
            global_kvs=global_kvs,
            sliding_kvs=sliding_kvs,
            conv_states=conv_states,
            dspark_pk=dspark_pk,
            dspark_pv=dspark_pv,
            dspark_last_taps=dspark_last,
        )
        self._put_prefix_entry(entry)
        self._activate_prefix(entry)
        mx.clear_cache()
        return entry

    def _clone_single_from_prefix(self, entry: SharedPrefixEntry) -> list[CacheList]:
        """Build a single-lane cache seeded from `entry` so only the divergent suffix is prefilled."""
        cache = self.model.make_cache(kv_mode=self.kv_mode, sliding_kv_mode=self.sliding_kv_mode)
        for v_idx, pair in enumerate(cache):
            kv_c, conv_c = pair[0], pair[1]
            if v_idx in entry.sliding_kvs:
                src = entry.sliding_kvs[v_idx]
                kv_c.offset = src.offset
                kv_c.k_data = mx.array(src.k_data)
                kv_c.k_scales = mx.array(src.k_scales)
                kv_c.v_data = mx.array(src.v_data)
                kv_c.v_scales = mx.array(src.v_scales)
            elif v_idx in entry.global_kvs:
                # For suffix prefill on global layers, clone compact prefix view (we'll only copy suffix into pool!)
                src = entry.global_kvs[v_idx]
                kv_c.offset = src.offset
                kv_c.k_data = mx.array(src.k_data)
                kv_c.k_scales = mx.array(src.k_scales)
                kv_c.v_data = mx.array(src.v_data)
                kv_c.v_scales = mx.array(src.v_scales)
            for j in range(4):
                conv_c[j] = entry.conv_states[v_idx][j]
        return cache

    def _admit_request(self, req: BatchRequest) -> ActiveLane | None:
        if not self.free_slots:
            return None
        slot = self.free_slots.pop(0)
        t0 = time.perf_counter()
        stats = GenStats(prompt_tokens=len(req.prompt_ids))

        # Check read-only Shared Prefix Cache hit (active zero-copy first, then any cached tree ancestor)!
        p_len = 0
        if (
            self.enable_prefix_cache
            and self.active_prefix is not None
            and len(req.prompt_ids) > self.active_prefix.length
            and tuple(req.prompt_ids[: self.active_prefix.length]) == self.active_prefix.tokens
        ):
            p_len = self.active_prefix.length
            single_cache = self._clone_single_from_prefix(self.active_prefix)
            suffix_ids = req.prompt_ids[p_len:]
            self.prefix_hits += 1
        elif self.enable_prefix_cache and (
            cached_anc := self._find_longest_cached_prefix(req.prompt_ids, strict=True)
        ) is not None:
            # Ancestor differs from active_prefix -> still skip prefill compute, load full KV into private slot (p_len=0)
            single_cache = self._clone_single_from_prefix(cached_anc)
            suffix_ids = req.prompt_ids[cached_anc.length :]
            self.prefix_hits += 1
            self.prefix_delta_tokens_saved += cached_anc.length
        else:
            single_cache = self.model.make_cache(kv_mode=self.kv_mode, sliding_kv_mode=self.sliding_kv_mode)
            suffix_ids = req.prompt_ids
            self.prefix_misses += 1

        # Prefill ONLY suffix_ids (skipping lm_head on all intermediate chunks!)
        n_suf = len(suffix_ids)
        chunk = 512
        last_lg = None
        for s0 in range(0, n_suf, chunk):
            s1 = min(n_suf, s0 + chunk)
            is_last = s1 >= n_suf
            xc = mx.array([suffix_ids[s0:s1]], dtype=mx.int32)
            lg = self.model(
                xc,
                cache=single_cache,
                k_schedule=self.k_schedule,
                return_logits=is_last,
                last_token_only=is_last,
            )
            if is_last:
                last_lg = lg[:, -1, :]
                mx.eval(last_lg, single_cache)
            else:
                mx.eval(single_cache)

        first_tok = _sample_token(last_lg[0], req.temperature, req.top_p)
        stats.ttft_ms = (time.perf_counter() - t0) * 1000.0
        stats.generated_tokens = 1

        # Load private suffix (global) & compact ring (sliding) + conv states into pool slot!
        for v_idx, pair in enumerate(self.pooled_cache):
            pair[0].load_slot_from_single(slot, single_cache[v_idx][0], p_len=p_len)
            pair[1].load_slot_from_single(slot, single_cache[v_idx][1])
        mx.eval([p[0].k_pool for p in self.pooled_cache if p[0].k_pool is not None])
        del single_cache

        lane = ActiveLane(slot=slot, req=req, next_tok=first_tok, stats=stats, p_len=p_len)
        lane.track_thinking(first_tok)
        hit_eos = first_tok in self.eos_ids
        if not hit_eos:
            self._emit(req, ("tok", first_tok))
        if hit_eos or req.max_tokens <= 1:
            lane.stats.decode_sec = 0.0
            self._emit(req, ("done", "stop" if hit_eos else "length", lane.stats))
            self.free_slots.append(slot)
            return None
        return lane

    def _effective_k_schedule(self, reqs: list[BatchRequest] | None = None) -> tuple[int, int, int, int, int] | None:
        """Use a reduced MoE k_schedule ONLY when EVERY active lane in the batch requests it (never degrade deep lanes!)."""
        if reqs is None:
            reqs = [lane.req for lane in self.active_lanes]
        if not reqs:
            return self.k_schedule
        ks_list = [
            r.k_schedule if r.k_schedule is not None else ((r.moe_top_k,) * 5 if r.moe_top_k is not None else None)
            for r in reqs
        ]
        if any(ks is None for ks in ks_list):
            return self.k_schedule
        return tuple(max(ks[j] for ks in ks_list) for j in range(5))  # type: ignore[return-value]

    def _run_single_dspark(self, req: BatchRequest):
        """Fast path when only 1 request is active: runs full lossless DSpark/DFlash2 speculative decoding."""
        stats = GenStats()
        hit_eos = False
        try:
            for tid in generate_stream(
                self.model,
                req.prompt_ids,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                kv_mode=self.kv_mode,
                sliding_kv_mode=self.single_sliding_kv_mode,
                dspark=self.dspark,
                photon_drafter=self.photon_drafter,
                phrase_drafter=self.phrase_drafter,
                drafter_kind=(
                    "splice"
                    if self.drafter_kind == "splice"
                    else (
                        "phrase"
                        if (self.drafter_kind == "phrase" or (self.phrase_drafter is not None and self.dspark is None and self.photon_drafter is None))
                        else ("photon" if self.photon_drafter is not None else "auto")
                    )
                ),
                photon_adaptive_k=self.photon_adaptive_k,
                use_suffix=self.use_suffix,
                use_splice=self.use_splice,
                adaptive_draft=True,
                max_draft=8 if self.photon_drafter is not None else 7,
                bank_extrap_alpha=self.bank_extrap_alpha,
                k_schedule=req.k_schedule if req.k_schedule is not None else self.k_schedule,
                moe_top_k=req.moe_top_k,
                loop_cd=req.loop_cd,
                tok_decoder=self.tok,
                thinking_token_budget=req.thinking_token_budget,
                soft_boundary_token_ids=self.soft_boundary_token_ids,
                soft_boundary_grace=self.soft_boundary_grace,
                stats=stats,
            ):
                if req.cancelled.is_set():
                    self._emit(req, ("done", "cancelled", stats))
                    return
                if tid in self.eos_ids:
                    hit_eos = True
                    break
                self._emit(req, ("tok", tid))
            self._emit(req, ("done", "stop" if hit_eos else "length", stats))
        except Exception as exc:
            self._emit(req, ("err", f"{type(exc).__name__}: {exc}"))

    def _run_convex_batch(self, pending: list[BatchRequest], t_batch0: float):
        """Run 1..N concurrent requests with ConvexHierarchicalKVCache + automatic Byte-Engram promotion.

        - Shared-prefix burst (N >= 2, len(LCP) >= 256): prefills shared prefix ONCE (B=1), runs
          automatic `promote_convex_blocks_for_query()` over the union of active turn queries,
          broadcasts the compact convex cache to B=N, prefills the short suffixes, and executes
          true batched B=N MLX decode!
        - Single request (N == 1) or unique-prompt fallback: prefills document body, auto-promotes
          Byte-Engram cold blocks matching `req.query_text` (or suffix tail), prefills suffix, and
          streams tokens cleanly.
        """
        import os
        from .convex_kv import (
            ConvexHierarchicalKVCache,
            broadcast_inkling_cache,
            promote_convex_blocks_for_query,
        )

        if not pending:
            return
        n_reqs = len(pending)
        kva_mode = os.environ.get("APEX_KVA_PREFILL", "").strip().lower()
        use_kva = kva_mode in ("1", "true", "coda_slide_skip")

        def _extract_query(req: BatchRequest) -> str:
            if req.query_text and req.query_text.strip():
                return req.query_text.strip()
            tail_ids = req.prompt_ids[-160:] if len(req.prompt_ids) > 160 else req.prompt_ids
            return self.tok.decode(tail_ids).strip()

        def _global_kv_bytes(caches: list[CacheList]) -> int:
            tot = 0
            for cl in caches:
                kv = cl.caches[0]
                if isinstance(kv, ConvexHierarchicalKVCache):
                    tot += kv.active_nbytes
                elif hasattr(kv, "nbytes") and not hasattr(kv, "max_size"):
                    tot += int(kv.nbytes)
            return tot

        # Check if all N >= 2 requests share a substantial common prefix (typical ApexSwarm burst!)
        lcp = self._longest_common_prefix([r.prompt_ids for r in pending]) if n_reqs >= 2 else []
        use_shared_batched = (
            n_reqs >= 2
            and len(lcp) >= 256
            and len({len(r.prompt_ids) for r in pending}) == 1
        )
        # Also support slightly varying suffix lengths when LCP >= 256 by left-stepping equal prefix + shortest suffix
        if n_reqs >= 2 and len(lcp) >= 256 and not use_shared_batched:
            # Group by identical prompt length so batched decode has exact aligned positions
            by_len: dict[int, list[BatchRequest]] = {}
            for r in pending:
                by_len.setdefault(len(r.prompt_ids), []).append(r)
            if len(by_len) > 1:
                for grp in by_len.values():
                    self._run_convex_batch(grp, t_batch0)
                return
            use_shared_batched = True

        if not use_shared_batched and n_reqs > 1:
            for r in pending:
                self._run_convex_batch([r], t_batch0)
            return

        # Execute either N=1 or aligned shared-prefix B=N batch (with IPC-PHOTON 3-Tier Fork-on-Query)!
        from .ipc_photon import snap_left_aligned_prefix_len

        stats_list = [GenStats(prompt_tokens=len(r.prompt_ids)) for r in pending]
        try:
            prompt_len = len(pending[0].prompt_ids)
            combined_q = " ".join(dict.fromkeys(_extract_query(r) for r in pending if _extract_query(r)))

            # --- FAST PATH: IPC-PHOTON Tier-0 RAM or Tier-2 NVMe Restart Hit -> Copy-on-Write Fork-on-Query! ---
            hit_entry = None
            matched_len = 0
            if self.ipc_radix is not None and prompt_len > 256:
                cand_entry, cand_len, _hit_kind = self.ipc_radix.lookup_longest_prefix(
                    pending[0].prompt_ids, tokenizer=self.tok, min_match_tokens=256
                )
                if cand_entry is not None and cand_len < prompt_len:
                    if n_reqs == 1 or cand_len <= len(lcp):
                        hit_entry = cand_entry
                        matched_len = cand_len

            if hit_entry is not None:
                self.prefix_hits += 1
                self.prefix_delta_tokens_saved += matched_len * n_reqs
                caches_b, promoted, _fork_info = self.ipc_radix.fork_for_query(
                    hit_entry,
                    combined_q,
                    batch_size=n_reqs,
                    top_k=4 if n_reqs > 1 else 3,
                    halo_blocks=1,
                )
                if promoted:
                    self.convex_total_promotions += 1
                    self.convex_last_promoted_blocks = list(promoted)

                suf_mat = [r.prompt_ids[matched_len:] for r in pending]
                x_suf = mx.array(suf_mat, dtype=mx.int32)
                logits = None
                for s0 in range(0, x_suf.shape[1], 512):
                    logits = self.model(x_suf[:, s0 : min(x_suf.shape[1], s0 + 512)], cache=caches_b)
                    mx.eval(logits)
            else:
                if self.ipc_radix is not None and prompt_len > 256:
                    self.prefix_misses += 1
                caches_b1 = self.model.make_cache(
                    kv_mode=self.kv_mode, sliding_kv_mode=self.single_sliding_kv_mode
                )

                if n_reqs == 1:
                    req0 = pending[0]
                    q_text = _extract_query(req0)
                    if self.ipc_radix is not None and prompt_len > 768:
                        trail_w = min(256, max(96, prompt_len // 32))
                        doc_end = snap_left_aligned_prefix_len(
                            prompt_len, block_size=32, trailing_window=trail_w, min_cache_tokens=256
                        )
                    else:
                        q_tail = min(256, max(64, prompt_len // 8)) if prompt_len > 768 else prompt_len
                        doc_end = max(0, prompt_len - q_tail)

                    if doc_end > 0:
                        if use_kva and doc_end >= 4096:
                            self.model.prefill_kva(
                                req0.prompt_ids[:doc_end],
                                caches_b1,
                                mode="coda_slide_skip",
                                chunk_size=512,
                                exact_suffix=512,
                                min_prompt=4096,
                            )
                        else:
                            x_doc = mx.array([req0.prompt_ids[:doc_end]], dtype=mx.int32)
                            for s0 in range(0, doc_end, 512):
                                lg = self.model(x_doc[:, s0 : min(doc_end, s0 + 512)], cache=caches_b1)
                                mx.eval(lg)
                        # Commit CLEAN UNPROMOTED Tier-0 + NVMe k8v4 BEFORE per-query promotion!
                        if self.ipc_radix is not None and doc_end >= 256:
                            self.ipc_radix.commit_prefix(
                                req0.prompt_ids[:doc_end], caches_b1, tokenizer=self.tok
                            )
                        promoted = promote_convex_blocks_for_query(
                            caches_b1, req0.prompt_ids[:doc_end], self.tok, q_text, top_k=3, halo_blocks=1
                        )
                        if promoted:
                            self.convex_total_promotions += 1
                            self.convex_last_promoted_blocks = list(promoted)
                    else:
                        promoted = []

                    x_suf = mx.array([req0.prompt_ids[doc_end:]], dtype=mx.int32)
                    logits = None
                    for s0 in range(0, x_suf.shape[1], 512):
                        logits = self.model(x_suf[:, s0 : min(x_suf.shape[1], s0 + 512)], cache=caches_b1)
                        mx.eval(logits)
                    caches_b = caches_b1
                else:
                    # Shared-prefix B=1 prefill ONCE + commit clean Tier-0/NVMe + promote + broadcast to B=N!
                    prefix_len = min(len(lcp), max(0, prompt_len - 1))
                    shared_prefix = lcp[:prefix_len]
                    if use_kva and prefix_len >= 4096:
                        self.model.prefill_kva(
                            shared_prefix,
                            caches_b1,
                            mode="coda_slide_skip",
                            chunk_size=512,
                            exact_suffix=512,
                            min_prompt=4096,
                        )
                    else:
                        x_pre = mx.array([shared_prefix], dtype=mx.int32)
                        for s0 in range(0, prefix_len, 512):
                            lg = self.model(x_pre[:, s0 : min(prefix_len, s0 + 512)], cache=caches_b1)
                            mx.eval(lg)

                    if self.ipc_radix is not None and prefix_len >= 256:
                        self.ipc_radix.commit_prefix(shared_prefix, caches_b1, tokenizer=self.tok)

                    promoted = promote_convex_blocks_for_query(
                        caches_b1, shared_prefix, self.tok, combined_q, top_k=4, halo_blocks=1
                    )
                    if promoted:
                        self.convex_total_promotions += 1
                        self.convex_last_promoted_blocks = list(promoted)

                    caches_b = broadcast_inkling_cache(caches_b1, n_reqs, copy_backing=False)
                    del caches_b1

                    # Batched suffix prefill across all N lanes (all have identical suffix length > 0!)
                    suf_mat = [r.prompt_ids[prefix_len:] for r in pending]
                    x_suf = mx.array(suf_mat, dtype=mx.int32)
                    logits = None
                    for s0 in range(0, x_suf.shape[1], 512):
                        logits = self.model(x_suf[:, s0 : min(x_suf.shape[1], s0 + 512)], cache=caches_b)
                        mx.eval(logits)

            # Record ConvexKV memory telemetry
            glob_mb = _global_kv_bytes(caches_b) / 1e6
            bf16_glob_bytes = sum(
                int(kv._batch) * int(kv._h_kv) * int(kv.offset) * int(kv._head_dim) * 4
                for cl in caches_b
                if isinstance((kv := cl.caches[0]), ConvexHierarchicalKVCache) and kv._batch > 0
            )
            bf16_glob_mb = bf16_glob_bytes / 1e6
            self.convex_total_requests += n_reqs
            self.convex_last_global_kv_mb = glob_mb
            self.convex_last_compression_vs_bf16 = bf16_glob_mb / max(glob_mb, 1e-6)

            # First token emission + TTFT
            t_first = time.perf_counter()
            ttft_ms = (t_first - t_batch0) * 1000.0
            active = [True] * n_reqs
            done_reason: list[str | None] = [None] * n_reqs
            next_ids: list[int] = [0] * n_reqs
            for bi, req in enumerate(pending):
                st = stats_list[bi]
                st.ttft_ms = ttft_ms
                tid = _sample_token(logits[bi, -1, :], req.temperature, req.top_p)
                next_ids[bi] = tid
                if req.cancelled.is_set():
                    active[bi] = False
                    done_reason[bi] = "cancelled"
                elif tid in self.eos_ids:
                    active[bi] = False
                    done_reason[bi] = "stop"
                else:
                    st.generated_tokens = 1
                    self.total_tokens_emitted += 1
                    self._emit(req, ("tok", tid))
                    if req.max_tokens <= 1:
                        active[bi] = False
                        done_reason[bi] = "length"

            # True batched B=N decode loop until all lanes finish!
            t_dec0 = time.perf_counter()
            max_steps = max(r.max_tokens for r in pending) - 1
            tot_dec_toks = 0
            for _ in range(max_steps):
                if not any(active):
                    break
                x_step = mx.array([[tid] for tid in next_ids], dtype=mx.int32)
                t_s0 = time.perf_counter()
                lg_step = self.model(x_step, cache=caches_b)
                mx.eval(lg_step)
                step_sec = time.perf_counter() - t_s0

                step_emitted = 0
                for bi, req in enumerate(pending):
                    if not active[bi]:
                        continue
                    if req.cancelled.is_set():
                        active[bi] = False
                        done_reason[bi] = "cancelled"
                        continue
                    tid = _sample_token(lg_step[bi, -1, :], req.temperature, req.top_p)
                    next_ids[bi] = tid
                    if tid in self.eos_ids:
                        active[bi] = False
                        done_reason[bi] = "stop"
                    else:
                        stats_list[bi].generated_tokens += 1
                        step_emitted += 1
                        tot_dec_toks += 1
                        self.total_tokens_emitted += 1
                        self._emit(req, ("tok", tid))
                        if stats_list[bi].generated_tokens >= req.max_tokens:
                            active[bi] = False
                            done_reason[bi] = "length"
                if step_emitted > 0:
                    self.record_step_telemetry(step_emitted, sum(active) or step_emitted, step_sec)

            dec_sec = max(1e-6, time.perf_counter() - t_dec0)
            self.convex_last_agg_tps = tot_dec_toks / dec_sec
            for bi, req in enumerate(pending):
                stats_list[bi].decode_sec = dec_sec
                self._emit(req, ("done", done_reason[bi] or "length", stats_list[bi]))
            del caches_b
            mx.clear_cache()
        except Exception as exc:
            for req in pending:
                self._emit(req, ("err", f"{type(exc).__name__}: {exc}"))

    @staticmethod
    def _longest_common_prefix(seqs: list[list[int]]) -> list[int]:
        if len(seqs) < 2:
            return []
        min_len = min(len(s) for s in seqs)
        lo, hi = 0, min_len
        first = seqs[0]
        while lo < hi:
            mid = (lo + hi + 1) // 2
            pref = first[:mid]
            if all(s[:mid] == pref for s in seqs[1:]):
                lo = mid
            else:
                hi = mid - 1
        # Keep at least 1 token in the divergent suffix so every lane computes its own first logit
        return first[: max(0, min(lo, min_len - 1))]

    @staticmethod
    def _snap_prefix_boundary(lcp: list[int]) -> list[int]:
        """Snap a shared prefix to the last `<|end_message|>` boundary within the trailing 64 tokens
        so subsequent waves sharing the same system/history prompt hit 100% cache even if their
        user prompts start with a different tag (e.g. Wave 1 `[w20c]` vs Wave 2 `[w20w]`)."""
        n = len(lcp)
        search_lo = max(128, n - 64)
        for pos in range(n - 1, search_lo - 1, -1):
            if lcp[pos] == TOK_END_MESSAGE:
                # Include `<|end_message|>` (and `<|message_user|>` if right after it)
                cut = pos + 1
                if cut < n and lcp[cut] == 200000:  # <|message_user|>
                    cut += 1
                return lcp[:cut]
        return lcp

    @classmethod
    def _dominant_common_prefix(cls, seqs: list[list[int]], min_len: int = 128) -> list[int]:
        """Find the longest common prefix of the dominant cluster (>=2 seqs) sharing at least `min_len` tokens.
        Prevents 1 unrelated outlier request (or a clean-room lane) from collapsing shared prefix reuse."""
        if len(seqs) < 2:
            return []
        buckets: dict[tuple[int, ...], list[list[int]]] = {}
        for s in seqs:
            if len(s) > min_len:
                buckets.setdefault(tuple(s[:min_len]), []).append(s)
        best_lcp: list[int] = []
        best_score = 0
        for grp in buckets.values():
            if len(grp) < 2:
                continue
            lcp = cls._longest_common_prefix(grp)
            if len(lcp) >= min_len:
                score = len(lcp) * len(grp)
                if score > best_score:
                    best_score = score
                    best_lcp = lcp
        return best_lcp

    def _ensure_shared_prefix(self, pending: list[BatchRequest]):
        if not self.enable_prefix_cache or len(pending) < 2 or self.active_lanes:
            return
        seqs = [r.prompt_ids for r in pending]

        # Build candidate prefixes: global LCP, dominant-cluster LCP, deeper subgroup LCP, plus snapped variants
        raw_cands: list[list[int]] = []
        lcp_all = self._longest_common_prefix(seqs)
        if len(lcp_all) >= 128:
            raw_cands.append(lcp_all)
            snapped = self._snap_prefix_boundary(lcp_all)
            if snapped != lcp_all and len(snapped) >= 128:
                raw_cands.append(snapped)
            # Also check if a majority subgroup extends lcp_all further (e.g. Wave 2B blackboard/audit branch!)
            ext_anchor = len(lcp_all) + 64
            sub_buckets: dict[tuple[int, ...], list[list[int]]] = {}
            for s in seqs:
                if len(s) > ext_anchor:
                    sub_buckets.setdefault(tuple(s[len(lcp_all) : ext_anchor]), []).append(s)
            for grp in sub_buckets.values():
                if len(grp) >= 2:
                    sub_lcp = self._longest_common_prefix(grp)
                    if len(sub_lcp) >= ext_anchor:
                        raw_cands.append(sub_lcp)
        else:
            dom = self._dominant_common_prefix(seqs, min_len=128)
            if len(dom) >= 128:
                raw_cands.append(dom)
                snapped = self._snap_prefix_boundary(dom)
                if snapped != dom and len(snapped) >= 128:
                    raw_cands.append(snapped)

        # Also evaluate already-cached prefix tree entries that match >=2 pending requests
        for entry in self.prefix_cache.values():
            if sum(1 for s in seqs if len(s) > entry.length and tuple(s[: entry.length]) == entry.tokens) >= 2:
                raw_cands.append(list(entry.tokens))

        if not raw_cands:
            return

        # Deduplicate and pick the prefix maximizing saved tokens = prefix_len * matching_requests
        # (prefer exact cached hits on ties, and slightly prefer snapped root when uncached diff <= 64 toks)
        uniq_cands: dict[tuple[int, ...], list[int]] = {}
        for c in raw_cands:
            if len(c) >= 128:
                uniq_cands.setdefault(tuple(c), c)

        best_key: tuple[int, ...] | None = None
        best_rank: tuple[int, int, int] = (-1, -1, -1)
        for key, c in uniq_cands.items():
            clen = len(key)
            hits = sum(1 for s in seqs if len(s) > clen and tuple(s[:clen]) == key)
            if hits < 2:
                continue
            is_cached = 1 if key in self.prefix_cache else 0
            # Avoid churning a cached prefix for a tiny (<64 tok) extension of the same batch
            saved = clen * hits
            # Prefer snapped boundary over raw unsnapped LCP when both match identical count within 64 tokens
            is_snapped = 1 if (c == self._snap_prefix_boundary(c)) else 0
            rank = (saved + (64 * hits if is_snapped else 0), is_cached, clen)
            if rank > best_rank:
                best_rank = rank
                best_key = key

        if best_key is None:
            return
        if best_key in self.prefix_cache:
            entry = self.prefix_cache[best_key]
            if self.active_prefix is not entry:
                self._activate_prefix(entry)
            else:
                self.prefix_cache.move_to_end(best_key)
            return

        parent = self._find_longest_cached_prefix(best_key, strict=True)
        # Skip building a tiny uncached extension (<64 toks over an existing parent matching the same requests)
        if parent is not None and (len(best_key) - parent.length) < 64:
            self._activate_prefix(parent)
            return
        self._prefill_prefix(list(best_key), parent=parent)

    def _drain_pending(self, first_item: BatchRequest | None = None) -> list[BatchRequest]:
        batch: list[BatchRequest] = []
        if first_item is not None:
            batch.append(first_item)
        while len(batch) < len(self.free_slots):
            try:
                nxt = self._ingress.get_nowait()
                if nxt is None:
                    self._stop.set()
                    break
                batch.append(nxt)
            except queue.Empty:
                break
        return batch

    def _admit_batch(self, pending: list[BatchRequest], t_batch0: float):
        """Admit a batch of pending requests.
        Requests hitting active_prefix with a short suffix (<= 128 toks) are bulk-seeded directly
        into the pool (ZERO global KV copy!) and prefill their suffixes IN PARALLEL via batched steps!
        Requests without a prefix hit or with long unique suffixes (> 128 toks) use chunked L=512 prefill.
        """
        fast_reqs: list[BatchRequest] = []
        long_reqs: list[BatchRequest] = []
        ap = self.active_prefix if self.enable_prefix_cache else None
        for r in pending:
            if (
                ap is not None
                and len(r.prompt_ids) > ap.length
                and (len(r.prompt_ids) - ap.length) <= 128
                and tuple(r.prompt_ids[: ap.length]) == ap.tokens
            ):
                fast_reqs.append(r)
            else:
                long_reqs.append(r)

        if fast_reqs and ap is not None:
            slots: list[int] = []
            admitted: list[BatchRequest] = []
            for r in fast_reqs:
                if not self.free_slots:
                    break
                slots.append(self.free_slots.pop(0))
                admitted.append(r)
            if slots:
                self.prefix_hits += len(admitted)
                p_len = ap.length
                for v_idx, pair in enumerate(self.pooled_cache):
                    src_kv = ap.sliding_kvs.get(v_idx) if pair[0].window > 0 else ap.global_kvs.get(v_idx)
                    pair[0].load_slots_from_prefix(slots, src_kv, p_len=p_len)
                    pair[1].load_slots_from_prefix(slots, ap.conv_states[v_idx])
                mx.eval(
                    [p[0].k_pool for p in self.pooled_cache if p[0].k_pool is not None]
                    + [p[0].v_pool for p in self.pooled_cache if p[0].v_pool is not None]
                )
                ds_ok = (
                    self.dspark_pool is not None
                    and ap.dspark_pk is not None
                    and ap.dspark_pv is not None
                    and ap.dspark_last_taps is not None
                )
                if ds_ok:
                    self.dspark_pool.seed_slots_from_prefix(
                        slots, ap.dspark_pk, ap.dspark_pv, p_len, ap.dspark_last_taps
                    )
                for slot, r in zip(slots, admitted):
                    self.active_lanes.append(
                        ActiveLane(
                            slot=slot,
                            req=r,
                            next_tok=0,
                            stats=GenStats(prompt_tokens=len(r.prompt_ids)),
                            p_len=p_len,
                            prefill_queue=list(r.prompt_ids[p_len:]),
                            prefill_done=False,
                            dspark_ready=ds_ok,
                            t_submit=t_batch0,
                        )
                    )

        if len(long_reqs) >= 2:
            # Batched unique prefill in mini-batches of B_pf=4 (4x fewer 16GB weight loads!)
            self._admit_unique_batched(long_reqs, t_batch0)
        else:
            newly_admitted_long: list[ActiveLane] = []
            for r in long_reqs:
                try:
                    lane = self._admit_request(r)
                    if lane is not None:
                        newly_admitted_long.append(lane)
                except Exception as exc:
                    self._emit(r, ("err", f"{type(exc).__name__}: {exc}"))
            if newly_admitted_long:
                t_now = time.perf_counter()
                for lane in newly_admitted_long:
                    lane.t_dec0 = t_now
                self.active_lanes.extend(newly_admitted_long)

    def _admit_unique_batched(self, reqs: list[BatchRequest], t_batch0: float, b_pf: int = 4):
        """Prefill unique (non-shared-prefix) prompts in mini-batches of b_pf=4 to amortize weight bandwidth 4x!"""
        tap_set = set(DEFAULT_TAPS)
        for i0 in range(0, len(reqs), b_pf):
            grp = reqs[i0 : i0 + b_pf]
            slots: list[int] = []
            admitted: list[BatchRequest] = []
            for r in grp:
                if not self.free_slots:
                    break
                slots.append(self.free_slots.pop(0))
                admitted.append(r)
            if not slots:
                break
            M = len(slots)
            min_len = min(len(r.prompt_ids) for r in admitted) - 1
            if min_len < 16:
                for slot, r in zip(slots, admitted):
                    self.free_slots.insert(0, slot)
                    lane = self._admit_request(r)
                    if lane is not None:
                        self.active_lanes.append(lane)
                continue

            try:
                batch_cache = self.model.make_cache(kv_mode=self.kv_mode, sliding_kv_mode=self.sliding_kv_mode)
                chunk = 512
                tail_taps = None
                tail_start = 0
                for s0 in range(0, min_len, chunk):
                    s1 = min(min_len, s0 + chunk)
                    is_last = s1 >= min_len
                    xc = mx.array([r.prompt_ids[s0:s1] for r in admitted], dtype=mx.int32)
                    taps_d: dict[int, mx.array] | None = {} if (is_last and self.dspark_pool is not None) else None
                    self.model(
                        xc,
                        cache=batch_cache,
                        k_schedule=self.k_schedule,
                        return_logits=False,
                        tap_indices=tap_set if taps_d is not None else None,
                        taps=taps_d,
                    )
                    if taps_d is not None:
                        tail_taps = mx.stack([taps_d[t] for t in DEFAULT_TAPS], axis=2)  # [M, Lc, 4, D]
                        tail_start = s0
                        mx.eval(batch_cache, tail_taps)
                    else:
                        mx.eval(batch_cache)

                for v_idx, pair in enumerate(self.pooled_cache):
                    pair[0].load_slots_from_batch(slots, batch_cache[v_idx][0])
                    pair[1].load_slots_from_batch(slots, batch_cache[v_idx][1])
                mx.eval(
                    [p[0].k_pool for p in self.pooled_cache if p[0].k_pool is not None]
                    + [p[0].v_pool for p in self.pooled_cache if p[0].v_pool is not None]
                )
                del batch_cache

                ds_ok = False
                if tail_taps is not None and self.dspark_pool is not None:
                    for b_i, slot in enumerate(slots):
                        self.dspark_pool.add_ctx_single_slot(slot, tail_taps[b_i : b_i + 1], min_len)
                    ds_ok = True
                del tail_taps
                mx.clear_cache()

                for slot, r in zip(slots, admitted):
                    self.active_lanes.append(
                        ActiveLane(
                            slot=slot,
                            req=r,
                            next_tok=0,
                            stats=GenStats(prompt_tokens=len(r.prompt_ids)),
                            p_len=0,
                            prefill_queue=list(r.prompt_ids[min_len:]),
                            prefill_done=False,
                            dspark_ready=ds_ok,
                            t_submit=t_batch0,
                        )
                    )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                for slot, r in zip(slots, admitted):
                    self._emit(r, ("err", err_msg))
                    self.free_slots.append(slot)
                self.free_slots.sort()

    def _step_batched_dspark(self):
        """Run ONE lossless Batched DSpark Speculative Decode step across B = 2..20 lanes!
        Combined with Experts pad64 NAX fast-path, L=5 (B<=12) and L=4 (13<=B<=20) maximize tok/s
        while minimizing draft + attention bandwidth and avoiding any slow tail as lanes finish!
        """
        t_ds_step0 = time.perf_counter()
        B = len(self.active_lanes)
        if isinstance(self.dspark_pool, BatchedDFlash2Pool):
            # Sweet spot for DFlash2 parallel diffusion (avoids over-verifying low-prob tail positions)
            L_target = 6 if B <= 6 else (5 if B <= 14 else 4)
        else:
            L_target = 5 if B <= 12 else 4
        n_draft = L_target - 1
        active_slots = [lane.slot for lane in self.active_lanes]
        anchors = [lane.next_tok for lane in self.active_lanes]
        eff_k = self._effective_k_schedule()

        draft_mat = self.dspark_pool.draft_batched(active_slots, anchors, self.model, n_draft=n_draft)
        step_mat = [[anchors[i]] + draft_mat[i] for i in range(B)]  # [B, L_target]

        for pair in self.pooled_cache:
            pair[0].prepare_step(active_slots)
            pair[1].prepare_step(active_slots)

        taps_d: dict[int, mx.array] = {}
        cw_list: list = []
        x_in = mx.array(step_mat, dtype=mx.int32)  # [B, L_target]
        logits = self.model(
            x_in,
            cache=self.pooled_cache,
            bank_extrap_alpha=self.bank_extrap_alpha,
            k_schedule=eff_k,
            tap_indices=set(DEFAULT_TAPS),
            taps=taps_d,
            record_conv_windows=cw_list,
        )  # [B, L_target, V]
        greedy_mat = mx.argmax(logits, axis=-1)  # [B, L_target]
        taps_4 = mx.stack([taps_d[t] for t in DEFAULT_TAPS], axis=2)  # [B, L_target, 4, D]
        # Async-pipeline taps_4 while CPU consumes greedy_mat!
        mx.async_eval(taps_4)
        mx.eval(greedy_mat)
        pred_rows = greedy_mat.tolist()

        n_accs: list[int] = []
        n_rejs: list[int] = []
        emitted_per_lane: list[list[int]] = []
        budget_cut_flags: list[bool] = []
        for i, lane in enumerate(self.active_lanes):
            preds = pred_rows[i]
            drafts = draft_mat[i]
            accepted: list[int] = []
            cut_here = False
            for k in range(n_draft):
                p_tok = preds[k]
                accepted.append(p_tok)
                if (
                    lane.req.thinking_token_budget is not None
                    and lane.in_thinking
                    and not lane.thinking_closed
                    and (lane.stats.thinking_tokens + len(accepted)) >= lane.req.thinking_token_budget
                ):
                    cut_here = True
                    break
                if p_tok != drafts[k]:
                    break
            else:
                # All n_draft tokens matched -> claim bonus token preds[n_draft]!
                accepted.append(preds[n_draft])
            n_acc = len(accepted)
            n_accs.append(n_acc)
            n_rejs.append(L_target - n_acc)
            emitted_per_lane.append(accepted)
            budget_cut_flags.append(cut_here)

        # O(1) zero-copy KV rollback + vectorized ShortConv rollback for any lane with n_rej > 0!
        any_rej = any(nr > 0 for nr in n_rejs)
        for v_idx, pair in enumerate(self.pooled_cache):
            pair[0].rollback_slots(active_slots, n_rejs)
            if any_rej:
                pair[1].rollback_from_windows(active_slots, cw_list[v_idx], n_accs)

        # Update BatchedDSparkPool/BatchedDFlash2Pool context + kick async GPU commit while Python emits tokens!
        self.dspark_pool.add_ctx_batched(active_slots, taps_4, n_accs)
        if isinstance(self.dspark_pool, BatchedDFlash2Pool):
            mx.async_eval(self.dspark_pool.ctx_k, self.dspark_pool.ctx_v)

        still_active: list[ActiveLane] = []
        for i, lane in enumerate(self.active_lanes):
            accepted = emitted_per_lane[i]
            lane.stats.verify_steps += 1
            hit_eos = False
            hit_len = False
            last_tid = lane.next_tok
            for tid in accepted:
                lane.stats.generated_tokens += 1
                lane.track_thinking(tid)
                last_tid = tid
                if tid in self.eos_ids:
                    hit_eos = True
                    break
                self._emit(lane.req, ("tok", tid))
                if lane.stats.generated_tokens >= lane.req.max_tokens:
                    hit_len = True
                    break
            lane.next_tok = last_tid
            if budget_cut_flags[i] and not hit_eos and not hit_len:
                lane.in_thinking = False
                lane.thinking_closed = True
                lane.stats.budget_cut = True
                lane.pending_inject = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT]

            if hit_eos or hit_len:
                lane.stats.decode_sec = time.perf_counter() - lane.t_dec0
                self._emit(lane.req, ("done", "stop" if hit_eos else "length", lane.stats))
                self.free_slots.append(lane.slot)
            else:
                still_active.append(lane)
        if len(still_active) < len(self.active_lanes):
            self.free_slots.sort()
        self.active_lanes = still_active
        self.record_step_telemetry(
            sum(n_accs), B, time.perf_counter() - t_ds_step0, mean_tok_per_step=(sum(n_accs) / max(1, B))
        )

    def _prune_cancelled_lanes(self):
        """Immediately evict any lane whose HTTP client disconnected / was cancelled by Quorum Early-Close."""
        if not self.active_lanes:
            return
        kept: list[ActiveLane] = []
        evicted = False
        for lane in self.active_lanes:
            if lane.req.cancelled.is_set():
                lane.stats.decode_sec = time.perf_counter() - lane.t_dec0
                self._emit(lane.req, ("done", "cancelled", lane.stats))
                self.free_slots.append(lane.slot)
                evicted = True
            else:
                kept.append(lane)
        if evicted:
            self.free_slots.sort()
            self.active_lanes = kept

    def _cleanup_idle_pools(self, max_keep_cap: int = 1024):
        """Shrink oversized global KV pools when no lanes are active to prevent post-28K RAM retention."""
        shrunk = False
        for pair in self.pooled_cache:
            if pair[0].shrink_if_idle(max_keep_cap=max_keep_cap):
                shrunk = True
        if shrunk:
            self.idle_shrink_events += 1
            mx.clear_cache()

    def record_step_telemetry(self, n_tokens: int, n_lanes: int, step_sec: float, mean_tok_per_step: float | None = None):
        if step_sec <= 0.0 or n_tokens <= 0:
            return
        inst_tps = n_tokens / step_sec
        self.aggregate_tps_ema = inst_tps if self.aggregate_tps_ema <= 0 else (0.75 * self.aggregate_tps_ema + 0.25 * inst_tps)
        step_ms = step_sec * 1000.0
        self.step_ms_ema = step_ms if self.step_ms_ema <= 0 else (0.75 * self.step_ms_ema + 0.25 * step_ms)
        if mean_tok_per_step is not None and mean_tok_per_step > 0:
            self.dflash2_tok_per_step_ema = (
                mean_tok_per_step
                if self.dflash2_tok_per_step_ema <= 0
                else (0.8 * self.dflash2_tok_per_step_ema + 0.2 * mean_tok_per_step)
            )
        self.total_tokens_emitted += n_tokens

    def metrics_snapshot(self) -> dict[str, Any]:
        """Thread-safe lightweight snapshot for /v1/metrics and ApexSwarm Control telemetry."""
        active_gb = round(mx.get_active_memory() / 1e9, 2)
        if active_gb > self.peak_memory_gb:
            self.peak_memory_gb = active_gb
        lanes_copy = list(self.active_lanes)
        lane_rows = []
        now = time.perf_counter()
        for ln in lanes_copy:
            if ln.prefill_queue:
                st = "prefill"
            elif ln.in_thinking and not ln.thinking_closed:
                st = "thinking"
            else:
                st = "decode"
            dec_s = max(0.05, now - ln.t_dec0) if ln.prefill_done else 0.05
            lane_rows.append(
                {
                    "slot": ln.slot,
                    "req_id": ln.req.req_id,
                    "state": st,
                    "tokens": ln.stats.generated_tokens,
                    "think_tokens": ln.stats.thinking_tokens,
                    "tps": round(ln.stats.generated_tokens / dec_s, 1) if ln.prefill_done else 0.0,
                    "tok_per_step": round(ln.stats.mean_tokens_per_step, 2),
                }
            )
        tot_pref = self.prefix_hits + self.prefix_misses
        drafter_label = (
            "dflash2-5L-top16"
            if isinstance(self.dspark, DFlash2Drafter)
            else (
                "dspark-3L-top128"
                if self.dspark is not None
                else (
                    "splice+phrase"
                    if (self.use_splice and self.phrase_drafter is not None)
                    else (
                        "splice-cursor"
                        if self.use_splice
                        else (
                            "phrase-tree"
                            if self.phrase_drafter is not None
                            else ("photon-draft" if self.photon_drafter is not None else "none")
                        )
                    )
                )
            )
        )
        return {
            "ts": time.time(),
            "engine": {
                "drafter": drafter_label,
                "active_lanes": len(lanes_copy),
                "max_lanes": self.max_lanes,
                "aggregate_tps": round(self.aggregate_tps_ema if lanes_copy else 0.0, 1),
                "last_aggregate_tps": round(self.aggregate_tps_ema, 1),
                "dflash2_avg_tok_per_step": round(self.dflash2_tok_per_step_ema, 2),
                "step_ms_ema": round(self.step_ms_ema, 1),
                "total_tokens_emitted": self.total_tokens_emitted,
            },
            "memory": {
                "active_gb": active_gb,
                "peak_gb": round(self.peak_memory_gb, 2),
                "weights_gb": self.weights_memory_gb,
                "pool_kv_gb": round(self.pool_memory_gb, 2),
                "prefix_cached_tokens": self.active_prefix.length if self.active_prefix else 0,
                "prefix_cache_entries": len(self.prefix_cache),
                "prefix_tree_extensions": self.prefix_tree_extensions,
                "prefix_delta_tokens_saved": self.prefix_delta_tokens_saved,
                "prefix_hit_ratio": round(self.prefix_hits / tot_pref, 3) if tot_pref > 0 else 1.0,
                "idle_shrink_events": self.idle_shrink_events,
            },
            "convex_kv": {
                "enabled": self.kv_mode in ("convex", "tiered_convex"),
                "kv_mode": self.kv_mode,
                "total_requests": self.convex_total_requests,
                "total_promotions": self.convex_total_promotions,
                "last_promoted_blocks": list(self.convex_last_promoted_blocks),
                "last_global_kv_mb": round(self.convex_last_global_kv_mb, 2),
                "last_compression_vs_bf16": round(self.convex_last_compression_vs_bf16, 2),
                "last_aggregate_tps": round(self.convex_last_agg_tps, 1),
            },
            "ipc_photon": (
                self.ipc_radix.stats()
                if self.ipc_radix is not None
                else {"enabled": False}
            ),
            "lanes": lane_rows,
        }

    def _run_loop(self):
        self.pooled_cache = [] if self.kv_mode in ("convex", "tiered_convex") else self._make_pooled_cache(self.max_lanes)
        if self.dspark is not None:
            if isinstance(self.dspark, DFlash2Drafter):
                self.dspark_pool = BatchedDFlash2Pool(self.dspark, max_slots=self.max_lanes)
            else:
                self.dspark_pool = BatchedDSparkPool(self.dspark, max_slots=self.max_lanes)
        self._ready.set()
        while not self._stop.is_set():
            if not self.active_lanes:
                self._cleanup_idle_pools()
                # Idle: block waiting for first request, then briefly coalesce concurrent swarm burst (5ms)
                first = self._ingress.get()
                if first is None:
                    break
                t_batch0 = time.perf_counter()
                time.sleep(0.005)
                pending = [r for r in self._drain_pending(first) if not r.cancelled.is_set()]
                if not pending:
                    continue

                # ConvexHierarchicalKVCache mode -> Eco-VRAM 1..16L execution with automatic Byte-Engram block promotion!
                if self.kv_mode in ("convex", "tiered_convex"):
                    self._run_convex_batch(pending, t_batch0)
                    continue

                # Single request alone -> full-speed DSpark / DFlash2 / PHOTON-Draft lossless speculative decoding!
                if len(pending) == 1 and (
                    self.dspark is not None
                    or self.photon_drafter is not None
                    or self.phrase_drafter is not None
                    or self.use_splice
                ):
                    self._run_single_dspark(pending[0])
                    continue

                # Multiple concurrent requests -> reuse or cache Shared Prefix (snapped to message boundary)!
                self._ensure_shared_prefix(pending)

                self._admit_batch(pending, t_batch0)
                continue

            # Evict any lanes cancelled by client disconnect / Quorum Early-Close before stepping GPU!
            self._prune_cancelled_lanes()

            # Admit any newly arrived requests into free slots before the next batched decode step!
            if self.free_slots and not self._ingress.empty():
                t_batch0 = time.perf_counter()
                pending = [r for r in self._drain_pending() if not r.cancelled.is_set()]
                if pending:
                    self._admit_batch(pending, t_batch0)

            if not self.active_lanes:
                continue

            B = len(self.active_lanes)

            # ---- FAST PATH A: Multi-Token Batched Suffix Prefill (up to L=8 tokens/step, return_logits=False!) ----
            min_pq = min(len(lane.prefill_queue) for lane in self.active_lanes)
            if min_pq >= 2:
                L_pf = min(8, min_pq - 1) if min_pq >= 3 else 1
                if L_pf >= 2:
                    active_slots = [lane.slot for lane in self.active_lanes]
                    step_mat = []
                    for lane in self.active_lanes:
                        step_mat.append(lane.prefill_queue[:L_pf])
                        del lane.prefill_queue[:L_pf]
                    use_ds_taps = (
                        self.dspark_pool is not None
                        and B <= 20
                        and all(lane.dspark_ready for lane in self.active_lanes)
                        and any(lane.req.temperature <= 0.0 for lane in self.active_lanes)
                    )
                    try:
                        for pair in self.pooled_cache:
                            pair[0].prepare_step(active_slots)
                            pair[1].prepare_step(active_slots)
                        taps_d = {} if use_ds_taps else None
                        x_in = mx.array(step_mat, dtype=mx.int32)
                        self.model(
                            x_in,
                            cache=self.pooled_cache,
                            bank_extrap_alpha=self.bank_extrap_alpha,
                            k_schedule=self.k_schedule,
                            return_logits=False,
                            tap_indices=set(DEFAULT_TAPS) if use_ds_taps else None,
                            taps=taps_d,
                        )
                        if use_ds_taps and taps_d is not None:
                            taps_4 = mx.stack([taps_d[t] for t in DEFAULT_TAPS], axis=2)
                            mx.eval(
                                taps_4,
                                [p[0].k_pool for p in self.pooled_cache if p[0].k_pool is not None],
                            )
                            self.dspark_pool.add_ctx_batched(active_slots, taps_4, [L_pf] * B)
                        else:
                            mx.eval(
                                [p[0].k_pool for p in self.pooled_cache if p[0].k_pool is not None]
                                + [p[0].v_pool for p in self.pooled_cache if p[0].v_pool is not None]
                            )
                    except Exception as exc:
                        import traceback
                        traceback.print_exc()
                        err_msg = f"{type(exc).__name__}: {exc}"
                        for lane in self.active_lanes:
                            self._emit(lane.req, ("err", err_msg))
                            self.free_slots.append(lane.slot)
                        self.free_slots.sort()
                        self.active_lanes = []
                    continue

            # ---- FAST PATH B: Batched DSpark Speculative Decode (2 <= B <= 20 greedy decode lanes!) ----
            if (
                self.dspark_pool is not None
                and 2 <= B <= 20
                and all(
                    (not lane.prefill_queue)
                    and (not lane.pending_inject)
                    and lane.req.temperature <= 0.0
                    and lane.dspark_ready
                    for lane in self.active_lanes
                )
            ):
                try:
                    self._step_batched_dspark()
                    if not self.active_lanes:
                        mx.clear_cache()
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    err_msg = f"{type(exc).__name__}: {exc}"
                    for lane in self.active_lanes:
                        self._emit(lane.req, ("err", err_msg))
                        self.free_slots.append(lane.slot)
                    self.free_slots.sort()
                    self.active_lanes = []
                continue

            # ---- GENERAL PATH: ONE TRUE BATCHED L=1 STEP ACROSS ALL B ACTIVE LANES (B = 1..64!) ----
            step_toks = []
            for lane in self.active_lanes:
                if lane.prefill_queue:
                    step_toks.append(lane.prefill_queue.pop(0))
                else:
                    if (
                        lane.req.thinking_token_budget is not None
                        and lane.in_thinking
                        and not lane.thinking_closed
                        and lane.stats.thinking_tokens >= lane.req.thinking_token_budget
                        and not lane.pending_inject
                    ):
                        lane.in_thinking = False
                        lane.thinking_closed = True
                        lane.stats.budget_cut = True
                        lane.pending_inject = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT]
                    step_toks.append(lane.next_tok)

            need_logits = any(not lane.prefill_queue for lane in self.active_lanes)
            use_ds_taps = (
                self.dspark_pool is not None
                and B <= 20
                and all(lane.dspark_ready for lane in self.active_lanes)
                and any(lane.req.temperature <= 0.0 for lane in self.active_lanes)
            )
            active_slots = [lane.slot for lane in self.active_lanes]
            try:
                for pair in self.pooled_cache:
                    pair[0].prepare_step(active_slots)
                    pair[1].prepare_step(active_slots)

                taps_d = {} if use_ds_taps else None
                x_in = mx.array(step_toks, dtype=mx.int32)[:, None]  # [B, 1]
                logits = self.model(
                    x_in,
                    cache=self.pooled_cache,
                    bank_extrap_alpha=self.bank_extrap_alpha,
                    k_schedule=self._effective_k_schedule(),
                    return_logits=need_logits,
                    tap_indices=set(DEFAULT_TAPS) if use_ds_taps else None,
                    taps=taps_d,
                )  # [B, 1, V] or None
                taps_4 = (
                    mx.stack([taps_d[t] for t in DEFAULT_TAPS], axis=2)
                    if (use_ds_taps and taps_d is not None)
                    else None
                )
                if need_logits:
                    greedy_ids = mx.argmax(logits[:, 0, :], axis=-1)
                    if taps_4 is not None:
                        mx.eval(greedy_ids, taps_4)
                    else:
                        mx.eval(greedy_ids)
                    greedy_list = greedy_ids.tolist()
                else:
                    if taps_4 is not None:
                        mx.eval(
                            taps_4,
                            [p[0].k_pool for p in self.pooled_cache if p[0].k_pool is not None],
                        )
                    else:
                        mx.eval(
                            [p[0].k_pool for p in self.pooled_cache if p[0].k_pool is not None]
                            + [p[0].v_pool for p in self.pooled_cache if p[0].v_pool is not None]
                        )
                    greedy_list = []
                if taps_4 is not None:
                    self.dspark_pool.add_ctx_batched(active_slots, taps_4, [1] * B)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                err_msg = f"{type(exc).__name__}: {exc}"
                for lane in self.active_lanes:
                    self._emit(lane.req, ("err", err_msg))
                    self.free_slots.append(lane.slot)
                self.free_slots.sort()
                self.active_lanes = []
                continue

            if not need_logits:
                continue

            t_step_end = time.perf_counter()
            still_active: list[ActiveLane] = []
            for i, lane in enumerate(self.active_lanes):
                if lane.prefill_queue:
                    still_active.append(lane)
                    continue

                if not lane.prefill_done:
                    lane.prefill_done = True
                    lane.stats.ttft_ms = (t_step_end - lane.t_submit) * 1000.0
                    lane.t_dec0 = t_step_end

                if lane.pending_inject:
                    tid = lane.pending_inject.pop(0)
                elif lane.req.temperature <= 0.0:
                    tid = greedy_list[i]
                else:
                    tid = _sample_token(logits[i, 0], lane.req.temperature, lane.req.top_p)

                lane.stats.generated_tokens += 1
                lane.stats.verify_steps += 1
                lane.track_thinking(tid)
                lane.next_tok = tid

                hit_eos = tid in self.eos_ids
                hit_len = lane.stats.generated_tokens >= lane.req.max_tokens
                if not hit_eos:
                    self._emit(lane.req, ("tok", tid))
                if hit_eos or hit_len:
                    lane.stats.decode_sec = time.perf_counter() - lane.t_dec0
                    self._emit(lane.req, ("done", "stop" if hit_eos else "length", lane.stats))
                    self.free_slots.append(lane.slot)
                else:
                    still_active.append(lane)
            if len(still_active) < len(self.active_lanes):
                self.free_slots.sort()
            self.active_lanes = still_active
            if not self.active_lanes:
                mx.clear_cache()

    @property
    def pool_memory_gb(self) -> float:
        return sum(p[0].nbytes for p in self.pooled_cache) / 1e9
