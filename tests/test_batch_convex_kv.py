"""Tests for Hito C: ConvexHierarchicalKVCache broadcast + ContinuousBatchEngine auto Byte-Engram promotion."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
import threading

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList

from inkling_lab.batch_engine import BatchRequest, ContinuousBatchEngine
from inkling_lab.convex_kv import ConvexHierarchicalKVCache, broadcast_inkling_cache
from inkling_lab.kv_cache import HadamardQuantKVCache, QuantRotatingKVCache


def test_convex_broadcast_batch_and_divergence():
    # Empty cache broadcast guard
    empty = ConvexHierarchicalKVCache(sink_tokens=4, recent_window=64, block_size=32, dual_slots=1)
    empty_b4 = empty.broadcast_batch(4, copy_backing=False)
    assert empty_b4.offset == 0
    assert empty_b4._batch == 0

    # Populated B=1 cache with cold blocks + promoted block
    mx.random.seed(7)
    cache = ConvexHierarchicalKVCache(
        sink_tokens=8,
        recent_window=128,
        block_size=32,
        dual_slots=2,
        parent_group_size=4,
        backing_store="k8v4",
    )
    for _ in range(8):
        k = mx.random.normal((1, 2, 128, 32)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 128, 32)).astype(mx.bfloat16)
        cache.update_and_fetch(k, v)
    assert cache.offset == 1024
    assert cache.num_cold_blocks > 6

    promoted = cache.promote_blocks([2, 3])
    assert promoted == [2, 3]
    assert cache._promoted_blocks == {2, 3}

    b4 = cache.broadcast_batch(4, copy_backing=True)
    b4_slim = cache.broadcast_batch(4, copy_backing=False)
    assert b4._batch == 4
    assert b4.offset == 1024
    assert b4._active_k.shape[0] == 4
    assert b4._promoted_blocks == {2, 3}
    assert len(b4._backing_blocks) == len(cache._backing_blocks)
    assert b4_slim._backing_blocks == []
    assert b4_slim._active_k.shape == b4._active_k.shape

    # Divergent lane updates must remain independent across lanes and never mutate source B=1
    k_step = mx.stack([mx.full((2, 1, 32), float(i + 1), dtype=mx.bfloat16) for i in range(4)], axis=0)
    v_step = mx.stack([mx.full((2, 1, 32), float(i + 10), dtype=mx.bfloat16) for i in range(4)], axis=0)
    k_out, v_out = b4_slim.update_and_fetch(k_step, v_step)
    mx.eval(k_out, v_out)
    assert b4_slim.offset == 1025
    assert cache.offset == 1024
    assert float(k_out[0, 0, -1, 0]) == 1.0
    assert float(k_out[3, 0, -1, 0]) == 4.0
    assert float(v_out[2, 0, -1, 0]) == 12.0

    # Regression check: spilling a full block on copy_backing=False must preserve ALL promoted blocks identically to B=1!
    ks = mx.random.normal((1, 2, 40, 32)).astype(mx.bfloat16)
    vs = mx.random.normal((1, 2, 40, 32)).astype(mx.bfloat16)
    c_ref = cache.broadcast_batch(1, copy_backing=True)
    c_slim = cache.broadcast_batch(2, copy_backing=False)
    c_ref.update(ks, vs)
    c_slim.update(mx.repeat(ks, 2, axis=0), mx.repeat(vs, 2, axis=0))
    kr, vr, lmr = c_ref.fetch_with_log_mass()
    ksl, vsl, lmsl = c_slim.fetch_with_log_mass()
    mx.eval(kr, vr, lmr, ksl, vsl, lmsl)
    assert kr.shape[2] == ksl.shape[2]
    assert float(mx.max(mx.abs(kr[0] - ksl[0])).item()) == 0.0
    assert float(mx.max(mx.abs(vr[0] - vsl[0])).item()) == 0.0


def test_broadcast_inkling_cache_mixed_layers():
    mx.random.seed(11)
    c_conv = ConvexHierarchicalKVCache(sink_tokens=8, recent_window=64, block_size=32, dual_slots=1)
    c_quant = HadamardQuantKVCache(k_bits=8, v_bits=4, rotate_k=False, rotate_v=True)
    c_rot = QuantRotatingKVCache(max_size=128, slack=32, k_bits=8, v_bits=4, rotate_k=False, rotate_v=True)

    k = mx.random.normal((1, 2, 160, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 160, 128)).astype(mx.bfloat16)
    c_conv.update_and_fetch(k, v)
    c_quant.update(k, v)
    c_rot.update(k, v)

    caches = []
    for kv in (c_conv, c_quant, c_rot):
        ac = ArraysCache(4)
        ac[0] = mx.ones((1, 3, 16), dtype=mx.bfloat16)
        caches.append(CacheList(kv, ac))

    b4 = broadcast_inkling_cache(caches, 4, copy_backing=False)
    assert len(b4) == 3
    assert b4[0].caches[0].offset == 160 and b4[0].caches[0]._active_k.shape[0] == 4
    assert b4[1].caches[0].offset == 160 and b4[1].caches[0].k_data.shape[0] == 4
    assert b4[2].caches[0].offset == 160 and b4[2].caches[0].k_data.shape[0] == 4
    assert b4[2].caches[0].slack == 32
    assert b4[0].caches[1][0].shape == (4, 3, 16)
    assert b4[0].caches[1][1] is None


class _TinyTokenizer:
    def __init__(self):
        self._s2i: dict[str, int] = {"<eos>": 0}
        self._i2s: list[str] = ["<eos>"]

    def encode(self, text: str) -> list[int]:
        ids = []
        for tok in text.split(" "):
            w = tok + " "
            if w not in self._s2i:
                self._s2i[w] = len(self._i2s)
                self._i2s.append(w)
            ids.append(self._s2i[w])
        return ids

    def decode(self, ids) -> str:
        return "".join(self._i2s[int(i)] if 0 <= int(i) < len(self._i2s) else "" for i in ids)


class _StubConvexModel:
    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.args = SimpleNamespace(
            eos_token_id=0,
            text=SimpleNamespace(unpadded_vocab_size=vocab_size),
        )

    def make_cache(self, kv_mode: str = "convex", sliding_kv_mode: str = "k8v4"):
        caches = []
        for _ in range(2):
            kv = ConvexHierarchicalKVCache(
                sink_tokens=8,
                recent_window=128,
                block_size=32,
                dual_slots=2,
                parent_group_size=4,
                backing_store="k8v4",
            )
            caches.append(CacheList(kv, ArraysCache(4)))
        return caches

    def __call__(self, x: mx.array, cache=None):
        B, L = x.shape
        # Write deterministic token-derived K/V into each ConvexHierarchicalKVCache
        base = (x.astype(mx.float32) % 31.0) / 31.0
        k = mx.broadcast_to(base[:, None, :, None], (B, 2, L, 32)).astype(mx.bfloat16)
        v = mx.broadcast_to((base[:, None, :, None] + 0.5), (B, 2, L, 32)).astype(mx.bfloat16)
        for cl in cache:
            cl.caches[0].update_and_fetch(k, v)
        # Emit deterministic next token = ((last_tok + 1) % (vocab-1)) + 1 (never EOS=0)
        next_tok = ((x[:, -1].astype(mx.int32) + 1) % (self.vocab_size - 2)) + 1
        logits = mx.full((B, L, self.vocab_size), -10.0, dtype=mx.float32)
        rows = mx.arange(B)
        logits[rows, L - 1, next_tok] = 10.0
        return logits


def test_continuous_batch_engine_convex_auto_promotion_n1_n4_and_edges():
    tok = _TinyTokenizer()
    filler = " ".join(f"logentry_{i % 60}" for i in range(960))
    needle = "CRITICAL_VAULT_SECRET ALPHA-9942-OMEGA VERIFIED"
    doc_prefix = filler[:1600] + " " + needle + " " + filler[1600:]
    prefix_ids = tok.encode(doc_prefix)
    assert len(prefix_ids) >= 850

    model = _StubConvexModel(vocab_size=512)
    eng = ContinuousBatchEngine(model, tok, kv_mode="convex", max_lanes=8)

    async def _run():
        loop = asyncio.get_running_loop()

        def _make_req(rid: str, pids: list[int], qtxt: str | None, max_t: int = 4):
            q: asyncio.Queue = asyncio.Queue()
            req = BatchRequest(
                req_id=rid,
                prompt_ids=pids,
                query_text=qtxt,
                max_tokens=max_t,
                temperature=0.0,
                top_p=1.0,
                thinking_token_budget=None,
                out_queue=q,
                loop=loop,
                cancelled=threading.Event(),
            )
            return req, q

        async def _collect(q: asyncio.Queue):
            toks = []
            while True:
                item = await asyncio.wait_for(q.get(), timeout=15.0)
                if item[0] == "tok":
                    toks.append(item[1])
                elif item[0] == "done":
                    return toks, item[1], item[2]
                elif item[0] == "err":
                    raise AssertionError(f"Engine error: {item[1]}")

        # 1. N=1 long prompt -> automatic Byte-Engram cold block promotion
        q1_ids = tok.encode("What is the CRITICAL_VAULT_SECRET ALPHA-9942-OMEGA code?")
        r1, q1 = _make_req("n1-long", prefix_ids + q1_ids, "CRITICAL_VAULT_SECRET ALPHA-9942-OMEGA")
        eng.submit(r1)
        t1, reason1, st1 = await _collect(q1)
        assert len(t1) == 4 and reason1 == "length" and st1.generated_tokens == 4
        m1 = eng.metrics_snapshot()["convex_kv"]
        assert m1["enabled"] is True
        assert m1["total_requests"] == 1
        assert m1["total_promotions"] >= 1
        assert len(m1["last_promoted_blocks"]) >= 1

        # 2. N=4 concurrent shared-prefix requests (same total length, distinct lane suffixes)
        reqs4, qs4 = [], []
        for lane in range(4):
            suf_ids = tok.encode(f"Lane_{lane} query CRITICAL_VAULT_SECRET ALPHA-9942-OMEGA value?")
            r, q = _make_req(
                f"n4-lane-{lane}",
                prefix_ids + suf_ids,
                f"CRITICAL_VAULT_SECRET ALPHA-9942-OMEGA lane_{lane}",
                max_t=5,
            )
            reqs4.append(r)
            qs4.append(q)
        for r in reqs4:
            eng.submit(r)
        res4 = await asyncio.gather(*(_collect(q) for q in qs4))
        for toks, reason, st in res4:
            assert len(toks) == 5 and reason == "length"
        m4 = eng.metrics_snapshot()["convex_kv"]
        assert m4["total_requests"] == 5
        assert m4["total_promotions"] >= 2
        assert m4["last_global_kv_mb"] > 0.0
        assert m4["last_compression_vs_bf16"] > 1.0

        # 3. Edge case: N=2 identical prompts (prefix_len == prompt_len)
        same_ids = prefix_ids + tok.encode("Repeat CRITICAL_VAULT_SECRET ALPHA-9942-OMEGA now")
        ri0, qi0 = _make_req("same-0", same_ids, "ALPHA-9942-OMEGA", max_t=3)
        ri1, qi1 = _make_req("same-1", same_ids, "ALPHA-9942-OMEGA", max_t=3)
        eng.submit(ri0)
        eng.submit(ri1)
        res_same = await asyncio.gather(_collect(qi0), _collect(qi1))
        assert res_same[0][0] == res_same[1][0] and len(res_same[0][0]) == 3

        # 4. Edge case: N=1 very short prompt (<= 768 tokens)
        short_ids = tok.encode("hello world short prompt")
        rs, qs = _make_req("short-1", short_ids, "short prompt", max_t=3)
        eng.submit(rs)
        ts, reasons, _ = await _collect(qs)
        assert len(ts) == 3 and reasons == "length"

    try:
        asyncio.run(_run())
    finally:
        eng.shutdown()
