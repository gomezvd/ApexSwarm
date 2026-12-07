"""Tests for Vía 8: Clean-Room IPC-PHOTON (4-Zone Prefix Compiler, 3-Tier NVMe k8v4 Radix Cache, Fork-on-Query)."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import threading

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList

from inkling_lab.batch_engine import BatchRequest, ContinuousBatchEngine
from inkling_lab.convex_kv import ConvexHierarchicalKVCache, audit_zero_breaker
from inkling_lab.ipc_photon import (
    AppendOnlyEvidenceLedger,
    CacheBustAuditor,
    FourZonePrefixCompiler,
    IPCPhotonRadixCache,
    snap_left_aligned_prefix_len,
)
from inkling_lab.kv_cache import QuantRotatingKVCache


def test_four_zone_compiler_append_only_ledger_and_cache_bust_auditor():
    ledger = AppendOnlyEvidenceLedger()
    assert ledger.commit("doc-1", "alpha secret block") is True
    assert ledger.commit("doc-1", "duplicate id ignored") is False
    assert ledger.commit("doc-2", "alpha secret block") is False  # content dedup
    assert ledger.commit("doc-3", "beta evidence block") is True
    assert ledger.snapshot_ids() == ["doc-1", "doc-3"]

    tools = [{"name": "read_file", "schema": {"path": "str"}}]
    deferred = [{"name": "zeta_tool", "description": "z"}, {"name": "alpha_tool", "description": "a"}]

    p1 = FourZonePrefixCompiler.compile(
        model_config={"thinking_level": "low"},
        tools=tools,
        deferred_tools=deferred,
        system_instruction="You are a deterministic coding assistant.",
        evidence_ledger=ledger,
        history_turns=[{"role": "user", "content": "Hello"}],
        volatile_tail="Turn 1 user question",
    )
    # Turn 2: append-only evidence + new volatile tail (same Zones 1-3 prefix!)
    ledger.commit("doc-4", "gamma appended at tail")
    p2 = FourZonePrefixCompiler.compile(
        model_config={"thinking_level": "low"},
        tools=tools,
        deferred_tools=list(reversed(deferred)),  # sorted deterministically -> zero bust!
        system_instruction="You are a deterministic coding assistant.",
        evidence_ledger=ledger,
        history_turns=[{"role": "user", "content": "Hello"}],
        volatile_tail="Turn 2 completely different question",
    )
    rep_ok = CacheBustAuditor.audit(p1, p2)
    assert rep_ok.cache_healthy is True
    assert rep_ok.busted_zone == "none"
    assert rep_ok.prefix_hit_ratio == 1.0
    assert rep_ok.warnings == ()

    # Turn 3: mutate Zone 2 tools -> bust detected in zone2_tools!
    p3 = FourZonePrefixCompiler.compile(
        model_config={"thinking_level": "low"},
        tools=tools + [{"name": "extra_tool"}],
        deferred_tools=deferred,
        system_instruction="You are a deterministic coding assistant.",
        evidence_ledger=ledger,
        volatile_tail="Turn 3",
    )
    rep_z2 = CacheBustAuditor.audit(p2, p3)
    assert rep_z2.cache_healthy is False
    assert rep_z2.busted_zone == "zone2_tools"

    # Turn 4: volatile timestamp leaked into Zone 3 system instruction -> flagged!
    p4 = FourZonePrefixCompiler.compile(
        model_config={"thinking_level": "low"},
        tools=tools,
        deferred_tools=deferred,
        system_instruction="Time now: 2026-12-07T19:30:00Z — deterministic coding assistant.",
        evidence_ledger=ledger,
        volatile_tail="Turn 4",
    )
    rep_z3 = CacheBustAuditor.audit(p2, p4)
    assert rep_z3.cache_healthy is False
    assert rep_z3.busted_zone == "zone3_context"
    assert any("volatile pattern" in w for w in rep_z3.warnings)

    # Left-aligned chunk snapping invariant
    assert snap_left_aligned_prefix_len(4567, block_size=32, trailing_window=128) == 4416
    assert snap_left_aligned_prefix_len(4567, block_size=32, trailing_window=128) % 32 == 0
    assert snap_left_aligned_prefix_len(200, block_size=32, trailing_window=64, min_cache_tokens=256) == 0


class _WordTok:
    def __init__(self) -> None:
        self._s2i: dict[str, int] = {"<eos>": 0}
        self._i2s: list[str] = ["<eos>"]

    def encode(self, text: str) -> list[int]:
        out = []
        for tok in text.split(" "):
            w = tok + " "
            if w not in self._s2i:
                self._s2i[w] = len(self._i2s)
                self._i2s.append(w)
            out.append(self._s2i[w])
        return out

    def decode(self, ids) -> str:
        return "".join(self._i2s[int(i)] if 0 <= int(i) < len(self._i2s) else "" for i in ids)


def test_ipc_radix_nvme_roundtrip_fork_on_query_and_restart(tmp_path: Path):
    mx.random.seed(123)
    tok = _WordTok()

    # Build a 1,536-token document with TWO separate cold needles in distinct blocks
    words = [f"filler_{i % 40}" for i in range(1536)]
    words[280:284] = ["VAULT_ALPHA", "CODE-ALPHA-771", "MARKER_A", "END_A"]
    words[820:824] = ["VAULT_BETA", "CODE-BETA-993", "MARKER_B", "END_B"]
    prefix_ids = tok.encode(" ".join(words))[:1536]

    c_glob = ConvexHierarchicalKVCache(
        sink_tokens=32,
        recent_window=128,
        block_size=32,
        dual_slots=2,
        parent_group_size=4,
        rope_mode="nope",
        backing_store="k8v4",
    )
    c_rot = QuantRotatingKVCache(max_size=128, slack=16, k_bits=8, v_bits=4, rotate_k=False, rotate_v=True)
    for _ in range(12):
        k = mx.random.normal((1, 2, 128, 128)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 128, 128)).astype(mx.bfloat16)
        c_glob.update(k, v)
        c_rot.update(k, v)
    ac0, ac1 = ArraysCache(4), ArraysCache(4)
    ac0[0] = mx.random.normal((1, 3, 16)).astype(mx.bfloat16)
    ac1[0] = mx.random.normal((1, 3, 16)).astype(mx.bfloat16)
    caches_orig = [CacheList(c_glob, ac0), CacheList(c_rot, ac1)]

    # Reference in-RAM Tier-0 arrays before spill
    k0_ref, v0_ref, lm0_ref = c_glob.fetch_with_log_mass()
    mx.eval(k0_ref, v0_ref, lm0_ref)

    nvme_dir = tmp_path / "ipc_cache_plain"
    has_crypto = importlib.util.find_spec("cryptography") is not None
    enc_key = "test-apexswarm-ipc-photon-key" if has_crypto else None

    radix1 = IPCPhotonRadixCache(nvme_dir=nvme_dir, max_ram_entries=4, encryption_key=enc_key, model_sig="test-m")
    entry = radix1.commit_prefix(prefix_ids, caches_orig, tokenizer=tok)
    assert entry.num_cold_blocks == c_glob.num_cold_blocks
    assert entry.nvme_entry_dir is not None and (entry.nvme_entry_dir / "manifest.json").is_file()
    if has_crypto:
        assert (entry.nvme_entry_dir / "tier0.npz").read_bytes().startswith(b"P2GCM1")

    # Fork #1 (B=1) for Needle A -> must NOT mutate entry.tier0_caches!
    fork_a, prom_a, info_a = radix1.fork_for_query(entry, "VAULT_ALPHA CODE-ALPHA-771", batch_size=1, top_k=2, halo_blocks=1)
    assert len(prom_a) >= 1
    assert entry.tier0_caches[0].caches[0]._promoted_blocks == set()
    # Verify exact mass conservation on forked cache
    _, _, lm_a = fork_a[0].caches[0].fetch_with_log_mass()
    mx.eval(lm_a)
    mass_sum = float(mx.sum(mx.exp(mx.where(mx.isfinite(lm_a), lm_a, -1e9))).item()) / (1 * 2)
    assert abs(mass_sum - 1536.0) < 1e-2

    # Fork #2 (B=4) for Needle B -> promotes DIFFERENT blocks than Needle A!
    fork_b, prom_b, _ = radix1.fork_for_query(entry, "VAULT_BETA CODE-BETA-993", batch_size=4, top_k=2, halo_blocks=1)
    assert len(prom_b) >= 1
    assert set(prom_a).isdisjoint(set(prom_b))
    assert fork_b[0].caches[0]._active_k.shape[0] == 4
    assert fork_b[1].caches[0].k_data.shape[0] == 4
    assert entry.tier0_caches[0].caches[0]._promoted_blocks == set()

    # Simulated Cold Restart: brand-new IPCPhotonRadixCache pointing ONLY to nvme_dir!
    radix2 = IPCPhotonRadixCache(nvme_dir=nvme_dir, max_ram_entries=4, encryption_key=enc_key, model_sig="test-m")
    hit, mlen, kind = radix2.lookup_longest_prefix(prefix_ids + [1, 2, 3], tokenizer=tok, min_match_tokens=256)
    assert hit is not None and mlen == 1536 and kind == "nvme_hit"

    # Bit-exact bfloat16 Tier-0 roundtrip check!
    k0_nvme, v0_nvme, lm0_nvme = hit.tier0_caches[0].caches[0].fetch_with_log_mass()
    mx.eval(k0_nvme, v0_nvme, lm0_nvme)
    assert float(mx.max(mx.abs(k0_ref - k0_nvme)).item()) == 0.0
    assert float(mx.max(mx.abs(v0_ref - v0_nvme)).item()) == 0.0

    # Fork after restart and verify exact match with in-RAM promote_blocks()!
    fork_r, prom_r, _ = radix2.fork_for_query(hit, "VAULT_BETA CODE-BETA-993", batch_size=1, top_k=2, halo_blocks=1)
    assert prom_r == prom_b
    c_glob.promote_blocks(prom_r)
    kr_ref, vr_ref, _ = c_glob.fetch_with_log_mass()
    kr_got, vr_got, _ = fork_r[0].caches[0].fetch_with_log_mass()
    mx.eval(kr_ref, vr_ref, kr_got, vr_got)
    assert kr_ref.shape == kr_got.shape
    assert float(mx.max(mx.abs(kr_ref - kr_got)).item()) == 0.0
    assert float(mx.max(mx.abs(vr_ref - vr_got)).item()) == 0.0


class _StubModelIPC:
    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.prefill_tokens_seen = 0
        self.args = SimpleNamespace(
            eos_token_id=0,
            text=SimpleNamespace(unpadded_vocab_size=vocab_size),
        )

    def make_cache(self, kv_mode: str = "convex", sliding_kv_mode: str = "k8v4"):
        kv = ConvexHierarchicalKVCache(
            sink_tokens=16,
            recent_window=128,
            block_size=32,
            dual_slots=2,
            parent_group_size=4,
            backing_store="k8v4",
        )
        return [CacheList(kv, ArraysCache(4))]

    def __call__(self, x: mx.array, cache=None):
        B, L = x.shape
        if L > 1:
            self.prefill_tokens_seen += int(B * L)
        base = (x.astype(mx.float32) % 29.0) / 29.0
        k = mx.broadcast_to(base[:, None, :, None], (B, 2, L, 32)).astype(mx.bfloat16)
        v = mx.broadcast_to((base[:, None, :, None] + 0.25), (B, 2, L, 32)).astype(mx.bfloat16)
        for cl in cache:
            cl.caches[0].update(k, v)
        next_tok = ((x[:, -1].astype(mx.int32) + 1) % (self.vocab_size - 2)) + 1
        logits = mx.full((B, L, self.vocab_size), -10.0, dtype=mx.float32)
        logits[mx.arange(B), L - 1, next_tok] = 10.0
        return logits


def test_continuous_batch_engine_ipc_photon_warm_and_restart_nvme(tmp_path: Path):
    tok = _WordTok()
    words = [f"entry_{i % 50}" for i in range(1100)]
    words[180:183] = ["SECRET_ALPHA", "TOKEN-AAA-111", "END_ALPHA"]
    words[720:723] = ["SECRET_BETA", "TOKEN-BBB-222", "END_BETA"]
    doc_ids = tok.encode(" ".join(words))
    nvme_dir = tmp_path / "engine_nvme"

    async def _submit_and_wait(eng: ContinuousBatchEngine, prompts: list[list[int]], queries: list[str], max_t: int = 4):
        loop = asyncio.get_running_loop()
        qs = []
        for i, (pids, qtxt) in enumerate(zip(prompts, queries)):
            q: asyncio.Queue = asyncio.Queue()
            eng.submit(
                BatchRequest(
                    req_id=f"r-{i}",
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
            )
            qs.append(q)

        async def _collect(q: asyncio.Queue):
            toks = []
            while True:
                item = await asyncio.wait_for(q.get(), timeout=15.0)
                if item[0] == "tok":
                    toks.append(item[1])
                elif item[0] == "done":
                    return toks, item[1]
                elif item[0] == "err":
                    raise AssertionError(item[1])

        return await asyncio.gather(*(_collect(q) for q in qs))

    # Engine 1: Turn 1 (Cold) -> Turn 2 (Warm N=4 burst with different needle query!)
    m1 = _StubModelIPC()
    eng1 = ContinuousBatchEngine(m1, tok, kv_mode="convex", max_lanes=8, ipc_nvme_dir=str(nvme_dir), ipc_model_sig="stub-v1")
    try:
        q1_ids = tok.encode("Find SECRET_ALPHA TOKEN-AAA-111 value")
        r1 = asyncio.run(_submit_and_wait(eng1, [doc_ids + q1_ids], ["SECRET_ALPHA TOKEN-AAA-111"]))
        assert len(r1[0][0]) == 4
        s1 = eng1.metrics_snapshot()["ipc_photon"]
        assert s1["commits"] == 1 and s1["misses"] == 1 and s1["tier0_hits"] == 0
        prom1 = list(eng1.metrics_snapshot()["convex_kv"]["last_promoted_blocks"])
        cold_tokens_prefilled = m1.prefill_tokens_seen

        # Turn 2: N=4 warm burst asking about SECRET_BETA (must hit Tier-0 and skip >90% of prefix!)
        m1.prefill_tokens_seen = 0
        prompts4 = [doc_ids + tok.encode(f"Lane_{i} find SECRET_BETA TOKEN-BBB-222 value") for i in range(4)]
        queries4 = [f"SECRET_BETA TOKEN-BBB-222 lane_{i}" for i in range(4)]
        r2 = asyncio.run(_submit_and_wait(eng1, prompts4, queries4))
        assert all(len(t) == 4 for t, _ in r2)
        s2 = eng1.metrics_snapshot()["ipc_photon"]
        prom2 = list(eng1.metrics_snapshot()["convex_kv"]["last_promoted_blocks"])
        assert s2["tier0_hits"] == 1
        assert s2["tokens_skipped"] >= 900
        assert set(prom1).isdisjoint(set(prom2))
        assert m1.prefill_tokens_seen < cold_tokens_prefilled  # skipped >90% per lane!
    finally:
        eng1.shutdown()

    # Engine 2: Simulated Cold Restart from NVMe disk!
    m2 = _StubModelIPC()
    eng2 = ContinuousBatchEngine(m2, tok, kv_mode="convex", max_lanes=8, ipc_nvme_dir=str(nvme_dir), ipc_model_sig="stub-v1")
    try:
        prompts2 = [doc_ids + tok.encode(f"PostRestart_{i} find SECRET_ALPHA TOKEN-AAA-111 value") for i in range(2)]
        queries2 = ["SECRET_ALPHA TOKEN-AAA-111"] * 2
        r3 = asyncio.run(_submit_and_wait(eng2, prompts2, queries2))
        assert all(len(t) == 4 for t, _ in r3)
        s3 = eng2.metrics_snapshot()["ipc_photon"]
        assert s3["nvme_hits"] == 1
        assert s3["nvme_blocks_restored"] >= 1
        assert s3["tokens_skipped"] >= 900
        assert m2.prefill_tokens_seen < cold_tokens_prefilled
    finally:
        eng2.shutdown()
