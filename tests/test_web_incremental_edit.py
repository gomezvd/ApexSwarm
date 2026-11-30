import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inkling_lab import web_slot_swarm, web_svg_pipeline


def test_extract_prior_html_artifact_for_edit_detects_followup_only():
    spec = web_slot_swarm.normalize_slot_spec({}, "game_2d", "Build a space Tetris game")
    skel = web_slot_swarm.build_executable_skeleton("game_2d", spec, "Build a space Tetris game")
    msgs_followup = [
        {"role": "user", "content": "Crea un juego de Tetris espacial"},
        {"role": "assistant", "content": f"```html\n{skel}\n```"},
        {"role": "user", "content": "las galaxias son muy pequeñas y el movimiento lateral es demasiado rápido"},
    ]
    found = web_svg_pipeline.extract_prior_html_artifact_for_edit(
        msgs_followup, msgs_followup[-1]["content"], "general"
    )
    assert found is not None and "BEGIN_SLOT:SLOT_WORLD" in found

    # Brand-new app request should NOT hijack to incremental edit
    msgs_new = msgs_followup[:-1] + [
        {"role": "user", "content": "Crea un nuevo juego de ajedrez 3D"}
    ]
    assert web_svg_pipeline.extract_prior_html_artifact_for_edit(
        msgs_new, msgs_new[-1]["content"], "web_app"
    ) is None

    # Research / image_gen should NOT hijack
    assert web_svg_pipeline.extract_prior_html_artifact_for_edit(
        msgs_followup, msgs_followup[-1]["content"], "image_gen"
    ) is None


def test_run_web_app_incremental_edit_splices_single_slot_and_passes_vm():
    spec = web_slot_swarm.normalize_slot_spec({}, "game_2d", "Build a space Tetris game")
    skel = web_slot_swarm.build_executable_skeleton("game_2d", spec, "Build a space Tetris game")

    class FakeProxy:
        backend_model = "deepseek-v4-1-flash-1017"
        calls = 0

        async def _backend_chat(self, payload, use_fast=False):
            self.calls += 1
            return {
                "choices": [{
                    "message": {
                        "content": (
                            "// === BEGIN_SLOT:SLOT_WORLD ===\n"
                            "function slotWorld(ctx, W, H, state, palette, dt, elapsed, api) {\n"
                            "  ctx.fillStyle = '#040614';\n"
                            "  ctx.fillRect(0, 0, W, H);\n"
                            "  // BIG_GALAXY_FIX\n"
                            "}\n"
                            "// === END_SLOT:SLOT_WORLD ==="
                        )
                    }
                }],
                "usage": {"prompt_tokens": 500, "completion_tokens": 80, "total_tokens": 580},
            }

    proxy = FakeProxy()
    res = asyncio.run(
        web_svg_pipeline.run_web_app_incremental_edit(
            proxy, skel, "haz las galaxias más grandes", on_progress=None
        )
    )
    assert proxy.calls == 1
    assert res.get("verified") is True
    assert "BIG_GALAXY_FIX" in res.get("content", "")
    assert "incremental_edit" in res.get("tier_label", "")


def test_focused_repair_context_isolates_affected_slot():
    from inkling_lab import web_playtester

    spec = web_slot_swarm.normalize_slot_spec({}, "game_2d", "Build a space Tetris game")
    skel = web_slot_swarm.build_executable_skeleton("game_2d", spec, "Build a space Tetris game")
    padded = skel + "\n<!-- " + ("x" * 9000) + " -->"
    focused = web_playtester._extract_focused_repair_context(
        padded, "Uncaught ReferenceError: speed is not defined in slotSimulation"
    )
    assert "BEGIN_SLOT:SLOT_SIMULATION" in focused
    assert "BEGIN_SLOT:SLOT_WORLD" not in focused
    assert len(focused) < len(padded) // 3


def test_harness_step_speculative_fast_race_wins_and_cancels_strong(monkeypatch):
    from inkling_lab import web_playtester

    broken_html = "<!DOCTYPE html><html><body><canvas id='c'></canvas><script>const x = brokenVar;</script></body></html>"
    fixed_patch = "<<<<<<< SEARCH\nconst x = brokenVar;\n=======\nconst x = 42;\n>>>>>>> REPLACE"

    call_n = {"n": 0}
    async def fake_playtest(html, kind="web_app"):
        call_n["n"] += 1
        if "brokenVar" in html:
            return web_playtester.PlaytestReport(ok=False, page_errors=["ReferenceError: brokenVar is not defined"], is_blank=False, color_std=20.0)
        return web_playtester.PlaytestReport(ok=True, page_errors=[], console_errors=[], is_blank=False, color_std=25.0)

    monkeypatch.setattr(web_playtester, "interactive_playtest", fake_playtest)
    monkeypatch.setattr(web_playtester, "validate_web_artifact", lambda c, fn: (True, [], 0.0))

    strong_cancelled = {"v": False}
    async def fast_chat(payload):
        assert payload.get("enable_thinking") is False
        await asyncio.sleep(0.01)
        return {"choices": [{"message": {"content": fixed_patch}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}

    async def strong_chat(payload):
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            strong_cancelled["v"] = True
            raise
        return {"choices": [{"message": {"content": ""}}]}

    res = asyncio.run(
        web_playtester.run_harness_step(
            strong_chat, "deepseek-v4-1-flash-1017", code=broken_html, mode="auto_fix",
            fast_backend_chat=fast_chat, fast_backend_model="qwen35-4b",
        )
    )
    assert res["ok"] is True
    assert res["changed"] is True
    assert res["action"] == "runtime_repair_fast"
    assert strong_cancelled["v"] is True
