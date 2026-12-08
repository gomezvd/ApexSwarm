"""Unit and integration tests for `inkling_lab.design_craft`, `visual_judge`, and `tool_swarm`."""

from __future__ import annotations

import asyncio
import base64
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from inkling_lab import design_craft, tool_swarm, visual_judge  # noqa: E402
from inkling_lab.visual_judge import VisualRenderResult, visual_pairwise_judge  # noqa: E402


HARNESS_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
]

READ_ONLY_TOOLS: list[dict[str, Any]] = [HARNESS_TOOLS[0]]


class TestDesignDirections:
    def test_all_expected_direction_keys_present(self):
        keys = {d.key for d in design_craft.DIRECTIONS}
        assert {
            "editorial_monocle",
            "tech_utility",
            "modern_minimal",
            "soft_warm",
            "brutalist_signal",
            "swiss_data",
            "cinematic_shadow",
            "shrine_traditional",
            "arcade_diegetic",
        }.issubset(keys)

    @pytest.mark.parametrize(
        ("prompt", "expected_key"),
        [
            ("Create a global news magazine front page with editorial stories", "editorial_monocle"),
            ("Build an LLM telemetry SaaS status console", "tech_utility"),
            ("Simple personal portfolio landing page", "modern_minimal"),
            ("Neighborhood bakery and cafe menu page", "soft_warm"),
            ("Experimental brutalist neon poster", "brutalist_signal"),
            ("Quarterly financial benchmark analytics comparison", "swiss_data"),
            ("Dark cinematic security investigation dossier", "cinematic_shadow"),
            ("Japanese Kyoto pagoda and torii shrine with paper lanterns", "shrine_traditional"),
            ("Top-down arcade twin-stick arena shooter with wave highscore", "arcade_diegetic"),
        ],
    )
    def test_select_design_direction_matches_archetype(self, prompt: str, expected_key: str):
        chosen = design_craft.select_design_direction(prompt)
        assert chosen.key == expected_key

    def test_short_token_word_boundary_prevents_false_positive(self):
        # "mountain" / "paint" contain substring "ai" but must NOT trigger tech_utility.
        chosen = design_craft.select_design_direction("Paint a calm mountain landscape")
        assert chosen.key == "modern_minimal"

    def test_has_explicit_user_aesthetic(self):
        assert design_craft.has_explicit_user_aesthetic("Use palette #0f172a and #38bdf8") is True
        assert design_craft.has_explicit_user_aesthetic("Build a synthwave retro interface") is True
        assert design_craft.has_explicit_user_aesthetic("Build an interactive habit tracker") is False


class TestSpriteStackingRecommendation:
    @pytest.mark.parametrize(
        "prompt",
        [
            "cyber_ronin",
            "Create a cyber_ronin arena slasher",
            "Build a top-down racer with drift physics",
            "Create an isometric tactics arena game in HTML5",
            "2D zombie survival shooter game on canvas",
            "2.5D arcade tank battle",
        ],
    )
    def test_recommends_sprite_stacking_for_2d_25d_worlds(self, prompt: str):
        assert design_craft.should_recommend_sprite_stacking(prompt) is True
        assert design_craft.should_recommend_sprite_stacking(prompt, domain="game_2d") is True

    @pytest.mark.parametrize(
        ("prompt", "domain"),
        [
            ("tetris", "game_2d"),
            ("Build a classic 2048 sliding number puzzle", "game_2d"),
            ("Sudoku board game in HTML", "game_2d"),
            ("Playable chess game", "game_2d"),
            ("financial dashboard", "interactive_app"),
            ("Car loan financial dashboard and calculator", "interactive_app"),
            ("three.js pagoda", "3d_scene"),
            ("three.js pagoda", ""),
            ("WebGL 3D starfighter hangar diorama", ""),
            ("Create a clean vector icon", "svg"),
        ],
    )
    def test_rejects_sprite_stacking_for_puzzles_dashboards_and_3d(self, prompt: str, domain: str):
        assert design_craft.should_recommend_sprite_stacking(prompt, domain=domain) is False


class TestBuildWebCraftGuidance:
    def test_sprite_stacking_guidance_content(self):
        text = design_craft.build_web_craft_guidance("Create a cyber_ronin top-down racer", domain="game_2d")
        assert "DEFAULT DIRECTION — USER CONSTRAINTS ALWAYS OVERRIDE" in text
        assert "sliceStep = 0.55 * scale" in text
        assert "angleCache[0..31]" in text
        assert "ao = 0.68 + 0.32 * (z / totalSlices)" in text
        assert "Painter's Algorithm" in text
        assert "tabular-nums" in text
        assert 900 <= len(text) <= 2100

    def test_threejs_pbr_guidance_content(self):
        text = design_craft.build_web_craft_guidance("Build a Three.js Japanese pagoda shrine", domain="3d_scene")
        assert "DEFAULT DIRECTION — USER CONSTRAINTS ALWAYS OVERRIDE" in text
        assert "shrine_traditional" in text
        assert "THREE.PMREMGenerator" in text
        assert "scene.environment" in text
        assert "radial-gradient" in text and "alphaMap" in text
        assert "ACESFilmicToneMapping" in text
        assert 900 <= len(text) <= 5500

    def test_editorial_and_dashboard_guidance_content(self):
        dash = design_craft.build_web_craft_guidance("Financial analytics dashboard", domain="interactive_app")
        assert "swiss_data" in dash
        assert "fake KPIs" in dash
        assert "PMREMGenerator" not in dash
        assert "angleCache" not in dash

        mag = design_craft.build_web_craft_guidance("International news magazine", domain="interactive_app")
        assert "editorial_monocle" in mag
        assert "masthead" in mag


class TestIsFrontendToolTurn:
    def test_true_on_html_react_and_game_write_turns(self):
        sys_msg = {
            "role": "system",
            "content": "You are OpenCode, a coding agent with file tools.",
        }
        assert (
            design_craft.is_frontend_tool_turn(
                [sys_msg, {"role": "user", "content": "Create index.html for a top-down racer game"}],
                HARNESS_TOOLS,
            )
            is True
        )
        assert (
            design_craft.is_frontend_tool_turn(
                [sys_msg, {"role": "user", "content": "Build a responsive PricingCard.tsx component in React and Tailwind"}],
                HARNESS_TOOLS,
            )
            is True
        )
        assert (
            design_craft.is_frontend_tool_turn(
                [sys_msg, {"role": "user", "content": "Design a Three.js pagoda scene in pagoda.html"}],
                HARNESS_TOOLS,
            )
            is True
        )

    def test_false_on_python_lru_cache_and_pytest_bash_turns_even_with_noisy_system_prompt(self):
        # External harnesses often mention .tsx/.html in their system prompt — backend turns MUST still be False!
        noisy_sys = {
            "role": "system",
            "content": "You are pi coding harness. Examples of files you might edit: app.py, index.html, View.tsx, styles.css.",
        }
        assert (
            design_craft.is_frontend_tool_turn(
                [noisy_sys, {"role": "user", "content": "Implement a thread-safe Python LRU cache in lru_cache.py with O(1) get/put"}],
                HARNESS_TOOLS,
            )
            is False
        )
        assert (
            design_craft.is_frontend_tool_turn(
                [
                    noisy_sys,
                    {"role": "user", "content": "Fix the failing unit tests in cache.py and run pytest"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "bash", "arguments": json.dumps({"command": "pytest -q"})},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "1 failed in tests/test_cache.py"},
                ],
                HARNESS_TOOLS,
            )
            is False
        )

    def test_false_without_write_tools_or_on_read_only_prompt(self):
        msgs = [{"role": "user", "content": "Create index.html for a cyber_ronin game"}]
        assert design_craft.is_frontend_tool_turn(msgs, None) is False
        assert design_craft.is_frontend_tool_turn(msgs, []) is False
        assert design_craft.is_frontend_tool_turn(msgs, READ_ONLY_TOOLS) is False
        assert (
            design_craft.is_frontend_tool_turn(
                [{"role": "user", "content": "Explain how index.html works without changing anything"}],
                HARNESS_TOOLS,
            )
            is False
        )


class TestVisualJudgeAndToolSwarmIntegration:
    def test_visual_pairwise_judge_includes_anti_ai_slop_rubric(self):
        async def _run() -> None:
            seen_sys: list[str] = []
            render_ok = VisualRenderResult(
                ok=True,
                png_b64=base64.b64encode(b"JPEG_BYTES").decode("ascii"),
                mime="image/jpeg",
                is_blank=False,
                color_std=28.0,
                dom_summary="canvas=1 svg=0 controls=2 | text: Score 100",
            )

            async def _fake_backend(payload: dict[str, Any]) -> dict[str, Any]:
                seen_sys.append(payload["messages"][0]["content"])
                return {
                    "choices": [{"message": {"content": "A"}}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 2, "total_tokens": 502},
                }

            res = await visual_pairwise_judge(
                _fake_backend,
                "qwen-vl-mock",
                "Create a cyber_ronin 2.5D game",
                {"code": "<html><body><canvas></canvas></body></html>", "render": render_ok, "kind": "web_app"},
                {"code": "<html><body><canvas></canvas></body></html>", "render": render_ok, "kind": "web_app"},
            )
            assert res["method"] == "vision_symmetric"
            assert len(seen_sys) == 2
            for sp in seen_sys:
                assert "Visual Craft & Anti-AI-Slop Rubric:" in sp
                assert "PMREMGenerator" in sp
                assert "sprite-stacked" in sp

        asyncio.run(_run())

    def test_tool_swarm_injects_shared_prefix_on_frontend_and_zero_change_on_backend(self):
        async def _run() -> None:
            seen_fe_bodies: list[dict[str, Any]] = []

            async def _fake_fe_chat(sub: dict[str, Any]) -> dict[str, Any]:
                seen_fe_bodies.append(copy.deepcopy(sub))
                html_doc = "<!doctype html><html><body><canvas id='c'></canvas><script>const x = 1;</script></body></html>"
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps({"path": "index.html", "content": html_doc}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 320, "completion_tokens": 45, "total_tokens": 365},
                }

            proxy = SimpleNamespace(
                backend_model="mock-inkling",
                resolved_engine="splash",
                stats=SimpleNamespace(death_spiral_rescues=0, invalid_tool_calls_rejected=0),
                _backend_chat=_fake_fe_chat,
            )

            async def _noop_progress(_msg: str) -> None:
                return None

            fe_body = {
                "model": "apex-swarm-auto",
                "tools": HARNESS_TOOLS,
                "messages": [
                    {"role": "system", "content": "You are a coding harness."},
                    {"role": "user", "content": "Create index.html for a cyber_ronin top-down arena game"},
                ],
            }
            orig_fe_messages = copy.deepcopy(fe_body["messages"])

            await tool_swarm.run_tool_swarm(proxy, fe_body, lanes=3, on_progress=_noop_progress)
            # Caller input dict must never be mutated in-place
            assert fe_body["messages"] == orig_fe_messages
            assert len(seen_fe_bodies) >= 2
            # Every lane shares 100% byte-identical messages (Zero-Copy KV prefix preserved!)
            first_msgs = seen_fe_bodies[0]["messages"]
            assert design_craft.CRAFT_HINT_HEADER in first_msgs[0]["content"]
            assert "sliceStep = 0.55 * scale" in first_msgs[0]["content"]
            for lane_body in seen_fe_bodies[1:]:
                assert lane_body["messages"] == first_msgs

            # Backend Python turn -> ZERO change to messages!
            seen_be_bodies: list[dict[str, Any]] = []

            async def _fake_be_chat(sub: dict[str, Any]) -> dict[str, Any]:
                seen_be_bodies.append(copy.deepcopy(sub))
                return {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc_py",
                                        "type": "function",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps({"path": "lru.py", "content": "class LRUCache:\n    pass\n"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 25, "total_tokens": 205},
                }

            proxy._backend_chat = _fake_be_chat
            be_body = {
                "model": "apex-swarm-auto",
                "tools": HARNESS_TOOLS,
                "messages": [
                    {"role": "system", "content": "You are a coding harness. Examples: index.html, App.tsx."},
                    {"role": "user", "content": "Implement a Python LRU cache in lru.py and run pytest"},
                ],
            }
            orig_be_messages = copy.deepcopy(be_body["messages"])
            await tool_swarm.run_tool_swarm(proxy, be_body, lanes=3, on_progress=_noop_progress)
            assert len(seen_be_bodies) >= 2
            for lane_body in seen_be_bodies:
                assert lane_body["messages"] == orig_be_messages
                assert design_craft.CRAFT_HINT_HEADER not in lane_body["messages"][0]["content"]

        asyncio.run(_run())
