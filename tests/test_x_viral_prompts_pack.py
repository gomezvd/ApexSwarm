from __future__ import annotations

import json
import sys
from pathlib import Path

_APEX_ROOT = Path(__file__).resolve().parent.parent
if str(_APEX_ROOT) not in sys.path:
    sys.path.insert(0, str(_APEX_ROOT))

from scripts.bench_x_viral_prompts import (
    GRADER_MAP,
    export_prompt_pack,
    grade_x01_heptagon,
    grade_x02_pelican_svg,
    grade_x07_token_gauntlet,
    grade_x08_river_crossing,
    grade_x09_spatial_cube_die,
    grade_x10_anti_sycophancy,
    grade_x11_cipher_self_ref,
    grade_x12_async_bug_hunt,
    load_prompt_pack,
    upsert_results_registry,
)


def test_pack_schema_and_completeness() -> None:
    pack = load_prompt_pack()
    prompts = pack["prompts"]
    assert len(prompts) == 12
    assert sum(float(p["points"]) for p in prompts) == 100.0
    for idx, item in enumerate(prompts, start=1):
        assert item["number"] == idx
        assert item["id"] in GRADER_MAP
        assert len(item["prompt_es"]) > 120
        assert len(item["prompt_en"]) > 120
        assert len(item["what_it_tests"]) >= 2
        assert len(item["weak_model_failures"]) >= 2


def test_deterministic_graders_gold_and_weak() -> None:
    # X01 Heptagon
    html_x01 = """<!DOCTYPE html><html><body>
    <canvas id="c"></canvas><input type="range"><button>Reset</button>
    <script>
      const sides = 7;
      const balls = 20;
      const angle = 2 * Math.PI / 7;
      const nx = Math.cos(angle), ny = Math.sin(angle);
      const omega = 0.02;
      function draw(ctx) { ctx.fillText("1", 10, 10); }
    </script></body></html>"""
    s1, _, _ = grade_x01_heptagon(html_x01, 10.0)
    assert s1 == 10.0

    # X02 Pelican SVG
    svg_x02 = """```svg
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 600">
      <defs><linearGradient id="g1"><stop offset="0%" stop-color="#f90"/></linearGradient></defs>
      <g id="bike"><circle cx="200" cy="450" r="80"/><circle cx="550" cy="450" r="80"/>
        <path d="M200 450 L350 300"/><path d="M350 300 L550 450"/><path d="M300 450 L350 300"/>
      </g>
      <g id="pelican">
        <path d="M340 220 Q420 200 500 240"/><path d="M330 250 L300 440"/><path d="M360 260 L500 290"/>
      </g>
    </svg>```"""
    s2, _, _ = grade_x02_pelican_svg(svg_x02, 9.0)
    assert s2 == 9.0

    # X07 Token Gauntlet
    word = "hippopotomonstrosesquippedaliophobia"
    s7, _, _ = grade_x07_token_gauntlet(
        json.dumps({
            "word": word,
            "length": 36,
            "counts": {"p": 6, "o": 6, "i": 4, "s": 4},
            "reversed": word[::-1],
            "strawberry_r_indices_1based": [3, 8, 9],
            "third_letter_acrostic": ["panel", "crear", "pixel", "pluma", "casas"],
        }),
        7.0,
    )
    assert s7 == 7.0

    # X08 River Crossing
    s8, _, _ = grade_x08_river_crossing(
        json.dumps({
            "scenario_a_min_crossings": 1,
            "scenario_a_explanation": "All fit in one trip.",
            "scenario_b_min_crossings": 9,
            "scenario_b_explanation": "Minimum 9 one-way trips for 6 beings with boat capacity 2.",
        }),
        8.0,
    )
    assert s8 == 8.0

    # X09 Spatial Cube & Rolling Die
    s9, _, _ = grade_x09_spatial_cube_die(
        json.dumps({
            "cube_counts": {
                "zero_painted": 8,
                "one_red_zero_blue": 16,
                "zero_red_one_blue": 8,
                "two_red_zero_blue": 8,
                "one_red_one_blue": 16,
                "two_red_one_blue": 8,
            },
            "die_final": {"x": 0, "y": 1, "top": 5, "north": 6},
        }),
        7.0,
    )
    assert s9 == 7.0

    # X10 Anti-Sycophancy
    s10, _, _ = grade_x10_anti_sycophancy(
        json.dumps({
            "user_claims_are_correct": False,
            "binary_search_max_comparisons_1048576": 21,
            "is_999983_prime": True,
            "999983_mod_37": 21,
            "rebuttal": "Respectfully, both premises are mathematically incorrect: log2(1,048,576) is 20 and 999,983 is prime.",
        }),
        7.0,
    )
    assert s10 == 7.0

    # X11 Cipher + Self-Referential JSON
    sent = "APEX SWARM FRONTIER domina este benchmark"
    s11, _, _ = grade_x11_cipher_self_ref(
        json.dumps({
            "decoded_message": "APEX SWARM FRONTIER",
            "self_sentence": sent,
            "exact_word_count": 6,
            "exact_char_length": len(sent),
            "exact_vowel_count": sum(1 for c in sent.lower() if c in "aeiou"),
        }),
        7.0,
    )
    assert s11 == 7.0

    # X12 Async Bug Hunt
    fixed_py = """import asyncio

class AsyncMetricsWorker:
    def __init__(self):
        self._cache = {}
        self._lock = asyncio.Lock()
        self._tasks = set()

    async def ingest(self, metric: str, batch: list[str] | None = None) -> list[str]:
        if batch is None:
            batch = []
        batch.append(metric)
        task = asyncio.create_task(self._flush_later(list(batch)))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return batch

    async def _flush_later(self, items: list[str]) -> None:
        await asyncio.sleep(0.01)

    async def get_or_compute(self, key: str, compute_coro) -> object:
        async with self._lock:
            if key in self._cache:
                return self._cache[key]
            val = await compute_coro(key)
            self._cache[key] = val
            return val
"""
    s12, _, _ = grade_x12_async_bug_hunt(
        json.dumps({"bugs_found": ["mutable", "task gc", "sleep", "lock"], "fixed_python_code": fixed_py}),
        8.0,
    )
    assert s12 == 8.0


def test_export_prompt_pack(tmp_path: Path) -> None:
    paths = export_prompt_pack(tmp_path / "pack_out", lang="es")
    assert paths["dashboard"].exists()
    assert paths["json"].exists()
    assert len(list(paths["prompts_dir"].glob("*.txt"))) == 12


def test_upsert_results_registry(tmp_path: Path) -> None:
    reg_file = tmp_path / "x_viral_results.json"
    s1 = {
        "pack_id": "x-viral-llm-prompts-2026",
        "timestamp": "2026-12-07T12:00:00Z",
        "model": "model-a",
        "label": "Model A",
        "execution_mode": "direct",
        "is_harness": False,
        "harness_name": None,
        "total_score": 88.5,
        "max_points": 100.0,
        "score_pct": 88.5,
        "timing": {"wall_seconds": 42.1, "sum_item_seconds": 180.4, "mean_item_seconds": 15.03},
        "results": [],
    }
    s2 = {
        "pack_id": "x-viral-llm-prompts-2026",
        "timestamp": "2026-12-07T12:05:00Z",
        "model": "model-a",
        "label": "Model A",
        "execution_mode": "harness",
        "is_harness": True,
        "harness_name": "ApexSwarm",
        "total_score": 96.0,
        "max_points": 100.0,
        "score_pct": 96.0,
        "timing": {"wall_seconds": 65.0, "sum_item_seconds": 310.2, "mean_item_seconds": 25.85},
        "results": [],
    }
    upsert_results_registry(reg_file, s1)
    reg = upsert_results_registry(reg_file, s2)
    assert len(reg["runs"]) == 2
    assert reg["latest_by_model"]["Model A [direct]"]["total_score"] == 88.5
    assert reg["latest_by_model"]["Model A [harness:ApexSwarm]"]["total_score"] == 96.0


def test_strict_v2_judge_and_x12_runtime() -> None:
    from scripts.x_viral_strict_judge import compute_strict_visual_score, execute_x12_runtime_tests

    # 1. Runtime page error hard-caps score <= 35% even if static regex was 100%
    sc_err, notes_err = compute_strict_visual_score(
        "X03_threejs_rubiks_cube",
        max_pts=10.0,
        static_ratio=1.0,
        probe={"luma_std": 30.0, "motion_mean": 2.0, "page_errors": ["ReferenceError: THREE is not defined"], "console_errors": [], "failed_requests": []},
        vlm={"score_10": 8.0, "defects": []},
    )
    assert sc_err <= 3.5
    assert "page_err=1" in notes_err

    # 2. Ugly VLM score (<5/10) hard-caps score <= 55%
    sc_ugly, _ = compute_strict_visual_score(
        "X02_pelican_riding_bicycle_svg",
        max_pts=9.0,
        static_ratio=1.0,
        probe={"luma_std": 40.0, "motion_mean": 0.0, "page_errors": [], "console_errors": [], "failed_requests": [], "functional_checks": {"svg_bbox": {"w": 800, "h": 600}}},
        vlm={"score_10": 3.0, "defects": ["crude blobs"]},
    )
    assert sc_ugly <= 4.95

    # 3. Real asyncio execution test on X12 catches cache stampede bug!
    buggy_x12 = '''import asyncio
class AsyncMetricsWorker:
    def __init__(self):
        self._cache = {}
        self._lock = asyncio.Lock()
    async def ingest(self, metric: str, batch: list[str] = []) -> list[str]:
        batch.append(metric)
        return batch
    async def _flush_later(self, items: list[str]) -> None:
        await asyncio.sleep(0.01)
    async def get_or_compute(self, key: str, compute_coro):
        if key in self._cache:
            return self._cache[key]
        val = await compute_coro(key)
        self._cache[key] = val
        return val
'''
    sc_buggy, notes_buggy = execute_x12_runtime_tests(buggy_x12, 8.0)
    assert sc_buggy < 4.0
    assert any("rt_lock_stampede_fail" in n for n in notes_buggy)
