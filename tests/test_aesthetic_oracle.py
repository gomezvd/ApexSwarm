"""Deterministic CPU unit tests for the 4-Layer Artistic Taste Oracle (`inkling_lab.aesthetic_oracle`)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from inkling_lab.aesthetic_oracle import (  # noqa: E402
    DEFAULT_EMPIRICAL_PRIORS_PATH,
    FEATURE_NAMES,
    PUBLIC_TASTE_PRIORS,
    AestheticReport,
    ArtifactKind,
    PersonalTasteOracle,
    apca_contrast_lc,
    build_vgr_binary_checklist,
    compute_length_penalty,
    detect_artifact_kind,
    evaluate_prose_aesthetics,
    evaluate_vgr_binary,
    evaluate_visual_code_aesthetics,
    extract_feature_vector,
    get_public_taste_prior,
    is_aesthetic_oracle_enabled,
    list_public_taste_priors,
    load_empirical_public_priors,
    parse_vgr_json_response,
    rgb_to_oklch,
    score_artifact,
    wcag_contrast_ratio,
)

# ---------------------------------------------------------------------------
# Sample Fixtures
# ---------------------------------------------------------------------------

HUMAN_CRISP_PROSE = """Rain clicked on the zinc roof at 04:15. Nobody in the shipyard woke for rain anymore.

By dawn, Marta had sanded two oak ribs down to bare grain, wiping sawdust from her wrists with an oily rag. A cold wind came off the estuary, smelling of diesel, wet salt, and rust. She checked the brass plumb line twice. Three millimeters off at the sternpost meant forty liters of bilge water by November, and winter on the Cantabrian coast forgives nothing.

The welding crew arrived late with lukewarm coffee in dented thermoses. One lit a cigarette behind the crane cab; another chalked 14.2m along the keel plate without saying a word. Outside the drydock gate, gulls argued over a crate of ice."""

AI_SLOP_BILINGUAL_PROSE = """In today's fast-paced world, we must delve into the rich tapestry of artificial intelligence. It's not just a tool, it's a pivotal beacon of innovation in an ever-evolving landscape. This intricate realm underscores a testament to human ingenuity and multifaceted synergy.

Cabe destacar que, en última instancia, esta tecnología no solo redefine el panorama actual sino también teje un tapiz de posibilidades holísticas. Sin duda alguna, desempeña un papel fundamental en el dinámico mundo moderno. In conclusion, as we move forward, this serves as a poignant reminder that together we can unlock a vibrant future."""

MONOTONE_AI_PLATEAU_PROSE = (
    "Every afternoon the regional weather bureau collects barometric readings from coastal stations across the northern shoreline today. "
    "Engineers inspect each calibrated pressure gauge carefully before logging the hourly values into the central ledger archive. "
    "Dispatchers review the incoming wind reports calmly while updating the maritime advisory board for harbor pilots ashore. "
    "Captains study those updated forecast charts closely whenever winter fronts approach the narrow breakwater entrance channel. "
    "Mechanics verify the backup generator batteries routinely so that emergency radio beacons remain active through heavy squalls."
)

VARIED_CADENCE_PROSE = (
    "Storms hit fast. One minute the breakwater sits flat as pewter; ten minutes later whitecaps slam the concrete pier and rattle every shutter along the quay. "
    "Pilots hate that turn. "
    "Before the barometer drops another four hectopascals, harbor dispatchers pull the buoy telemetry, call the tug crews out of the canteen, and lock the outer floodgate on schedule. "
    "Silence follows."
)

GOOD_HTML_UI = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Cantabrian Tide Ledger</title>
  <style>
    :root {
      --bg: #fafaf7;
      --surface: #ffffff;
      --ink: #141414;
      --muted: #4b5563;
      --accent: #0f766e;
      --border: #e5e7eb;
    }
    body {
      background-color: var(--bg);
      color: var(--ink);
      font-family: "Inter", system-ui, sans-serif;
      font-size: 16px;
      line-height: 1.55;
      margin: 0;
      padding: 32px;
    }
    .shell {
      max-width: 960px;
      margin: 0 auto;
      display: grid;
      gap: 24px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
    }
    h1 { font-size: 2.5rem; margin: 0; color: var(--ink); }
    h2 { font-size: 1.4rem; margin: 0 0 8px 0; color: var(--ink); }
    .cards { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
    .card {
      background: var(--surface);
      padding: 24px;
      border-radius: 12px;
      border: 1px solid var(--border);
      box-shadow: 0 2px 10px rgba(0, 0, 0, 0.06);
    }
    .cta {
      background: var(--accent);
      color: #ffffff;
      padding: 10px 18px;
      border-radius: 8px;
      border: none;
    }
    .meta { color: var(--muted); font-size: 0.9rem; }
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <h1>Cantabrian Tide Ledger</h1>
      <button class="cta">Inspect Buoy 04</button>
    </header>
    <main class="cards">
      <section class="card">
        <h2>Morning Swell</h2>
        <p>Measured 1.8m at 11s period off Santander harbor mouth.</p>
        <p class="meta">Updated 06:15 UTC</p>
      </section>
      <section class="card">
        <h2>Barometric Drop</h2>
        <p>Pressure fell 6 hPa between 03:00 and 06:30 UTC.</p>
        <p class="meta">Station ES-SDR-04</p>
      </section>
    </main>
    <footer><p class="meta">Coastal Telemetry Network</p></footer>
  </div>
</body>
</html>"""

BAD_HTML_UI = """<!doctype html>
<html>
<head>
<style>
  body { background: #888888; color: #959595; font-size: 16px; }
  h1 { font-size: 17px; color: #ff0000; background: #00ff00; }
  .a { color: #0000ff; } .b { color: #ff00ff; } .c { color: #ffff00; }
  .d { color: #00ffff; } .e { color: #ff6600; } .f { color: #9900cc; }
</style>
</head>
<body>
  <h1>Delve into the vibrant tapestry</h1>
  <p>Low contrast grey text in an ever-evolving landscape.</p>
</body>
</html>"""

GOOD_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 600">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#1e293b"/>
    </linearGradient>
    <radialGradient id="sun" cx="50%" cy="40%" r="40%">
      <stop offset="0%" stop-color="#f59e0b"/>
      <stop offset="100%" stop-color="#b45309"/>
    </radialGradient>
    <filter id="glow"><feGaussianBlur stdDeviation="4"/></filter>
  </defs>
  <g id="background">
    <rect width="800" height="600" fill="url(#sky)"/>
    <circle cx="400" cy="215" r="70" fill="url(#sun)" filter="url(#glow)"/>
  </g>
  <g id="midground">
    <g id="hills">
      <path d="M0,420 C160,310 290,340 420,380 C560,420 670,290 800,360 L800,600 L0,600 Z" fill="#334155"/>
      <path d="M0,470 Q220,390 420,450 T800,440 L800,600 L0,600 Z" fill="#1e293b"/>
    </g>
  </g>
  <g id="foreground">
    <path d="M120,520 C180,460 260,460 320,520 Z" fill="#0f172a"/>
    <path d="M480,530 C540,470 620,470 680,530 Z" fill="#0f172a"/>
    <rect x="360" y="390" width="80" height="120" fill="#e2e8f0"/>
    <polygon points="350,390 400,340 450,390" fill="#f59e0b"/>
    <circle cx="400" cy="430" r="10" fill="#0f172a"/>
    <line x1="360" y1="510" x2="440" y2="510" stroke="#f8fafc" stroke-width="3"/>
    <text x="400" y="565" text-anchor="middle" font-size="24" fill="#f8fafc">Harbor Light</text>
  </g>
</svg>"""

BAD_SVG_STUB = '<svg><rect width="10" height="10" fill="#888"/></svg>'

GOOD_ARCHITECTURE_DOC = """# Multi-Region Ledger Architecture

## 1. SLOs and Capacity Budget
- Write path p99 latency <= 45 ms across 3 availability zones at 18,000 RPS.
- RPO = 0 for committed ledger entries; RTO <= 90 s on full-region failover.
- WAL segments flush to NVMe ring buffer in 4 MB batches with CRC32C checksums.

## 2. Consensus & Sharding Trade-offs
| Component | Strategy | Failure Mode | Mitigation |
| --- | --- | --- | --- |
| Shard Raft Group | 5 replicas across 3 regions | 1 region dark | Quorum survives (3/5) |
| Edge API | Idempotency key TTL 24h | Client retry storm | Token-bucket backpressure |

## 3. Rollout & Observability
Canary 2% traffic for 30 min; abort automatically if p99 > 60 ms or error rate > 0.1%."""


# ---------------------------------------------------------------------------
# 1. Public Contracts, Env Flag & Artifact Detection
# ---------------------------------------------------------------------------

def test_public_feature_basis_and_priors_contract() -> None:
    assert len(FEATURE_NAMES) == 16
    assert len(set(FEATURE_NAMES)) == 16
    expected_priors = {
        "balanced_craft",
        "editorial_swiss",
        "vivid_expressive",
        "literary_antislop",
        "technical_precision",
        "3d_museum_craft",
    }
    assert set(PUBLIC_TASTE_PRIORS.keys()) == expected_priors
    for name, vec in PUBLIC_TASTE_PRIORS.items():
        assert set(vec.keys()) == set(FEATURE_NAMES), f"Prior {name} missing features"
        norm = math.sqrt(sum(v * v for v in vec.values()))
        assert 1.1 <= norm <= 1.3


def test_env_flag_default_and_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APEX_AESTHETIC_ORACLE", raising=False)
    assert is_aesthetic_oracle_enabled() is False
    for truthy in ("1", "true", "TRUE", "yes", "On"):
        monkeypatch.setenv("APEX_AESTHETIC_ORACLE", truthy)
        assert is_aesthetic_oracle_enabled() is True
    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("APEX_AESTHETIC_ORACLE", falsy)
        assert is_aesthetic_oracle_enabled() is False


def test_detect_artifact_kind_all_domains() -> None:
    assert detect_artifact_kind(GOOD_SVG) == ArtifactKind.SVG
    assert detect_artifact_kind(f"```svg\n{GOOD_SVG}\n```") == ArtifactKind.SVG
    assert detect_artifact_kind(GOOD_HTML_UI) == ArtifactKind.HTML_UI
    # HTML with embedded inline SVG must stay HTML_UI
    html_with_svg = GOOD_HTML_UI.replace("</footer>", "<svg viewBox='0 0 10 10'><circle r='4'/></svg></footer>")
    assert detect_artifact_kind(html_with_svg) == ArtifactKind.HTML_UI
    assert detect_artifact_kind(GOOD_ARCHITECTURE_DOC) == ArtifactKind.ARCHITECTURE
    assert detect_artifact_kind(HUMAN_CRISP_PROSE) == ArtifactKind.PROSE


# ---------------------------------------------------------------------------
# 2. Layer 1A: Exact OKLCH, WCAG 2.1 & APCA Contrast Math
# ---------------------------------------------------------------------------

def test_oklch_conversion_reference_accuracy() -> None:
    lw, cw, hw = rgb_to_oklch(255, 255, 255)
    assert lw == pytest.approx(1.0, abs=1e-4)
    assert cw == pytest.approx(0.0, abs=1e-4)
    assert hw == 0.0

    lb, cb, hb = rgb_to_oklch(0, 0, 0)
    assert (lb, cb, hb) == (0.0, 0.0, 0.0)

    # Björn Ottosson canonical Oklab/OKLCH reference values for sRGB primaries
    lr, cr, hr = rgb_to_oklch(255, 0, 0)
    assert lr == pytest.approx(0.62796, abs=1e-3)
    assert cr == pytest.approx(0.25768, abs=1e-3)
    assert hr == pytest.approx(29.23, abs=0.2)

    lg, cg, hg = rgb_to_oklch(0, 255, 0)
    assert lg == pytest.approx(0.86644, abs=1e-3)
    assert cg == pytest.approx(0.29483, abs=1e-3)
    assert hg == pytest.approx(142.50, abs=0.2)

    lbl, cbl, hbl = rgb_to_oklch(0, 0, 255)
    assert lbl == pytest.approx(0.45201, abs=1e-3)
    assert cbl == pytest.approx(0.31321, abs=1e-3)
    assert hbl == pytest.approx(264.05, abs=0.2)


def test_wcag_and_apca_contrast_accuracy() -> None:
    # WCAG 2.1 canonical checks
    assert wcag_contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0, abs=1e-3)
    assert wcag_contrast_ratio((255, 255, 255), (0, 0, 0)) == pytest.approx(21.0, abs=1e-3)
    assert wcag_contrast_ratio((120, 120, 120), (120, 120, 120)) == pytest.approx(1.0, abs=1e-6)
    # AA 4.5 boundary: #767676 passes, #777777 fails on white
    assert wcag_contrast_ratio((0x76, 0x76, 0x76), (255, 255, 255)) >= 4.5
    assert wcag_contrast_ratio((0x77, 0x77, 0x77), (255, 255, 255)) < 4.5
    assert wcag_contrast_ratio((136, 136, 136), (153, 153, 153)) < 1.35

    # APCA-W3 0.0.98G-4g canonical polarity-aware checks
    lc_bow = apca_contrast_lc((0, 0, 0), (255, 255, 255))
    lc_wob = apca_contrast_lc((255, 255, 255), (0, 0, 0))
    lc_low = apca_contrast_lc((136, 136, 136), (153, 153, 153))
    assert lc_bow == pytest.approx(106.04, abs=0.5)
    assert lc_wob == pytest.approx(-107.88, abs=0.5)
    assert abs(lc_low) < 15.0


# ---------------------------------------------------------------------------
# 3. Layer 1B: Prose & Architecture Aesthetics
# ---------------------------------------------------------------------------

def test_prose_anti_slop_en_es_beats_cliches() -> None:
    rep_human = evaluate_prose_aesthetics(HUMAN_CRISP_PROSE)
    rep_slop = evaluate_prose_aesthetics(AI_SLOP_BILINGUAL_PROSE)

    assert rep_human.kind == ArtifactKind.PROSE
    assert rep_slop.kind == ArtifactKind.PROSE
    assert rep_human.slop_hits == []
    # Must catch both EN and ES AI-slop hits
    slop_joined = " | ".join(rep_slop.slop_hits).lower()
    for expected in ("tapestry", "delve", "beacon", "testament", "cabe destacar", "última instancia", "tapiz"):
        assert expected in slop_joined, f"Missing expected slop token: {expected} in {rep_slop.slop_hits}"
    assert rep_human.channels["anti_slop"] > 0.9
    assert rep_slop.channels["anti_slop"] < 0.2
    assert rep_human.overall_score > rep_slop.overall_score + 3.0
    assert set(rep_human.feature_vector.keys()) == set(FEATURE_NAMES)
    assert all(-1.0 <= v <= 1.0 for v in rep_human.feature_vector.values())
    assert all(0.0 <= v <= 1.0 for v in rep_human.channels.values())


def test_prose_cadence_variance_penalizes_ai_plateau() -> None:
    rep_mono = evaluate_prose_aesthetics(MONOTONE_AI_PLATEAU_PROSE)
    rep_varied = evaluate_prose_aesthetics(VARIED_CADENCE_PROSE)

    assert rep_mono.metrics["ai_plateau_ratio"] >= 0.8
    assert rep_mono.metrics["sent_len_std"] < 3.0
    assert rep_varied.metrics["sent_len_std"] > rep_mono.metrics["sent_len_std"] + 4.0
    assert rep_varied.channels["cadence"] > rep_mono.channels["cadence"] + 0.35


def test_prose_wundt_compression_surprisal_and_length_bloat() -> None:
    repetitive = ("The system works well and handles tasks smoothly. " * 25).strip()
    rep_repeat = evaluate_prose_aesthetics(repetitive)
    rep_human = evaluate_prose_aesthetics(HUMAN_CRISP_PROSE)
    assert rep_repeat.metrics["zlib_ratio"] < 0.25
    assert rep_human.channels["wundt"] > rep_repeat.channels["wundt"] + 0.35
    assert rep_human.channels["lexical"] > rep_repeat.channels["lexical"] + 0.30

    # Length-disentanglement bloat check
    rep_bloated = evaluate_prose_aesthetics(HUMAN_CRISP_PROSE, reference_len=200)
    assert "length_bloat" in rep_bloated.hard_fails
    assert rep_bloated.channels["conciseness"] < rep_human.channels["conciseness"]
    assert rep_bloated.overall_score < rep_human.overall_score

    # Token logprobs surprisal arc integration
    dynamic_logprobs = [-0.4, -1.8, -3.2, -0.7, -2.5, -4.1, -1.1, -2.9, -0.6, -2.1, -3.5, -0.9]
    flat_logprobs = [-0.05] * 12
    rep_dyn = evaluate_prose_aesthetics(HUMAN_CRISP_PROSE, token_logprobs=dynamic_logprobs)
    rep_flat = evaluate_prose_aesthetics(HUMAN_CRISP_PROSE, token_logprobs=flat_logprobs)
    assert "surprisal_arc_score" in rep_dyn.metrics
    assert rep_dyn.metrics["surprisal_arc_score"] > rep_flat.metrics["surprisal_arc_score"] + 0.35


def test_architecture_scoring_and_prompt_summary_bounds() -> None:
    rep_arch = score_artifact(GOOD_ARCHITECTURE_DOC)
    assert rep_arch.kind == ArtifactKind.ARCHITECTURE
    assert rep_arch.overall_score >= 7.0
    summary = rep_arch.to_prompt_summary(max_chars=180)
    assert len(summary) <= 180
    assert "architecture" in summary


# ---------------------------------------------------------------------------
# 4. Layer 1C: Visual HTML UI, SVG & Synthetic Pillow Screenshot
# ---------------------------------------------------------------------------

def test_visual_html_and_svg_scoring() -> None:
    rep_good_svg = evaluate_visual_code_aesthetics(GOOD_SVG)
    rep_bad_svg = evaluate_visual_code_aesthetics(BAD_SVG_STUB)
    assert rep_good_svg.kind == ArtifactKind.SVG
    assert rep_good_svg.hard_fails == []
    assert rep_good_svg.metrics["svg_g_depth"] >= 2
    assert rep_good_svg.metrics["svg_defs_count"] >= 3
    assert rep_good_svg.metrics["contrast_pair_count"] >= 1
    assert "svg_empty_viewbox" in rep_bad_svg.hard_fails
    assert "degenerate_stub" in rep_bad_svg.hard_fails
    assert rep_good_svg.overall_score > rep_bad_svg.overall_score + 5.0

    rep_good_html = evaluate_visual_code_aesthetics(GOOD_HTML_UI)
    rep_bad_html = evaluate_visual_code_aesthetics(BAD_HTML_UI)
    assert rep_good_html.kind == ArtifactKind.HTML_UI
    assert rep_good_html.hard_fails == []
    assert rep_good_html.metrics["css_token_count"] >= 5
    assert rep_good_html.metrics["h1_body_ratio"] >= 2.0
    assert "wcag_contrast_fail" in rep_bad_html.hard_fails
    assert rep_bad_html.metrics["distinct_hue_families"] >= 5
    assert rep_good_html.overall_score > rep_bad_html.overall_score + 5.0


def test_visual_screenshot_analysis_with_synthetic_pillow_images(tmp_path: Path) -> None:
    PIL_Image = pytest.importorskip("PIL.Image")
    PIL_Draw = pytest.importorskip("PIL.ImageDraw")

    # 1. Balanced symmetric editorial layout screenshot
    good_png = tmp_path / "balanced.png"
    img = PIL_Image.new("RGB", (320, 240), (250, 250, 247))
    draw = PIL_Draw.Draw(img)
    draw.rectangle([24, 18, 296, 56], fill=(20, 20, 20))
    draw.rectangle([24, 74, 152, 210], fill=(15, 118, 110))
    draw.rectangle([168, 74, 296, 210], fill=(30, 41, 59))
    img.save(good_png, format="PNG")

    # 2. Blank solid screenshot
    blank_png = tmp_path / "blank.png"
    PIL_Image.new("RGB", (320, 240), (250, 250, 247)).save(blank_png, format="PNG")

    rep_balanced = evaluate_visual_code_aesthetics(GOOD_HTML_UI, screenshot_path=str(good_png))
    rep_blank = evaluate_visual_code_aesthetics(GOOD_HTML_UI, screenshot_path=str(blank_png))

    assert "img_whitespace_ratio" in rep_balanced.metrics
    assert "img_quadrant_symmetry" in rep_balanced.metrics
    assert 0.20 <= rep_balanced.metrics["img_whitespace_ratio"] <= 0.75
    assert rep_balanced.metrics["img_quadrant_symmetry"] >= 0.75
    assert "blank_screenshot" not in rep_balanced.hard_fails

    assert "blank_screenshot" in rep_blank.hard_fails
    assert rep_balanced.overall_score > rep_blank.overall_score + 3.0

    # Missing screenshot path gracefully falls back
    rep_missing = evaluate_visual_code_aesthetics(GOOD_HTML_UI, screenshot_path=str(tmp_path / "nope.png"))
    assert "img_whitespace_ratio" not in rep_missing.metrics
    assert rep_missing.overall_score > 7.0


# ---------------------------------------------------------------------------
# 5. Layer 2: Visual Graph Rubrics (VGR Binary Checklists & Async Judge)
# ---------------------------------------------------------------------------

def test_vgr_checklist_and_robust_json_parsing() -> None:
    for kind in (ArtifactKind.PROSE, ArtifactKind.HTML_UI, ArtifactKind.SVG, ArtifactKind.ARCHITECTURE, ArtifactKind.AUTO):
        cl = build_vgr_binary_checklist(kind, "Design a minimal dark dashboard UI with crisp metrics")
        assert len(cl) == 12
        assert len({item["id"] for item in cl}) == 12
        for item in cl:
            assert set(item.keys()) == {"id", "channel", "question"}
            assert item["question"].endswith("?")

    cl_ui = build_vgr_binary_checklist(ArtifactKind.HTML_UI, "Minimal editorial tide dashboard")
    fenced = (
        "Here is my audit:\n```json\n"
        + json.dumps(
            {
                "checks": [
                    {
                        "id": f"VGR{i:02d}",
                        "pass": (i <= 9),
                        "reason": "ok" if i <= 9 else "needs polish",
                    }
                    for i in range(1, 13)
                ]
            }
        )
        + "\n```"
    )
    parsed = parse_vgr_json_response(fenced, cl_ui)
    assert parsed["parse_ok"] is True
    assert parsed["passed_count"] == 9
    assert parsed["total_count"] == 12
    assert parsed["pass_rate"] == pytest.approx(0.75)
    assert len(parsed["failed_checks"]) == 3
    assert parsed["failed_checks"][0]["id"] == "VGR10"

    # Regex fallback when model emits non-JSON plain lines
    plain_fallback = "\n".join(f"VGR{i:02d}: {'YES' if i % 2 == 0 else 'NO'}" for i in range(1, 13))
    parsed_fb = parse_vgr_json_response(plain_fallback, cl_ui)
    assert parsed_fb["parse_ok"] is True
    assert parsed_fb["passed_count"] == 6
    assert parsed_fb["pass_rate"] == pytest.approx(0.5)


def test_evaluate_vgr_binary_async_mock_text_and_vision() -> None:
    captured_payloads: list[dict[str, Any]] = []

    async def fake_judge_chat(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.append(payload)
        checks = [
            {"id": f"VGR{i:02d}", "pass": i != 12, "reason": "good" if i != 12 else "minor gap"}
            for i in range(1, 13)
        ]
        return {"choices": [{"message": {"content": json.dumps({"checks": checks})}}]}

    res = asyncio.run(
        evaluate_vgr_binary(
            prompt="Build a crisp coastal tide ledger web UI",
            content=GOOD_HTML_UI,
            kind=ArtifactKind.HTML_UI,
            judge_chat=fake_judge_chat,
            judge_model="mock-vision-judge",
            screenshot_b64="iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB",
        )
    )
    assert res["parse_ok"] is True
    assert res["passed_count"] == 11
    assert res["total_count"] == 12
    assert res["pass_rate"] == pytest.approx(11 / 12, abs=1e-3)
    assert len(res["failed_checks"]) == 1
    assert len(captured_payloads) == 1
    sent = captured_payloads[0]
    assert sent["model"] == "mock-vision-judge"
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    user_blocks = sent["messages"][1]["content"]
    assert isinstance(user_blocks, list)
    assert any(b.get("type") == "image_url" and b["image_url"]["url"].startswith("data:image/png;base64,") for b in user_blocks)


# ---------------------------------------------------------------------------
# 6. Layer 3: Anti-Goodharting Length Penalty
# ---------------------------------------------------------------------------

def test_compute_length_penalty_symmetry_and_bounds() -> None:
    assert compute_length_penalty(1000, 1000) == (0.0, 0.0)
    assert compute_length_penalty(1250, 1000, max_ratio=1.25) == (0.0, 0.0)
    assert compute_length_penalty(0, 0) == (0.0, 0.0)

    pa1, pb1 = compute_length_penalty(1600, 1000, max_ratio=1.25)
    pa2, pb2 = compute_length_penalty(2500, 1000, max_ratio=1.25)
    pa3, pb3 = compute_length_penalty(10000, 1000, max_ratio=1.25)
    assert pb1 == pb2 == pb3 == 0.0
    assert 0.0 < pa1 < pa2 < pa3 <= 2.5

    # Exact symmetry
    ra, rb = compute_length_penalty(1000, 2500, max_ratio=1.25)
    assert (ra, rb) == (pb2, pa2)


# ---------------------------------------------------------------------------
# 7. Layer 4: PersonalTasteOracle + Bayesian Public Priors + fit_from_corpus
# ---------------------------------------------------------------------------

def test_zero_shot_bayesian_public_priors_no_cold_start() -> None:
    swiss = PersonalTasteOracle(prior_name="editorial_swiss")
    literary = PersonalTasteOracle(prior_name="literary_antislop")
    vivid = PersonalTasteOracle(prior_name="vivid_expressive")
    tech = PersonalTasteOracle(prior_name="technical_precision")

    assert swiss.num_pairs == 0
    assert literary.num_pairs == 0

    phi_swiss = {k: 0.0 for k in FEATURE_NAMES}
    phi_swiss.update(
        {
            "whitespace_balance": 0.9,
            "typographic_hierarchy": 0.9,
            "palette_restraint": 0.9,
            "conciseness": 0.85,
            "contrast_apca": 0.9,
        }
    )
    phi_literary = {k: 0.0 for k in FEATURE_NAMES}
    phi_literary.update(
        {
            "anti_slop_clean": 0.95,
            "lexical_richness": 0.9,
            "cadence_rhythm": 0.9,
            "wundt_complexity": 0.85,
            "compression_progress": 0.85,
            "originality_signal": 0.9,
        }
    )
    phi_vivid = {k: 0.0 for k in FEATURE_NAMES}
    phi_vivid.update(
        {
            "color_harmony_oklch": 0.95,
            "layer_depth": 0.95,
            "originality_signal": 0.9,
            "cadence_rhythm": 0.85,
        }
    )
    phi_tech = {k: 0.0 for k in FEATURE_NAMES}
    phi_tech.update(
        {
            "structural_clarity": 0.95,
            "concrete_specificity": 0.95,
            "conciseness": 0.9,
            "anti_slop_clean": 0.85,
            "contrast_apca": 0.85,
        }
    )

    # Zero-shot scoring works immediately and prioritizes each archetype's signature dimensions
    assert swiss.score_features(phi_swiss) > swiss.score_features(phi_literary)
    assert swiss.predict_win_prob(phi_swiss, phi_literary) > 0.70

    assert literary.score_features(phi_literary) > literary.score_features(phi_swiss)
    assert literary.predict_win_prob(phi_literary, phi_swiss) > 0.75

    assert vivid.score_features(phi_vivid) > vivid.score_features(phi_tech)
    assert tech.score_features(phi_tech) > tech.score_features(phi_vivid)

    with pytest.raises(ValueError):
        PersonalTasteOracle(prior_name="nonexistent_prior")


def test_map_adaptation_smooth_with_8_to_10_pairs() -> None:
    # Start from vivid_expressive (high layer_depth, low conciseness/restraint)
    # and give 9 observations preferring concise, restrained, flat minimalism.
    oracle = PersonalTasteOracle(prior_name="vivid_expressive")
    prior_snapshot = dict(oracle.prior_weights)
    rng = random.Random(101)

    for i in range(9):
        minimal = {k: rng.uniform(-0.15, 0.15) for k in FEATURE_NAMES}
        minimal.update(
            {
                "conciseness": rng.uniform(0.65, 0.95),
                "palette_restraint": rng.uniform(0.65, 0.95),
                "whitespace_balance": rng.uniform(0.60, 0.90),
                "layer_depth": rng.uniform(-0.85, -0.45),
            }
        )
        ornate = {k: rng.uniform(-0.15, 0.15) for k in FEATURE_NAMES}
        ornate.update(
            {
                "conciseness": rng.uniform(-0.90, -0.55),
                "palette_restraint": rng.uniform(-0.85, -0.50),
                "whitespace_balance": rng.uniform(-0.80, -0.40),
                "layer_depth": rng.uniform(0.60, 0.95),
            }
        )
        oracle.record_preference(minimal, ornate, kind=ArtifactKind.HTML_UI, note=f"p{i}")

    weights = oracle.fit(l2_reg=0.5, steps=250, lr=0.25)
    # Posterior shifted clearly toward user observations without exploding/overfitting
    assert weights["conciseness"] > prior_snapshot["conciseness"] + 0.5
    assert weights["palette_restraint"] > prior_snapshot["palette_restraint"] + 0.5
    assert weights["layer_depth"] < prior_snapshot["layer_depth"] - 0.5
    l2_norm = math.sqrt(sum(v * v for v in weights.values()))
    assert l2_norm < 5.0
    explanation = oracle.explain_taste(top_k=4)
    shifted_names = {k for k, _ in explanation["shifts_from_prior"]}
    assert shifted_names & {"conciseness", "palette_restraint", "layer_depth"}


def test_personal_taste_oracle_20_pairs_accuracy_speed_persistence_and_integration(tmp_path: Path) -> None:
    rng = random.Random(2026)
    # Known synthetic user: strongly prefers minimalist concise high-contrast restrained artifacts
    # over verbose, cluttered, heavy-layer artifacts.
    true_w = {k: 0.0 for k in FEATURE_NAMES}
    true_w.update(
        {
            "conciseness": 2.6,
            "contrast_apca": 2.4,
            "whitespace_balance": 2.2,
            "palette_restraint": 2.0,
            "anti_slop_clean": 1.6,
            "layer_depth": -1.4,
        }
    )

    def sample_candidate() -> dict[str, float]:
        # Correlated realistic aesthetic candidates with random variation across all 16 dims
        style = rng.uniform(-1.0, 1.0)
        vec = {k: max(-1.0, min(1.0, rng.gauss(0.0, 0.45))) for k in FEATURE_NAMES}
        vec["conciseness"] = max(-1.0, min(1.0, 0.7 * style + rng.gauss(0.0, 0.35)))
        vec["contrast_apca"] = max(-1.0, min(1.0, 0.6 * style + rng.gauss(0.0, 0.40)))
        vec["whitespace_balance"] = max(-1.0, min(1.0, 0.65 * style + rng.gauss(0.0, 0.35)))
        vec["palette_restraint"] = max(-1.0, min(1.0, 0.65 * style + rng.gauss(0.0, 0.35)))
        vec["layer_depth"] = max(-1.0, min(1.0, -0.55 * style + rng.gauss(0.0, 0.40)))
        return vec

    def sample_pair() -> tuple[dict[str, float], dict[str, float]]:
        a, b = sample_candidate(), sample_candidate()
        ua = sum(true_w[k] * a[k] for k in FEATURE_NAMES)
        ub = sum(true_w[k] * b[k] for k in FEATURE_NAMES)
        return (a, b) if ua >= ub else (b, a)

    oracle = PersonalTasteOracle(prior_name="balanced_craft")
    for idx in range(20):
        w_feat, l_feat = sample_pair()
        oracle.record_preference(w_feat, l_feat, kind="html_ui", note=f"pair-{idx}")

    t0 = time.perf_counter()
    oracle.fit(l2_reg=0.5, steps=250, lr=0.25)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    assert fit_ms < 20.0, f"Expected MAP fit < 20 ms, got {fit_ms:.2f} ms"

    # Evaluate held-out pairwise accuracy on 100 unseen pairs
    correct = 0
    for _ in range(100):
        w_feat, l_feat = sample_pair()
        if oracle.predict_win_prob(w_feat, l_feat) > 0.5:
            correct += 1
    acc = correct / 100.0
    assert acc >= 0.90, f"Expected >= 90% held-out accuracy from 20 pairs, got {acc:.2%}"

    # Atomic JSON save + reload preserves exact state
    save_file = tmp_path / "personal_taste.json"
    oracle.save(save_file)
    reloaded = PersonalTasteOracle.load(save_file)
    assert reloaded.num_pairs == 20
    assert reloaded.weights == oracle.weights
    assert reloaded.prior_name == "balanced_craft"
    probe_a, probe_b = sample_pair()
    assert reloaded.predict_win_prob(probe_a, probe_b) == pytest.approx(
        oracle.predict_win_prob(probe_a, probe_b), abs=1e-9
    )

    # Integration into score_artifact(..., taste_profile=...)
    base_good = score_artifact(GOOD_HTML_UI)
    with_taste = score_artifact(GOOD_HTML_UI, taste_profile=reloaded)
    assert "taste_score_10" in with_taste.metrics
    assert "taste_blend_alpha" in with_taste.metrics
    assert 0.0 <= with_taste.overall_score <= 10.0

    # With num_pairs < 5, default overall_score stays unchanged unless use_taste_prior=True
    cold = PersonalTasteOracle(prior_name="editorial_swiss")
    with_cold = score_artifact(GOOD_HTML_UI, taste_profile=cold)
    assert with_cold.overall_score == base_good.overall_score
    assert "taste_score_10" in with_cold.metrics
    with_prior_blend = score_artifact(GOOD_HTML_UI, taste_profile=cold, use_taste_prior=True)
    assert "taste_blend_alpha" in with_prior_blend.metrics


def test_fit_from_corpus_produces_empirical_prior_json(tmp_path: Path) -> None:
    corpus_pairs = [
        (HUMAN_CRISP_PROSE, AI_SLOP_BILINGUAL_PROSE),
        (VARIED_CADENCE_PROSE, MONOTONE_AI_PLATEAU_PROSE),
        (
            "Copper wire snapped cleanly at 120 N. We logged the batch number, swapped the die, and resumed at 07:40.",
            "In today's fast-paced world, we delve into the intricate tapestry of manufacturing synergy. It's not just wire, it's a pivotal beacon.",
        ),
        (
            "Salt crusted the brass latch overnight. Two turns with a flat wrench freed the hatch before high tide.",
            "Cabe destacar que, en última instancia, este panorama en constante evolución sirve como testimonio de un tapiz intrincado.",
        ),
        (
            "Snow packed hard along Route 9. Chains went on in six minutes flat while the diesel idled at 900 rpm.",
            "Let's dive in to this multifaceted realm where seamless holistic innovation underscores a testament to progress.",
        ),
        (
            "Her notebook held three sketches, four water temperatures, and one underlined margin note: never trust an uncalibrated thermistor.",
            "In conclusion, as we move forward, it is worth noting that this serves as a poignant reminder in an ever-evolving landscape.",
        ),
    ]
    prior_path = tmp_path / "empirical_lit_prior.json"
    fitted = PersonalTasteOracle.fit_from_corpus(
        corpus_pairs,
        kind=ArtifactKind.PROSE,
        prior_name="balanced_craft",
        save_path=prior_path,
    )
    assert prior_path.is_file()
    raw_json = json.loads(prior_path.read_text(encoding="utf-8"))
    assert raw_json["num_pairs"] == len(corpus_pairs)
    assert set(raw_json["weights"].keys()) == set(FEATURE_NAMES)
    assert fitted.weights["anti_slop_clean"] > 0.5

    reloaded = PersonalTasteOracle.load(prior_path)
    unseen_good = score_artifact(
        "Ash drifted across the cedar deck at dusk. He shut the damper, checked the 18°C gauge, and bolted the flue.",
        kind=ArtifactKind.PROSE,
    )
    unseen_slop = score_artifact(
        "In today's rapidly evolving world, let's delve into a vibrant tapestry that underscores a pivotal testament to holistic synergy.",
        kind=ArtifactKind.PROSE,
    )
    assert reloaded.predict_win_prob(unseen_good.feature_vector, unseen_slop.feature_vector) > 0.85


def test_empirical_public_taste_priors_load_and_ranking(tmp_path: Path) -> None:
    # Graceful fallback when asset file does not exist or is malformed
    assert load_empirical_public_priors(tmp_path / "nonexistent.json") == {}
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert load_empirical_public_priors(bad_json) == {}

    # Canonical asset loads cleanly with all 3 calibrated empirical priors
    assert DEFAULT_EMPIRICAL_PRIORS_PATH.is_file()
    empirical = load_empirical_public_priors()
    expected_emp = {
        "empirical_litbench_prose",
        "empirical_webdev_arena_ui",
        "empirical_blended_craft",
    }
    assert expected_emp.issubset(set(empirical.keys()))

    available = list_public_taste_priors()
    for name in expected_emp | set(PUBLIC_TASTE_PRIORS.keys()):
        assert name in available
        vec = get_public_taste_prior(name)
        assert list(vec.keys()) == list(FEATURE_NAMES)
        assert all(math.isfinite(v) for v in vec.values())
        l2_norm = math.sqrt(sum(v * v for v in vec.values()))
        assert l2_norm > 0.5, f"Prior {name} unexpectedly near-zero (norm={l2_norm})"

    # Empirical WebDev Arena UI prior scores clean bespoke HTML higher than AI-slop neon template
    ai_slop_neon_html = """<!doctype html>
<html lang="en"><head><style>
body { background: #090014; color: #ff00ff; font-size: 16px; }
.hero { background: linear-gradient(135deg, #667eea, #764ba2, #8b5cf6, #ec4899); }
h1 { font-size: 17px; color: #00ffff; }
p { color: #ff00ff; background: #ff33cc; }
</style></head><body><div class="hero">
<h1>Delve into the Pivotal Tapestry of AI Synergy</h1>
<p>In today's fast-paced world, it's not just a dashboard, it's a vibrant beacon of holistic innovation.</p>
</div></body></html>"""

    ui_oracle = PersonalTasteOracle.from_public_prior("empirical_webdev_arena_ui")
    phi_good_html = extract_feature_vector(GOOD_HTML_UI, kind=ArtifactKind.HTML_UI)
    phi_slop_html = extract_feature_vector(ai_slop_neon_html, kind=ArtifactKind.HTML_UI)
    assert ui_oracle.score_features(phi_good_html) > ui_oracle.score_features(phi_slop_html)
    assert ui_oracle.predict_win_prob(phi_good_html, phi_slop_html) > 0.70

    # Empirical LitBench prose prior scores human literary prose higher than AI-slop prose
    prose_oracle = PersonalTasteOracle.from_public_prior("empirical_litbench_prose")
    phi_human = extract_feature_vector(HUMAN_CRISP_PROSE, kind=ArtifactKind.PROSE)
    phi_slop = extract_feature_vector(AI_SLOP_BILINGUAL_PROSE, kind=ArtifactKind.PROSE)
    assert prose_oracle.score_features(phi_human) > prose_oracle.score_features(phi_slop)
    assert prose_oracle.predict_win_prob(phi_human, phi_slop) > 0.70

    # Blended empirical prior also works seamlessly via PersonalTasteOracle(prior_name=...)
    blended = PersonalTasteOracle(prior_name="empirical_blended_craft")
    assert blended.score_features(phi_human) > blended.score_features(phi_slop)
    assert blended.score_features(phi_good_html) > blended.score_features(phi_slop_html)


def test_tailwind_jsx_visual_code_extraction_and_scoring() -> None:
    clean_tw_jsx = """import React from 'react';
export default function TideLedger() {
  return (
    <div className="min-h-screen bg-stone-50 text-stone-900 font-sans p-8">
      <header className="max-w-5xl mx-auto flex justify-between items-baseline pb-6 border-b border-stone-200">
        <h1 className="text-4xl font-bold text-stone-900">Cantabrian Tide Ledger</h1>
        <span className="text-sm text-stone-600">Santander Gauge 04</span>
      </header>
      <main className="max-w-5xl mx-auto grid grid-cols-2 gap-6 mt-8">
        <section className="bg-white rounded-xl shadow-md p-6 border border-stone-200">
          <h2 className="text-2xl font-semibold text-teal-700">High Water 06:42</h2>
          <p className="text-base leading-relaxed text-stone-700 mt-2">Spring swell 1.8m at outer breakwater.</p>
        </section>
        <section className="bg-slate-900 rounded-xl shadow-md p-6">
          <h2 className="text-2xl font-semibold text-white">Night Shift Watch</h2>
          <p className="text-base leading-relaxed text-slate-200 mt-2">Two tugs moored at berth 4.</p>
        </section>
      </main>
    </div>
  );
}"""
    rep = evaluate_visual_code_aesthetics(clean_tw_jsx, kind=ArtifactKind.HTML_UI)
    assert rep.metrics["color_count"] >= 6
    assert rep.metrics["contrast_pair_count"] >= 4
    assert rep.metrics["h1_body_ratio"] >= 2.0
    assert "wcag_contrast_fail" not in rep.hard_fails
    assert rep.overall_score >= 6.5
    assert rep.elapsed_ms < 20.0


# ---------------------------------------------------------------------------
# 8. Performance Gate (< 20 ms Single-Artifact CPU Latency)
# ---------------------------------------------------------------------------

def test_single_artifact_cpu_latency_under_20ms(tmp_path: Path) -> None:
    PIL_Image = pytest.importorskip("PIL.Image")
    PIL_Draw = pytest.importorskip("PIL.ImageDraw")
    png_path = tmp_path / "perf.png"
    im = PIL_Image.new("RGB", (640, 480), (245, 245, 240))
    d = PIL_Draw.Draw(im)
    d.rectangle([40, 40, 600, 120], fill=(15, 23, 42))
    d.rectangle([40, 150, 300, 440], fill=(15, 118, 110))
    d.rectangle([330, 150, 600, 440], fill=(51, 65, 85))
    im.save(png_path, format="PNG")

    # Warm regex/PIL imports once, then assert every single artifact stays well below 20 ms.
    _ = score_artifact(HUMAN_CRISP_PROSE)
    artifacts = [
        ("prose", HUMAN_CRISP_PROSE, None),
        ("slop", AI_SLOP_BILINGUAL_PROSE, None),
        ("arch", GOOD_ARCHITECTURE_DOC, None),
        ("html", GOOD_HTML_UI, None),
        ("svg", GOOD_SVG, None),
        ("html+png", GOOD_HTML_UI, str(png_path)),
    ]
    for label, content, shot in artifacts:
        t0 = time.perf_counter()
        rep = score_artifact(content, screenshot_path=shot)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        assert isinstance(rep, AestheticReport)
        assert wall_ms < 20.0, f"{label} exceeded 20 ms latency budget: {wall_ms:.2f} ms"
        assert rep.elapsed_ms < 20.0
