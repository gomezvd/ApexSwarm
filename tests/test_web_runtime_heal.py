"""Deterministic tests for web_app / C4 Runtime & Visual Self-Healing Guard (inkling_lab.web_runtime_heal)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab.foveated_qa import FovealCrop
from inkling_lab.studio_browser_lab import ReloadReport
from inkling_lab.web_runtime_heal import (
    apply_deterministic_web_heals,
    build_targeted_web_repair_prompt,
    diagnose_web_artifact,
)


CLEAN_WEB_APP = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Clean Finance App</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, sans-serif; max-width: 100%; overflow-x: hidden; }
    main { max-width: 960px; margin: 0 auto; padding: 16px; }
  </style>
</head>
<body>
  <main id="app">
    <h1>Portfolio Tracker</h1>
    <button id="refresh-btn" type="button">Refresh</button>
    <div id="status">Ready</div>
  </main>
  <script>
    document.addEventListener('DOMContentLoaded', () => {
      const btn = document.getElementById('refresh-btn');
      const status = document.getElementById('status');
      btn.addEventListener('click', () => { status.textContent = 'Updated'; });
    });
  </script>
</body>
</html>
"""


def test_clean_web_app_has_zero_issues_and_is_untouched() -> None:
    diag = diagnose_web_artifact(CLEAN_WEB_APP)
    assert diag.ok is True
    assert diag.issues == []
    assert diag.requires_llm_repair is False

    healed = apply_deterministic_web_heals(CLEAN_WEB_APP, diag)
    assert healed.modified is False
    assert healed.applied_patches == []
    assert healed.html == CLEAN_WEB_APP


def test_diagnose_and_deterministically_heal_mechanical_c4_bugs() -> None:
    broken_html = """```html
<!doctype html>
<html>
<head>
  <title>Broken C4 App</title>
  <link rel="stylesheet" href="http://dead-cdn.example.invalid/style.css">
  <script src="http://dead-cdn.example.invalid/lib.js"></script>
  <script src="https://unpkg.com/three@0.160.0/build/three.min.js"></script>
  <style>
    .container { width: 1280px; padding: 20px; }
  </style>
  <script>
    const btn = document.getElementById('run-btn');
    btn.addEventListener('click', () => console.log('clicked'));
  </script>
</head>
<body>
  <div class="container">
    <button id="run-btn">Run</button>
    <button id="run-btn">Run Duplicate</button>
    <canvas id="viz"></canvas>
  </div>
  <script>
    const label = "id='run-btn' inside js must stay intact";
</body>
</html>
```"""

    diag = diagnose_web_artifact(broken_html)
    assert diag.ok is False
    cats = set(diag.counts_by_category.keys())
    assert "uncaught_js_exception" in cats  # leaked markdown fence
    assert "unclosed_script_or_duplicate_id" in cats
    assert "null_dom_query_before_load" in cats
    assert "missing_canvas_resize_or_blank_canvas" in cats
    assert "mobile_horizontal_overflow" in cats
    assert "external_cdn_dead_import" in cats

    healed = apply_deterministic_web_heals(broken_html, diag)
    assert healed.modified is True
    assert "strip_leaked_markdown_fence" in healed.applied_patches
    assert any(p.startswith("close_unclosed_script_tags") for p in healed.applied_patches)
    assert any(p.startswith("deduplicate_ids") for p in healed.applied_patches)
    assert any(p.startswith("wrap_dom_content_loaded") for p in healed.applied_patches)
    assert "inject_viewport_meta" in healed.applied_patches
    assert "inject_overflow_x_box_sizing_guard" in healed.applied_patches
    assert "inject_canvas_hidpi_fallback_guard" in healed.applied_patches
    assert any(p.startswith("strip_dead_external_cdn_tags") for p in healed.applied_patches)

    # Offline Three.js MUST be preserved, while insecure http:// dead CDN tags removed
    assert "https://unpkg.com/three@0.160.0/build/three.min.js" in healed.html
    assert 'src="http://dead-cdn.example.invalid/lib.js"' not in healed.html
    assert 'href="http://dead-cdn.example.invalid/style.css"' not in healed.html
    # JS string literal untouched while HTML duplicate renamed
    assert "id='run-btn' inside js must stay intact" in healed.html
    assert 'id="run-btn__dup2"' in healed.html
    assert "DOMContentLoaded" in healed.html
    assert "overflow-x: hidden" in healed.html
    assert "box-sizing: border-box" in healed.html
    assert "apex-heal-canvas-guard" in healed.html

    # 100% idempotency check
    healed2 = apply_deterministic_web_heals(healed.html)
    assert healed2.modified is False
    assert healed2.applied_patches == []


def test_playwright_reload_report_and_smoke_matrix_schema_compatibility() -> None:
    # 1. Direct ReloadReport dataclass compatibility
    reload_rep = ReloadReport(
        ok=False,
        viewport=(1280, 800),
        csp_mode="studio_strict",
        page_errors=["ReferenceError: calcMetrics is not defined at line 84"],
        console_errors=["Uncaught TypeError: Cannot read properties of null (reading 'addEventListener')"],
        network_failures=["FAILED https://cdn.example.invalid/broken-chart.js (ERR_NAME_NOT_RESOLVED)"],
        csp_violations=["blocked https://evil-cdn.invalid/font.css"],
        canvas_present=True,
        canvas_blank=True,
        canvas_color_std=0.2,
        layout_summary={"horizontal_overflow_px": 0, "canvas_issues": ["canvas#chart collapsed to 0x0"]},
    )
    diag1 = diagnose_web_artifact(CLEAN_WEB_APP, runtime_report=reload_rep)
    assert diag1.ok is False
    assert "uncaught_js_exception" in diag1.counts_by_category
    assert "null_dom_query_before_load" in diag1.counts_by_category
    assert "missing_canvas_resize_or_blank_canvas" in diag1.counts_by_category
    assert "external_cdn_dead_import" in diag1.counts_by_category
    assert diag1.requires_llm_repair is True

    # 2. Full run_smoke_matrix() dict + FovealCrop dataclass compatibility
    crop = FovealCrop(
        crop_id="crop_1",
        view_index=2,
        view_label="Mobile 390px",
        defect_type="ui_overlap",
        score=0.86,
        bbox_norm=(0.1, 0.05, 0.9, 0.22),
        crop_bbox_norm=(0.0, 0.0, 1.0, 0.4),
        crop_bbox_px=(0, 0, 390, 340),
        crop_size=(384, 384),
        source="dom",
        reason="Header nav button overlaps search input on 390px viewport",
    )
    smoke_dict = {
        "ok": False,
        "profile": "web_app",
        "reload": reload_rep.to_compact_dict(),
        "mobile_layout": {"horizontal_overflow_px": 74},
        "interaction": {
            "ui_clicks": {"new_page_errors": ["TypeError: state.items.map is not a function at line 112"]}
        },
        "defects": [
            {"severity": "P2_VISUAL", "category": "mobile_overflow", "description": "Mobile 74px overflow"}
        ],
        "foveated_crops_b64": [crop.to_meta_dict()],
    }

    diag2 = diagnose_web_artifact(CLEAN_WEB_APP, runtime_report=smoke_dict)
    assert "mobile_horizontal_overflow" in diag2.counts_by_category
    assert "visual_foveated_defect" in diag2.counts_by_category
    assert any("state.items.map" in i.message for i in diag2.issues)

    # Apply deterministic heals first -> overflow healed, runtime logic errors remain for LLM repair
    healed = apply_deterministic_web_heals(CLEAN_WEB_APP, diag2)
    assert "mobile_horizontal_overflow" in healed.healed_categories
    assert healed.requires_llm_repair is True

    # Build targeted minimal repair prompt with explicit FovealCrop list
    repair = build_targeted_web_repair_prompt(
        healed.html,
        healed.remaining_issues,
        foveated_crops=[crop],
        user_request="Build an interactive personal finance tracker",
    )
    assert repair.issue_count >= 2
    assert repair.p0_count >= 1
    assert repair.foveated_crop_count == 1
    assert "Mobile 390px" in repair.foveated_legend
    assert "[0.10,0.05,0.90,0.22]" in repair.user
    assert "calcMetrics" in repair.user
    payload = repair.to_chat_payload("primary-model")
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["max_tokens"] <= 6144


def test_repair_prompt_extracts_focused_windows_for_large_html() -> None:
    padding_lines = "\n".join(f"<!-- filler line {i} {'x' * 60} -->" for i in range(400))
    large_html = (
        "<!doctype html><html><head><meta name='viewport' content='width=device-width'></head><body>\n"
        + padding_lines
        + "\n<script>\nfunction broken() {\n  return missingVar.foo();\n}\n</script></body></html>"
    )
    rep = ReloadReport(
        ok=False,
        viewport=(1280, 800),
        csp_mode="studio_strict",
        page_errors=["ReferenceError: missingVar is not defined at line 404"],
    )
    diag = diagnose_web_artifact(large_html, runtime_report=rep)
    repair = build_targeted_web_repair_prompt(large_html, diag, max_html_chars=6000)
    assert "TARGETED HTML/JS EXCERPTS" in repair.user
    assert "missingVar" in repair.user
    assert len(repair.user) < len(large_html)


def test_js_delimiter_balance_ignores_strings_comments_and_regexes() -> None:
    tricky_valid = """<!doctype html>
<html><head><meta name="viewport" content="width=device-width, initial-scale=1.0"></head>
<body>
  <div id="out"></div>
  <script>
    document.addEventListener('DOMContentLoaded', () => {
      // Unclosed brace in comment { (
      /* block comment {{{ ((( */
      const s = "string with { unmatched ( braces";
      const tpl = `template with } and )`;
      const re = /[({]/g;
      document.getElementById('out').textContent = s + tpl + String(re.test('('));
    });
  </script>
</body></html>"""
    diag_ok = diagnose_web_artifact(tricky_valid)
    assert diag_ok.ok is True
    assert "uncaught_js_exception" not in diag_ok.counts_by_category

    tricky_broken = tricky_valid.replace("    });\n  </script>", "    // missing close\n  </script>")
    diag_bad = diagnose_web_artifact(tricky_broken)
    assert diag_bad.ok is False
    assert "uncaught_js_exception" in diag_bad.counts_by_category


def test_runtime_failed_https_cdn_is_stripped_deterministically() -> None:
    html = """<!doctype html>
<html><head>
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <script src="https://cdn.example.invalid/dead-widget.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"></script>
</head><body><div id="ok">Hi</div></body></html>"""
    rep = ReloadReport(
        ok=False,
        viewport=(1280, 800),
        csp_mode="studio_strict",
        network_failures=["FAILED https://cdn.example.invalid/dead-widget.js (404)"],
    )
    diag = diagnose_web_artifact(html, runtime_report=rep)
    healed = apply_deterministic_web_heals(html, diag)
    assert healed.modified is True
    assert "strip_dead_external_cdn_tags:1" in healed.applied_patches
    assert 'src="https://cdn.example.invalid/dead-widget.js"' not in healed.html
    assert "three.min.js" in healed.html
