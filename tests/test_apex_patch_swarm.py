"""Comprehensive unit tests for scripts/apex_patch_swarm.py."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import json
import pytest

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import apex_patch_swarm as aps  # noqa: E402
from apex_utils import resolve_node_bin  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures: General-Purpose Synthetic Buggy Codebases
# ---------------------------------------------------------------------------

FIVE_BUG_LEDGER_SOURCE = """\
class MiniLedger:
    def __init__(self):
        self.balance = 0
        self.history = []
        self.frozen = False
        self.fee_bps = 100  # 1%

    def deposit(self, amount: int) -> int:
        # Bug 1: rejects amount == 0 wrongly or uses < instead of <=
        if amount < 0:
            raise ValueError("amount must be positive")
        self.balance += amount
        self.history.append(("deposit", amount))
        return self.balance

    def withdraw(self, amount: int) -> int:
        # Bug 2: fails to reject when frozen AND mutates balance before check
        self.balance -= amount
        if amount > self.balance + amount:
            raise ValueError("insufficient funds")
        self.history.append(("withdraw", amount))
        return self.balance

    def compute_fee(self, amount: int) -> int:
        # Bug 3: divides by 1000 instead of 10000 for basis points
        return (amount * self.fee_bps) // 1000

    def freeze(self) -> None:
        # Bug 4: sets frozen to False instead of True
        self.frozen = False

    def prune_history(self, keep_last: int) -> int:
        # Bug 5: wipes entire history instead of keeping last `keep_last` entries
        removed = len(self.history)
        self.history = []
        return removed
"""

FIVE_BUG_TESTS = [
    # Bug 1 catcher
    (
        "ld = MiniLedger()\n"
        "try:\n"
        "    ld.deposit(0)\n"
        "    assert False, 'deposit(0) must raise ValueError'\n"
        "except ValueError:\n"
        "    pass"
    ),
    # Bug 2 catcher
    (
        "ld = MiniLedger()\n"
        "ld.deposit(50)\n"
        "try:\n"
        "    ld.withdraw(100)\n"
        "    assert False, 'overdraft must raise ValueError'\n"
        "except ValueError:\n"
        "    pass\n"
        "assert ld.balance == 50, f'balance leaked: {ld.balance}'"
    ),
    # Bug 3 catcher
    (
        "ld = MiniLedger()\n"
        "assert ld.compute_fee(10000) == 100, f'expected 100, got {ld.compute_fee(10000)}'"
    ),
    # Bug 4 catcher
    (
        "ld = MiniLedger()\n"
        "ld.freeze()\n"
        "assert ld.frozen is True"
    ),
    # Bug 5 catcher
    (
        "ld = MiniLedger()\n"
        "ld.deposit(10); ld.deposit(20); ld.deposit(30)\n"
        "rem = ld.prune_history(2)\n"
        "assert rem == 1 and len(ld.history) == 2 and ld.history[-1] == ('deposit', 30)"
    ),
    # Regression guard (already passes on unpatched base!)
    (
        "ld = MiniLedger()\n"
        "assert ld.deposit(25) == 25\n"
        "assert ld.balance == 25"
    ),
]


PATCH_FIX_1_TO_3 = """\
<<<<<<< SEARCH
    def deposit(self, amount: int) -> int:
        # Bug 1: rejects amount == 0 wrongly or uses < instead of <=
        if amount < 0:
            raise ValueError("amount must be positive")
=======
    def deposit(self, amount: int) -> int:
        # Bug 1: rejects amount == 0 wrongly or uses < instead of <=
        if amount <= 0:
            raise ValueError("amount must be positive")
>>>>>>> REPLACE

<<<<<<< SEARCH
    def withdraw(self, amount: int) -> int:
        # Bug 2: fails to reject when frozen AND mutates balance before check
        self.balance -= amount
        if amount > self.balance + amount:
            raise ValueError("insufficient funds")
        self.history.append(("withdraw", amount))
        return self.balance
=======
    def withdraw(self, amount: int) -> int:
        # Bug 2: fails to reject when frozen AND mutates balance before check
        if self.frozen:
            raise ValueError("account frozen")
        if amount > self.balance:
            raise ValueError("insufficient funds")
        self.balance -= amount
        self.history.append(("withdraw", amount))
        return self.balance
>>>>>>> REPLACE

<<<<<<< SEARCH
    def compute_fee(self, amount: int) -> int:
        # Bug 3: divides by 1000 instead of 10000 for basis points
        return (amount * self.fee_bps) // 1000
=======
    def compute_fee(self, amount: int) -> int:
        # Bug 3: divides by 1000 instead of 10000 for basis points
        return (amount * self.fee_bps) // 10000
>>>>>>> REPLACE
"""

PATCH_FIX_3_TO_5 = """\
<<<<<<< SEARCH
    def compute_fee(self, amount: int) -> int:
        # Bug 3: divides by 1000 instead of 10000 for basis points
        return (amount * self.fee_bps) // 1000
=======
    def compute_fee(self, amount: int) -> int:
        # Bug 3: divides by 1000 instead of 10000 for basis points
        return (amount * self.fee_bps) // 10000
>>>>>>> REPLACE

<<<<<<< SEARCH
    def freeze(self) -> None:
        # Bug 4: sets frozen to False instead of True
        self.frozen = False
=======
    def freeze(self) -> None:
        # Bug 4: sets frozen to False instead of True
        self.frozen = True
>>>>>>> REPLACE

<<<<<<< SEARCH
    def prune_history(self, keep_last: int) -> int:
        # Bug 5: wipes entire history instead of keeping last `keep_last` entries
        removed = len(self.history)
        self.history = []
        return removed
=======
    def prune_history(self, keep_last: int) -> int:
        # Bug 5: wipes entire history instead of keeping last `keep_last` entries
        if keep_last <= 0:
            removed = len(self.history)
            self.history = []
            return removed
        removed = max(0, len(self.history) - keep_last)
        self.history = self.history[-keep_last:]
        return removed
>>>>>>> REPLACE
"""


# ---------------------------------------------------------------------------
# 1. Detection & Base-Source Extraction Tests
# ---------------------------------------------------------------------------

def test_detect_patch_request_search_replace_unified_and_guards():
    sr_prompt = (
        "Fix all bugs in the module below using ONLY SEARCH/REPLACE blocks.\n\n"
        f"{FIVE_BUG_LEDGER_SOURCE}"
    )
    spec_sr = aps.detect_patch_request(sr_prompt, "Return <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks.")
    assert spec_sr.is_patch is True
    assert spec_sr.output_format == "search_replace"
    assert spec_sr.multi_file is False

    ud_prompt = (
        "Audit the two files below and return ONLY a valid unified diff (`--- a/...`, `+++ b/...`, `@@ ... @@`).\n\n"
        "# === FILE: a.py ===\ndef f(x):\n    return x + 1\n\n"
        "# === FILE: b.py ===\nfrom a import f\ndef g(x):\n    return f(x) * 2\n"
    )
    spec_ud = aps.detect_patch_request(ud_prompt, "Return only a unified diff.")
    assert spec_ud.is_patch is True
    assert spec_ud.output_format == "unified_diff"
    assert spec_ud.multi_file is True

    # Negative guard: JSON-only multi-file bug audit must NOT trigger patch mode!
    json_audit_prompt = (
        "Inspect this multi-file repository for two subtle bugs and compute the corrected payout.\n"
        "# === FILE: clearing.py ===\ndef compute_fee(a, r):\n    return a * r // 100\n"
    )
    spec_json = aps.detect_patch_request(
        json_audit_prompt,
        "Output ONLY raw valid JSON with NO markdown code fences.",
    )
    assert spec_json.is_patch is False

    # Negative guard: normal Python task mentioning "diff" inside a variable/docstring must NOT trigger patch mode!
    normal_py = (
        "Implement `max_diff(nums: list[int]) -> int` returning the maximum difference between elements."
    )
    spec_py = aps.detect_patch_request(normal_py, "Return only self-contained Python 3 code.")
    assert spec_py.is_patch is False


def test_extract_embedded_sources_single_fenced_ignores_template_fence():
    prompt = (
        "Fix the bug using exact blocks formatted like:\n"
        "```text\n"
        "<<<<<<< SEARCH\n"
        "<exact verbatim lines>\n"
        "=======\n"
        "<fixed replacement>\n"
        ">>>>>>> REPLACE\n"
        "```\n\n"
        "```python\n"
        f"{FIVE_BUG_LEDGER_SOURCE}"
        "```\n"
    )
    sources = aps.extract_embedded_sources(prompt)
    assert len(sources) == 1
    only = next(iter(sources.values()))
    assert "class MiniLedger:" in only.content
    assert "<<<<<<< SEARCH" not in only.content
    assert only.language == "python"


def test_extract_embedded_sources_unfenced_python_with_template_fence():
    prompt = (
        "Return exact patch blocks like:\n"
        "```\n"
        "<<<<<<< SEARCH\n"
        "old\n"
        "=======\n"
        "new\n"
        ">>>>>>> REPLACE\n"
        "```\n\n"
        "Fix all 5 bugs in the unfenced module below:\n\n"
        f"{FIVE_BUG_LEDGER_SOURCE}"
    )
    sources = aps.extract_embedded_sources(prompt)
    assert len(sources) == 1
    only = next(iter(sources.values()))
    assert only.content.strip().startswith("class MiniLedger:")
    assert "def prune_history" in only.content


def test_extract_embedded_sources_multifile_headers_and_fences():
    prompt = (
        "Fix the coupled pricing and billing bugs across both files:\n\n"
        "# === FILE: pricing.py ===\n"
        "def unit_price(tier: str) -> int:\n"
        "    return 100 if tier == 'pro' else 50\n\n"
        "# === FILE: billing.py ===\n"
        "from pricing import unit_price\n"
        "def invoice_total(tier: str, qty: int) -> int:\n"
        "    return unit_price(tier) * qty\n\n"
        "Output ONLY SEARCH/REPLACE blocks."
    )
    sources = aps.extract_embedded_sources(prompt)
    assert set(sources.keys()) == {"pricing.py", "billing.py"}
    assert "def unit_price" in sources["pricing.py"].content
    assert "from pricing import unit_price" in sources["billing.py"].content
    # Trailing prose after billing.py must be trimmed cleanly!
    assert "Output ONLY" not in sources["billing.py"].content

    # Also test `# File:` + fenced blocks format
    fenced_multi = (
        "# File: src/math_ops.py\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a - b\n"
        "```\n\n"
        "# File: src/runner.py\n"
        "```python\n"
        "from src.math_ops import add\n"
        "def run():\n"
        "    return add(2, 3)\n"
        "```\n"
    )
    f_sources = aps.extract_embedded_sources(fenced_multi)
    assert set(f_sources.keys()) == {"src/math_ops.py", "src/runner.py"}
    assert f_sources["src/math_ops.py"].explicit_path is True


# ---------------------------------------------------------------------------
# 2. Parser, Stutter Normalization, Empty SEARCH, Unified Diff & Anchor Repair
# ---------------------------------------------------------------------------

def test_parse_search_replace_stutter_and_malformed_diagnostics():
    # Exact [P0-A1] failure mode: Block 1 uses `<<<<<<< SEARCH`, Blocks 2..3 stutter `<<<<<<< SEARCH SEARCH`
    stutter_patch = (
        "<think>Thinking through all bugs...</think>\n"
        "<<<<<<< SEARCH\n"
        "        if amount < 0:\n"
        "=======\n"
        "        if amount <= 0:\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH SEARCH\n"
        "        return (amount * self.fee_bps) // 1000\n"
        "=======\n"
        "        return (amount * self.fee_bps) // 10000\n"
        ">>>>>>> REPLACE REPLACE\n"
        "<<<<<<< SEARCH SEARCH\n"
        "    def freeze(self) -> None:\n"
        "        # Bug 4: sets frozen to False instead of True\n"
        "        self.frozen = False\n"
        "=======\n"
        "    def freeze(self) -> None:\n"
        "        # Bug 4: sets frozen to False instead of True\n"
        "        self.frozen = True\n"
        ">>>>>>> REPLACE\n"
    )
    hunks, malformed = aps.parse_search_replace_blocks_with_diagnostics(stutter_patch)
    assert len(hunks) == 3
    assert malformed == 0

    app = aps.apply_patch_candidate({"ledger.py": FIVE_BUG_LEDGER_SOURCE}, stutter_patch)
    assert app.applied_hunks == 3
    assert app.failed_hunks == 0
    assert app.malformed_markers == 0
    assert app.syntax_ok is True
    assert "if amount <= 0:" in app.patched_sources["ledger.py"]
    assert "// 10000" in app.patched_sources["ledger.py"]
    assert "self.frozen = True" in app.patched_sources["ledger.py"]

    # Stray unclosed/corrupted markers MUST be counted in malformed_markers
    broken_patch = (
        "<<<<<<< SEARCH\n"
        "        self.frozen = False\n"
        "=======\n"
        "        self.frozen = True\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n"
        "        unclosed_block()\n"
        "=======\n"
        "        still_unclosed()\n"
    )
    h2, mal2 = aps.parse_search_replace_blocks_with_diagnostics(broken_patch)
    assert len(h2) == 1
    assert mal2 == 1


def test_empty_search_block_never_prepends_byte0_and_ast_rescues_unique_def():
    # Exact [P0-A2] failure mode: empty SEARCH block right before another normal block
    empty_search_patch = (
        "<<<<<<< SEARCH\n"
        "=======\n"
        "    def freeze(self) -> None:\n"
        "        self.frozen = True\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n"
        "        return (amount * self.fee_bps) // 1000\n"
        "=======\n"
        "        return (amount * self.fee_bps) // 10000\n"
        ">>>>>>> REPLACE\n"
    )
    app = aps.apply_patch_candidate({"ledger.py": FIVE_BUG_LEDGER_SOURCE}, empty_search_patch)
    # Block 2 MUST NOT be swallowed, and byte-0 prepend MUST NEVER happen!
    assert app.applied_hunks == 2
    assert app.failed_hunks == 0
    assert app.syntax_ok is True
    patched = app.patched_sources["ledger.py"]
    assert patched.startswith("class MiniLedger:")
    assert "self.frozen = True" in patched
    assert "// 10000" in patched
    assert any(rh.repair_mode == "empty_search_ast_def" for rh in app.resolved_hunks)

    # Empty SEARCH with non-existent symbol MUST fail cleanly (never prepend at byte 0!)
    bad_empty = (
        "<<<<<<< SEARCH\n"
        "=======\n"
        "    def brand_new_method(self):\n"
        "        return 42\n"
        ">>>>>>> REPLACE\n"
    )
    app_bad = aps.apply_patch_candidate({"ledger.py": FIVE_BUG_LEDGER_SOURCE}, bad_empty)
    assert app_bad.applied_hunks == 0
    assert app_bad.failed_hunks == 1
    assert app_bad.patched_sources["ledger.py"] == FIVE_BUG_LEDGER_SOURCE


def test_empty_replace_pure_deletion():
    base = "def f(x):\n    debug_log(x)\n    return x + 1\n"
    del_patch = (
        "<<<<<<< SEARCH\n"
        "    debug_log(x)\n"
        "=======\n"
        ">>>>>>> REPLACE\n"
    )
    app = aps.apply_patch_candidate({"mod.py": base}, del_patch)
    assert app.applied_hunks == 1
    assert app.failed_hunks == 0
    assert app.syntax_ok is True
    assert app.patched_sources["mod.py"] == "def f(x):\n    return x + 1\n"


def test_anchor_repair_trailing_ws_and_indent_shift():
    # Model indents the SEARCH/REPLACE block by 4 fewer spaces than the actual file + trailing spaces
    drifted_patch = (
        "<<<<<<< SEARCH\n"
        "def compute_fee(self, amount: int) -> int:   \n"
        "    # Bug 3: divides by 1000 instead of 10000 for basis points\n"
        "    return (amount * self.fee_bps) // 1000\n"
        "=======\n"
        "def compute_fee(self, amount: int) -> int:\n"
        "    # Fixed basis points\n"
        "    return (amount * self.fee_bps) // 10000\n"
        ">>>>>>> REPLACE\n"
    )
    app = aps.apply_patch_candidate({"ledger.py": FIVE_BUG_LEDGER_SOURCE}, drifted_patch)
    assert app.applied_hunks == 1
    assert app.failed_hunks == 0
    assert app.repaired_hunks == 1
    assert app.syntax_ok is True
    assert "    def compute_fee(self, amount: int) -> int:" in app.patched_sources["ledger.py"]
    assert "        return (amount * self.fee_bps) // 10000" in app.patched_sources["ledger.py"]

    # Formatted output MUST emit verbatim original SEARCH block so strict_exact re-applies cleanly!
    formatted = aps.format_verified_patch_output(
        {"ledger.py": FIVE_BUG_LEDGER_SOURCE},
        app.patched_sources,
        output_format="search_replace",
    )
    rt = aps.apply_patch_candidate({"ledger.py": FIVE_BUG_LEDGER_SOURCE}, formatted, strict_exact=True)
    assert rt.failed_hunks == 0
    assert rt.repaired_hunks == 0
    assert rt.patched_sources == app.patched_sources


def test_anchor_repair_rejects_ambiguous_regions_never_guesses():
    dup_source = (
        "def f(x):\n"
        "    if x < 0:\n"
        "        return None\n"
        "    return x\n\n"
        "def g(y):\n"
        "    if y < 0:\n"
        "        return None\n"
        "    return y\n"
    )
    ambiguous_patch = (
        "<<<<<<< SEARCH\n"
        "        return None\n"
        "=======\n"
        "        return 0\n"
        ">>>>>>> REPLACE\n"
    )
    app = aps.apply_patch_candidate({"dup.py": dup_source}, ambiguous_patch)
    assert app.applied_hunks == 0
    assert app.failed_hunks == 1
    assert app.ambiguous_hunks == 1
    assert app.patched_sources["dup.py"] == dup_source


def test_parse_and_apply_unified_diff_multifile():
    base_sources = {
        "pricing.py": "def unit_price(tier: str) -> int:\n    return 100 if tier == 'pro' else 40\n",
        "billing.py": "from pricing import unit_price\n\ndef total(tier: str, qty: int) -> int:\n    return unit_price(tier) + qty\n",
    }
    udiff = (
        "```diff\n"
        "--- a/pricing.py\n"
        "+++ b/pricing.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def unit_price(tier: str) -> int:\n"
        "-    return 100 if tier == 'pro' else 40\n"
        "+    return 100 if tier == 'pro' else 50\n"
        "--- a/billing.py\n"
        "+++ b/billing.py\n"
        "@@ -1,4 +1,4 @@\n"
        " from pricing import unit_price\n"
        "\n"
        " def total(tier: str, qty: int) -> int:\n"
        "-    return unit_price(tier) + qty\n"
        "+    return unit_price(tier) * qty\n"
        "```\n"
    )
    app = aps.apply_patch_candidate(base_sources, udiff, preferred_format="unified_diff")
    assert app.applied_hunks == 2
    assert app.failed_hunks == 0
    assert app.syntax_ok is True
    assert "else 50" in app.patched_sources["pricing.py"]
    assert "unit_price(tier) * qty" in app.patched_sources["billing.py"]


# ---------------------------------------------------------------------------
# 3. Differential Sandbox Scoring & Multi-File Sandbox Execution
# ---------------------------------------------------------------------------

def test_differential_scoring_rejects_noop_syntax_error_and_prefers_full_fix():
    noop_patch = (
        "<<<<<<< SEARCH\n"
        "        self.frozen = False\n"
        "=======\n"
        "        self.frozen = False\n"
        ">>>>>>> REPLACE\n"
    )
    syntax_broken_patch = (
        "<<<<<<< SEARCH\n"
        "        self.frozen = False\n"
        "=======\n"
        "        self.frozen = (\n"
        ">>>>>>> REPLACE\n"
    )
    one_bug_patch = (
        "<<<<<<< SEARCH\n"
        "    def freeze(self) -> None:\n"
        "        # Bug 4: sets frozen to False instead of True\n"
        "        self.frozen = False\n"
        "=======\n"
        "    def freeze(self) -> None:\n"
        "        # Bug 4: sets frozen to False instead of True\n"
        "        self.frozen = True\n"
        ">>>>>>> REPLACE\n"
    )
    # Full 5-bug fix (plus 1 extra non-matching dead hunk to verify 5-bug fix still beats 1-bug fix
    # and zero-mangle formatting drops the dead hunk!)
    full_5bug_with_dead_hunk = (
        PATCH_FIX_1_TO_3
        + "\n"
        + PATCH_FIX_3_TO_5.split("<<<<<<< SEARCH", 2)[2].replace("\n=======\n", "\n=======\n", 1)
    )
    # Construct cleanly: all 5 fixes + 1 dead hunk
    full_5bug_clean = (
        "<<<<<<< SEARCH\n        if amount < 0:\n=======\n        if amount <= 0:\n>>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n        self.balance -= amount\n        if amount > self.balance + amount:\n            raise ValueError(\"insufficient funds\")\n=======\n        if self.frozen:\n            raise ValueError(\"account frozen\")\n        if amount > self.balance:\n            raise ValueError(\"insufficient funds\")\n        self.balance -= amount\n>>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n        return (amount * self.fee_bps) // 1000\n=======\n        return (amount * self.fee_bps) // 10000\n>>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n    def freeze(self) -> None:\n        # Bug 4: sets frozen to False instead of True\n        self.frozen = False\n=======\n    def freeze(self) -> None:\n        # Bug 4: sets frozen to False instead of True\n        self.frozen = True\n>>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n        removed = len(self.history)\n        self.history = []\n        return removed\n=======\n        removed = max(0, len(self.history) - keep_last)\n        self.history = self.history[-keep_last:] if keep_last > 0 else []\n        return removed\n>>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n        nonexistent_dead_anchor()\n=======\n        still_dead()\n>>>>>>> REPLACE\n"
    )

    hallucinated_test = "ld = MiniLedger(); assert ld.nonexistent_api() == 999"
    suites = [*FIVE_BUG_TESTS, hallucinated_test]

    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            {"ledger.py": FIVE_BUG_LEDGER_SOURCE},
            [noop_patch, syntax_broken_patch, one_bug_patch, full_5bug_clean],
            suites,
            candidate_labels=["noop", "syntax_err", "one_bug", "full_5bug"],
            enable_composition=False,
        )
    )
    assert ev.best is not None
    assert ev.best.label == "full_5bug"
    assert ev.best.bug_kills == 5
    assert ev.best.regressions == 0
    # Hallucinated test must have been filtered out!
    assert len(ev.kept_suites) == len(FIVE_BUG_TESTS)
    # Zero-mangle formatted output MUST apply with 0 failed hunks!
    rt = aps.apply_patch_candidate({"ledger.py": FIVE_BUG_LEDGER_SOURCE}, ev.formatted_output, strict_exact=True)
    assert rt.failed_hunks == 0
    assert rt.syntax_ok is True


def test_multifile_python_sandbox_execution_with_sibling_imports():
    base_sources = {
        "pricing.py": (
            "class PricingError(Exception):\n"
            "    pass\n\n"
            "def compute_fee(amount: int, bps: int) -> int:\n"
            "    if amount < 0:\n"
            "        raise PricingError('neg')\n"
            "    return (amount * bps) // 1000\n"
        ),
        "billing.py": (
            "from pricing import PricingError, compute_fee\n\n"
            "def settle(amount: int, bps: int, cap: int) -> int:\n"
            "    fee = compute_fee(amount, bps)\n"
            "    return amount - fee\n"
        ),
    }
    patch_only_pricing = (
        "# === FILE: pricing.py ===\n"
        "<<<<<<< SEARCH\n"
        "    return (amount * bps) // 1000\n"
        "=======\n"
        "    return (amount * bps) // 10000\n"
        ">>>>>>> REPLACE\n"
    )
    patch_only_billing = (
        "# === FILE: billing.py ===\n"
        "<<<<<<< SEARCH\n"
        "    fee = compute_fee(amount, bps)\n"
        "    return amount - fee\n"
        "=======\n"
        "    fee = min(compute_fee(amount, bps), cap)\n"
        "    return amount - fee\n"
        ">>>>>>> REPLACE\n"
    )
    suites = [
        "from pricing import compute_fee\nassert compute_fee(10000, 200) == 200",
        "from billing import settle\nassert settle(100000, 500, 1000) == 99000",
        "from pricing import PricingError\nfrom billing import settle\ntry:\n    settle(-1, 100, 50)\n    assert False\nexcept PricingError:\n    pass",
    ]
    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            base_sources,
            [patch_only_pricing, patch_only_billing],
            suites,
            candidate_labels=["lane_pricing", "lane_billing"],
            candidate_families=["inkling", "qwen"],
            enable_composition=True,
        )
    )
    # Cross-file disjoint hunk composition combines pricing.py fix + billing.py fix!
    assert ev.best is not None
    assert ev.composed_winner is True
    assert ev.best.bug_kills == 2
    assert ev.best.regressions == 0
    assert "# === FILE: pricing.py ===" in ev.formatted_output
    assert "# === FILE: billing.py ===" in ev.formatted_output
    rt = aps.apply_patch_candidate(base_sources, ev.formatted_output, strict_exact=True)
    assert rt.failed_hunks == 0
    assert rt.syntax_ok is True


# ---------------------------------------------------------------------------
# 4. Cross-Lane Disjoint Hunk Composition & Safety Guard Tests
# ---------------------------------------------------------------------------

def test_compose_disjoint_lanes_5_of_5_beats_both_parents():
    # Lane 1 fixes bugs 1-3 (3/5), Lane 2 fixes bugs 3-5 (3/5) -> composed union fixes 5/5!
    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            {"ledger.py": FIVE_BUG_LEDGER_SOURCE},
            [PATCH_FIX_1_TO_3, PATCH_FIX_3_TO_5],
            FIVE_BUG_TESTS,
            candidate_labels=["primary_lane", "specialist_lane"],
            candidate_families=["inkling", "qwen"],
            enable_composition=True,
        )
    )
    assert ev.best is not None
    assert ev.composed_winner is True
    assert ev.best.bug_kills == 5
    assert ev.best.regressions == 0
    assert set(ev.best.composed_from) == {0, 1}
    assert ev.best.application.failed_hunks == 0
    assert ev.best.application.syntax_ok is True

    # Formatted output MUST re-apply 100% cleanly on original base with strict_exact=True!
    rt = aps.apply_patch_candidate({"ledger.py": FIVE_BUG_LEDGER_SOURCE}, ev.formatted_output, strict_exact=True)
    assert rt.failed_hunks == 0
    assert rt.applied_hunks >= 4
    assert rt.patched_sources == ev.best.application.patched_sources


def test_compose_disjoint_with_conflict_on_shared_bug_harvests_disjoint_safely():
    # Lane 1 fixes bugs 1, 2, 3 (using `// 10_000`)
    # Lane 2 fixes bugs 3 (using `// 10000`, conflicting style on same line!), 4, 5
    lane2_alt_style = PATCH_FIX_3_TO_5.replace("// 10000", "// (100 * 100)")
    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            {"ledger.py": FIVE_BUG_LEDGER_SOURCE},
            [PATCH_FIX_1_TO_3, lane2_alt_style],
            FIVE_BUG_TESTS,
            candidate_labels=["lane_a", "lane_b"],
            enable_composition=True,
        )
    )
    assert ev.best is not None
    assert ev.composed_winner is True
    assert ev.best.bug_kills == 5
    assert ev.best.regressions == 0


def test_compose_safety_guard_conflicting_only_hunks_never_merged():
    base = "def calc(x: int) -> int:\n    return x + 1\n"
    cand_a = "<<<<<<< SEARCH\n    return x + 1\n=======\n    return x * 2\n>>>>>>> REPLACE\n"
    cand_b = "<<<<<<< SEARCH\n    return x + 1\n=======\n    return x * 3\n>>>>>>> REPLACE\n"
    suites = [
        "assert calc(3) == 6",
        "assert calc(3) == 9",
    ]
    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            {"calc.py": base},
            [cand_a, cand_b],
            suites,
            enable_composition=True,
        )
    )
    # Zero disjoint hunks -> MUST NOT synthesize any composed candidate!
    assert ev.composed_winner is False
    assert all(not s.composed_from for s in ev.scores)


def test_compose_safety_guard_rejects_broken_union():
    # Two disjoint hunks that individually pass 1 test each, but when combined break each other!
    base = (
        "MODE = 'v1'\n\n"
        "def helper(x: int) -> int:\n"
        "    return x + 1\n\n"
        "def alpha(x: int) -> int:\n"
        "    return helper(x) + 10\n\n"
        "def beta(x: int) -> int:\n"
        "    return helper(x) + 20\n"
    )
    # Lane A changes helper() to return x * 2 AND adjusts alpha() -> alpha(5)==20, beta(5)==30 (wrong if beta expects 26)
    # Better: Lane A renames helper -> helper_v2 and updates alpha to call helper_v2 (breaks beta if beta still calls helper? No, keep helper broken):
    # Specifically: Lane A fixes alpha by changing helper() to multiply by 2 (breaks beta_check when combined with Lane B's fix!)
    cand_a = (
        "<<<<<<< SEARCH\n"
        "def helper(x: int) -> int:\n"
        "    return x + 1\n"
        "=======\n"
        "def helper(x: int) -> int:\n"
        "    return x * 2\n"
        ">>>>>>> REPLACE\n"
    )
    cand_b = (
        "<<<<<<< SEARCH\n"
        "def beta(x: int) -> int:\n"
        "    return helper(x) + 20\n"
        "=======\n"
        "def beta(x: int) -> int:\n"
        "    if helper(3) == 6:\n"
        "        raise RuntimeError('incompatible union')\n"
        "    return helper(x) + 100\n"
        ">>>>>>> REPLACE\n"
    )
    suites = [
        "assert alpha(3) == 16",   # passes only with cand_a (helper(3)=6 -> 16)
        "assert beta(3) == 104",   # passes only with cand_b (helper(3)=4 -> 104), CRASHES on union!
    ]
    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            {"mod.py": base},
            [cand_a, cand_b],
            suites,
            enable_composition=True,
        )
    )
    # Broken union crashes on beta(3) -> strictly rejected!
    assert ev.composed_winner is False
    assert all(not s.composed_from for s in ev.scores)


def test_compose_ablation_accepts_good_hunk_and_drops_bad_hunk():
    # Lane A fixes bugs 1..3 cleanly.
    # Lane B fixes bug 4 cleanly AND introduces a regression on deposit() (bug/regression).
    lane_b_mixed = (
        "<<<<<<< SEARCH\n"
        "        self.balance += amount\n"
        "=======\n"
        "        self.balance += amount + 999\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n"
        "    def freeze(self) -> None:\n"
        "        # Bug 4: sets frozen to False instead of True\n"
        "        self.frozen = False\n"
        "=======\n"
        "    def freeze(self) -> None:\n"
        "        # Bug 4: sets frozen to False instead of True\n"
        "        self.frozen = True\n"
        ">>>>>>> REPLACE\n"
    )
    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            {"ledger.py": FIVE_BUG_LEDGER_SOURCE},
            [PATCH_FIX_1_TO_3, lane_b_mixed],
            FIVE_BUG_TESTS,
            candidate_labels=["lane_a", "lane_b_mixed"],
            enable_composition=True,
        )
    )
    # Full A+B batch fails regression test on deposit(25)==25 -> single-hunk ablation picks ONLY bug 4!
    assert ev.best is not None
    assert ev.composed_winner is True
    assert ev.best.bug_kills == 4
    assert ev.best.regressions == 0
    assert "+ 999" not in ev.best.application.patched_sources["ledger.py"]
    assert "self.frozen = True" in ev.best.application.patched_sources["ledger.py"]


# ---------------------------------------------------------------------------
# 5. Zero-Mangle Formatting & Context Expansion Tests
# ---------------------------------------------------------------------------

def test_format_verified_patch_output_expands_duplicate_lines_and_unified_diff():
    dup_base = (
        "def first(x):\n"
        "    res = x\n"
        "    return res\n\n"
        "def second(y):\n"
        "    res = y\n"
        "    return res\n"
    )
    patched = {
        "mod.py": (
            "def first(x):\n"
            "    res = x\n"
            "    return res\n\n"
            "def second(y):\n"
            "    res = y * 2\n"
            "    return res\n"
        )
    }
    sr_out = aps.format_verified_patch_output({"mod.py": dup_base}, patched, output_format="search_replace")
    assert "<<<<<<< SEARCH" in sr_out
    # Must round-trip with strict_exact=True and target ONLY `second`, leaving `first` untouched!
    rt_sr = aps.apply_patch_candidate({"mod.py": dup_base}, sr_out, strict_exact=True)
    assert rt_sr.failed_hunks == 0
    assert rt_sr.patched_sources == patched

    ud_out = aps.format_verified_patch_output({"mod.py": dup_base}, patched, output_format="unified_diff")
    assert "--- a/mod.py" in ud_out and "+++ b/mod.py" in ud_out and "@@" in ud_out
    rt_ud = aps.apply_patch_candidate({"mod.py": dup_base}, ud_out, strict_exact=True, preferred_format="unified_diff")
    assert rt_ud.failed_hunks == 0
    assert rt_ud.patched_sources == patched


# ---------------------------------------------------------------------------
# 6. JS Patch Syntax + Sandbox Test (runs when Node is installed)
# ---------------------------------------------------------------------------

def test_js_patch_syntax_and_sandbox_scoring():
    js_base = (
        "function clamp(v, lo, hi) {\n"
        "  if (v < lo) return hi;\n"
        "  if (v > hi) return lo;\n"
        "  return v;\n"
        "}\n"
        "module.exports = { clamp };\n"
    )
    good_js = (
        "<<<<<<< SEARCH\n"
        "  if (v < lo) return hi;\n"
        "  if (v > hi) return lo;\n"
        "=======\n"
        "  if (v < lo) return lo;\n"
        "  if (v > hi) return hi;\n"
        ">>>>>>> REPLACE\n"
    )
    bad_js = (
        "<<<<<<< SEARCH\n"
        "  if (v < lo) return hi;\n"
        "=======\n"
        "  if (v < lo) return (((;\n"
        ">>>>>>> REPLACE\n"
    )
    nb = resolve_node_bin()
    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            {"clamp.js": js_base},
            [bad_js, good_js],
            ["const assert = require('node:assert/strict'); assert.equal(clamp(-5, 0, 10), 0); assert.equal(clamp(20, 0, 10), 10);"],
            node_bin=nb,
        )
    )
    assert ev.best is not None
    assert ev.best.candidate_index == 1
    if nb:
        assert ev.best.bug_kills == 1
        assert ev.scores[1].application.syntax_ok is False


# ---------------------------------------------------------------------------
# 7. End-to-End Orchestrator & Tool-Call Edit Validation
# ---------------------------------------------------------------------------

def test_run_surgical_patch_swarm_end_to_end_mocked_swarm():
    class _FakeProb:
        kind = "patch"
        contract = "Return ONLY exact SEARCH/REPLACE blocks."
        prompt = (
            "Fix all 5 bugs in `MiniLedger` below using ONLY SEARCH/REPLACE blocks:\n\n"
            f"{FIVE_BUG_LEDGER_SOURCE}"
        )

    class _FakeSwarm:
        def __init__(self):
            self.p = _FakeProb()
            self.lanes = 8
            self.model = "Inkling-2-Mini-NVFP4"
            self.specialist_endpoint = "http://fake-spec"
            self.specialist_model = "Qwen3.8-27B"
            self.accent_endpoint = None
            self.accent_model = None
            self.node = None
            self.matrix = []
            self.trace = []
            self.ask_calls = []

        async def _progress(self, msg: str):
            pass

        async def tournament(self, items):
            return items[0]

        async def ask(self, stage, operation, limit, budget=96, effort=None, use_specialist=False, use_accent=False, **kw):
            self.ask_calls.append(dict(stage=stage, effort=effort, use_specialist=use_specialist))
            if stage == "patch":
                if use_specialist:
                    return PATCH_FIX_3_TO_5
                # Primary emits bugs 1-3 WITH prose wrapper + `<<<<<<< SEARCH SEARCH` stutter!
                return "Here are the fixes:\n" + PATCH_FIX_1_TO_3.replace("<<<<<<< SEARCH", "<<<<<<< SEARCH SEARCH")
            if stage == "blind_test":
                idx = sum(1 for c in self.ask_calls if c["stage"] == "blind_test") - 1
                return FIVE_BUG_TESTS[idx % len(FIVE_BUG_TESTS)]
            return ""

    sw = _FakeSwarm()
    final_out = asyncio.run(aps.run_surgical_patch_swarm(sw, ["audit bounds", "audit state"]))

    # 1) Specialist MUST NOT have been forced to effort="none"!
    spec_patch_calls = [c for c in sw.ask_calls if c["stage"] == "patch" and c["use_specialist"]]
    assert spec_patch_calls and spec_patch_calls[0]["effort"] == "medium"

    # 2) Output MUST be clean zero-mangle SEARCH/REPLACE (no prose, no SEARCH SEARCH stutter!)
    assert "Here are the fixes" not in final_out
    assert "SEARCH SEARCH" not in final_out

    # 3) Must apply cleanly with strict_exact=True and pass ALL 5/5 bugs!
    rt = aps.apply_patch_candidate({"ledger.py": FIVE_BUG_LEDGER_SOURCE}, final_out, strict_exact=True)
    assert rt.failed_hunks == 0
    assert rt.syntax_ok is True
    ns = {}
    exec(rt.patched_sources["ledger.py"], ns)
    for t in FIVE_BUG_TESTS:
        exec(t, ns)

    # 4) Matrix recorded composed_winner=True
    assert sw.matrix and sw.matrix[-1]["stage"] == "patch_sandbox" and sw.matrix[-1].get("engine") == "patch_swarm_v2"
    assert sw.matrix[-1]["composed_winner"] is True


def test_validate_tool_patch_calls_and_elevation_on_bugfix_read_file():
    buggy_cache = (
        "class Cache:\n"
        "    def __init__(self, ttl=10.0):\n"
        "        self.ttl = ttl\n"
        "    def eff_ttl(self, ttl=None):\n"
        "        return ttl or self.ttl\n"
    )
    tools = [
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object"}}},
    ]
    messages = [
        {
            "role": "user",
            "content": (
                "pytest failed on cache.py:\n"
                "1) ttl=0.0 is treated as falsy default self.ttl!\n"
                "2) fix the bug via edit_file."
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "cache.py"})}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": buggy_cache},
    ]

    assert aps.should_elevate_tool_patch_turn(messages, tools) is True

    # Non-bug simple read must NOT elevate
    simple_msgs = [
        {"role": "user", "content": "Show me what is inside cache.py."},
        messages[1],
        messages[2],
    ]
    assert aps.should_elevate_tool_patch_turn(simple_msgs, tools) is False

    # 1) Good edit_file call passes + earns positive bonus
    good_tc = [
        {
            "id": "c2",
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": json.dumps(
                    {
                        "path": "cache.py",
                        "old_text": "        return ttl or self.ttl",
                        "new_text": "        return self.ttl if ttl is None else ttl",
                    }
                ),
            },
        }
    ]
    ok, errs, bonus = aps.validate_tool_patch_calls(good_tc, messages)
    assert ok is True and errs == [] and bonus > 0.0

    # 2) Bad old_text anchor MUST fail
    bad_anchor_tc = [
        {
            "id": "c3",
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": json.dumps(
                    {
                        "path": "cache.py",
                        "old_text": "        return non_existent_line",
                        "new_text": "        return 0",
                    }
                ),
            },
        }
    ]
    ok_a, errs_a, _ = aps.validate_tool_patch_calls(bad_anchor_tc, messages)
    assert ok_a is False and any("anchor failed" in e for e in errs_a)

    # 3) Syntax-breaking edit MUST fail
    bad_syn_tc = [
        {
            "id": "c4",
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": json.dumps(
                    {
                        "path": "cache.py",
                        "old_text": "        return ttl or self.ttl",
                        "new_text": "        return (ttl if",
                    }
                ),
            },
        }
    ]
    ok_s, errs_s, _ = aps.validate_tool_patch_calls(bad_syn_tc, messages)
    assert ok_s is False and any("syntax error" in e for e in errs_s)

    # 4) No-op edit MUST fail
    noop_tc = [
        {
            "id": "c5",
            "type": "function",
            "function": {
                "name": "edit_file",
                "arguments": json.dumps(
                    {
                        "path": "cache.py",
                        "old_text": "        return ttl or self.ttl",
                        "new_text": "        return ttl or self.ttl",
                    }
                ),
            },
        }
    ]
    ok_n, errs_n, _ = aps.validate_tool_patch_calls(noop_tc, messages)
    assert ok_n is False and any("no-op" in e for e in errs_n)


def test_stateful_safe_and_def_test_suite_splitting():
    # 1) Stateful OOP assertions must NOT be torn apart!
    stateful = (
        "ld = MiniLedger()\n"
        "assert ld.deposit(25) == 25\n"
        "assert ld.balance == 25\n"
    )
    exp_s, _, _ = aps._expand_test_suites([stateful], language="python")
    assert len(exp_s) == 1

    # 2) Pure functional multi-assert suite splits into atomic micro-tests
    pure = "assert compute(1) == 2\nassert compute(2) == 4\n"
    exp_p, _, _ = aps._expand_test_suites([pure], language="python")
    assert len(exp_p) == 2

    # 3) Multi `def test_*()` suite splits into independent runnable test snippets!
    def_suite = (
        "def test_one():\n"
        "    assert 1 + 1 == 2\n\n"
        "def test_two():\n"
        "    assert 2 + 2 == 4\n"
    )
    exp_d, _, _ = aps._expand_test_suites([def_suite], language="python")
    assert len(exp_d) == 2
    assert "test_one()" in exp_d[0] and "test_two()" in exp_d[1]


def test_regression_python_never_executes_in_node_even_when_node_bin_passed():
    base = "def inc(x: int) -> int:\n    return x - 1\n"
    good = "<<<<<<< SEARCH\n    return x - 1\n=======\n    return x + 1\n>>>>>>> REPLACE"
    bad = "<<<<<<< SEARCH\n    return x - 1\n=======\n    return x * 0\n>>>>>>> REPLACE"
    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            {"mod.py": base},
            [bad, good],
            ["assert inc(4) == 5"],
            candidate_labels=["bad", "good"],
            node_bin="/opt/homebrew/bin/node",
        )
    )
    assert ev.best is not None
    assert ev.best.label == "good"
    assert ev.best.module_loads_ok is True
    assert ev.best.bug_kills == 1
    assert ev.formatted_output == good


def test_regression_prose_questions_about_git_diff_are_not_patch_requests():
    for q in (
        "Explain what a git diff is in one sentence.",
        "What is a unified diff and how does patch work?",
        "Describe SEARCH/REPLACE blocks in code editors.",
    ):
        sp = aps.detect_patch_request(q, "")
        assert sp.is_patch is False, f"False positive patch detection on: {q!r}"


def test_unified_diff_uses_internal_search_replace_and_emits_canonical_difflib():
    """Unified diff prompts use SEARCH/REPLACE internally (no @@ line counting!), compose fixes,
    filter <problem> echoes, raise limits (6144/3072), and emit exact difflib.unified_diff!"""
    base_src = (
        "def parse_step(expr: str, hi: int) -> list[int]:\n"
        "    if '/' in expr:\n"
        "        start, step = expr.split('/')\n"
        "        return list(range(int(start), hi, int(step)))\n"
        "    return [int(expr)]\n\n"
        "def is_sunday(py_weekday: int) -> bool:\n"
        "    return py_weekday == 0\n"
    )

    class _FakeUDProb:
        kind = "patch"
        contract = "Output ONLY a valid standard unified diff (--- a/sched.py, +++ b/sched.py, @@ ... @@)."
        prompt = (
            "Audit `sched.py` below and output ONLY a valid unified diff fixing BOTH bugs:\n"
            "1. parse_step must include `hi` inclusive (`hi + 1`).\n"
            "2. is_sunday must check Python Sunday `py_weekday == 6`.\n\n"
            "# === FILE: sched.py ===\n"
            "```python\n"
            + base_src
            + "```\n"
        )

    class _FakeUDSwarm:
        def __init__(self):
            self.p = _FakeUDProb()
            self.lanes = 8
            self.model = "Inkling-2-Mini-NVFP4"
            self.specialist_endpoint = "http://fake-spec"
            self.specialist_model = "Qwen3.8-27B"
            self.accent_endpoint = None
            self.accent_model = None
            self.node = "/opt/homebrew/bin/node"
            self.matrix = []
            self.trace = []
            self.ask_calls = []

        async def _progress(self, msg: str):
            pass

        async def tournament(self, items):
            return items[0]

        async def ask(self, stage, operation, limit, budget=96, effort=None, use_specialist=False, use_accent=False, **kw):
            self.ask_calls.append(dict(stage=stage, op=operation, limit=limit, effort=effort, use_specialist=use_specialist))
            if stage == "patch":
                if use_specialist:
                    # Specialist emits SEARCH/REPLACE fixing Bug 2
                    return (
                        "<<<<<<< SEARCH\n"
                        "def is_sunday(py_weekday: int) -> bool:\n"
                        "    return py_weekday == 0\n"
                        "=======\n"
                        "def is_sunday(py_weekday: int) -> bool:\n"
                        "    return py_weekday == 6\n"
                        ">>>>>>> REPLACE"
                    )
                p_idx = sum(1 for c in self.ask_calls if c["stage"] == "patch" and not c["use_specialist"]) - 1
                if p_idx == 0:
                    # Simulate a <problem> echo truncation from lane 0 -> MUST be filtered out!
                    return "<problem>\nAudit `sched.py` below...\n</problem>"
                # Lane 1+ emits SEARCH/REPLACE fixing Bug 1
                return (
                    "<<<<<<< SEARCH\n"
                    "        return list(range(int(start), hi, int(step)))\n"
                    "=======\n"
                    "        return list(range(int(start), hi + 1, int(step)))\n"
                    ">>>>>>> REPLACE"
                )
            if stage == "blind_test":
                idx = sum(1 for c in self.ask_calls if c["stage"] == "blind_test") - 1
                if idx == 0:
                    return "<problem>echoed test</problem>"
                if idx % 2 == 1:
                    return "assert parse_step('0/5', 10) == [0, 5, 10]"
                return "assert is_sunday(6) is True and is_sunday(0) is False"
            return ""

    sw = _FakeUDSwarm()
    out = asyncio.run(aps.run_surgical_patch_swarm(sw, ["check ranges", "check weekday"]))

    # 1) Internal patch lanes were instructed to emit SEARCH/REPLACE (not hand-count @@!) with limit=6144
    patch_calls = [c for c in sw.ask_calls if c["stage"] == "patch"]
    assert patch_calls and all(c["limit"] >= 6144 for c in patch_calls)
    assert all("SEARCH/REPLACE" in c["op"] for c in patch_calls)

    # 2) Blind test lanes received raised limit=3072 (no 1600 truncation!)
    test_calls = [c for c in sw.ask_calls if c["stage"] == "blind_test"]
    assert test_calls and all(c["limit"] >= 3072 for c in test_calls)

    # 3) Output is a clean canonical unified diff (NO <problem> echo, NO SEARCH/REPLACE markers!)
    assert "<problem>" not in out
    assert "<<<<<<< SEARCH" not in out
    assert "--- a/sched.py" in out and "+++ b/sched.py" in out and "@@" in out

    # 4) Unified diff round-trips cleanly with strict_exact=True and fixes BOTH bugs (composed!)
    rt = aps.apply_patch_candidate({"sched.py": base_src}, out, strict_exact=True, preferred_format="unified_diff")
    assert rt.failed_hunks == 0
    assert rt.syntax_ok is True
    ns = {}
    exec(rt.patched_sources["sched.py"], ns)
    assert ns["parse_step"]("0/5", 10) == [0, 5, 10]
    assert ns["is_sunday"](6) is True and ns["is_sunday"](0) is False
    assert sw.matrix and sw.matrix[-1]["composed_winner"] is True


def test_echo_candidate_never_returned_over_applied_patch():
    base = "def dbl(x: int) -> int:\n    return x + 1\n"
    echo = "<problem>\nFix dbl\n</problem>"
    good = "<<<<<<< SEARCH\n    return x + 1\n=======\n    return x * 2\n>>>>>>> REPLACE"
    ev = asyncio.run(
        aps.score_patch_candidates_executable(
            {"m.py": base},
            [echo, good],
            ["assert dbl(4) == 8"],
            candidate_labels=["echo", "good"],
        )
    )
    assert ev.best is not None
    assert ev.best.label == "good"
    assert "<problem>" not in ev.formatted_output
