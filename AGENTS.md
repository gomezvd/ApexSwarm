# ApexSwarm — Agent Instructions (`AGENTS.md`)

## 1. Canonical Benchmark Documentation & JSON Results Registry (MANDATORY)

All agents operating in this repository MUST know and maintain the canonical benchmark files:

- **Benchmark Reference & Results Tables:** `Benchs.md` (at the root of `ApexSwarm/`)
- **Structured JSON Results Database:** `benchmarks/bench_results.json`
- **Registry Synchronizer CLI:** `scripts/update_benchs.py`

**Mandatory Rule after ANY Benchmark Measurement:**
Whenever you run any evaluation or benchmark (`scripts/llm_eval_catalog_v3.py`, `scripts/bench_real_work.py`, `scripts/apex_engine_bench.py`, `scripts/bench_jev_router_eval.py`, `scripts/bench_apex_tools_real.py`, or any new benchmark suite), you **MUST**:
1. Record the run in `benchmarks/bench_results.json` including **date/ISO timestamp, machine ID + chip + RAM GB, `ApexSwarm` version + git commit, engine, and model/quantization**.
2. Regenerate the Markdown tables in `Benchs.md` using `scripts/update_benchs.py`:
   ```bash
   python scripts/update_benchs.py \
     --ingest-v3 /path/to/catalog.json \
     --machine-id <machine-id> --chip "<Apple M5 Max | Apple M4 Pro | ...>" --ram-gb <128|48> \
     --apex-version "v0.3.0 / v5.2" --git-commit "$(git rev-parse --short HEAD)"
   ```
   *(Use `--ingest-real-work` for `bench_real_work.py`, `--ingest-lanes` for multi-lane scaling, or `--render` after adding a custom suite).*
3. If you introduce a **new benchmark script**, add its in-depth methodology and task breakdown to Section 2 of `Benchs.md`.

## 2. Core Engineering & Isolation Rules

- **Surgical edits only:** Never overwrite an entire source file when making incremental changes; apply minimal, verified edits and run `pytest`.
- **Tool-calling with local Qwen models:** Always enforce `enable_thinking=False` (`chat_template_kwargs={"enable_thinking": False}`) when `tools` are present to avoid the empty-arguments write bug.
- **Repository isolation:** Never commit private client names, internal proxy hostnames, or API keys into `ApexSwarm` code, tests, or documentation.
