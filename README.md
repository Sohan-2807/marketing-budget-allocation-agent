# Marketing Budget Allocation Agent & Evaluator

> Built for the **HackerRank Orchestrate — December 2026 Hackathon** (*"Are the Campaigns Working?"*).

An end-to-end **hybrid VLM/LLM Marketing Decision Agent** and **Independent Evaluator** that allocates campaign budgets across **30 client campaigns** and **500 marketing requests**, grounded strictly in evidence available up to each client's decision cutoff date (`as_of`).

---

## The Problem

A marketing agency manages 30 client campaigns across multiple markets, platforms, and creative variants (copy, images, and videos). For each request, the agent must act as a senior media buyer and analyst:

- **Optimize a primary business objective** (one of `cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`).
- **Protect a secondary safety limit** (e.g., `seven_day_uninstall_rate <= 10%` or `intended_audience_share_of_delivered_guides >= 80%`).
- **Respect strict temporal cutoffs (`as_of`):** Never use reports, ad limits, or deliveries published after the decision date.
- **Handle messy, incomplete, and misleading data:** Ignore high-click/zero-conversion vanity traps, refuse to fund `pending` or `unavailable` cohorts, enforce scope and ad-level spend/capacity caps, and leave unsupported budget unallocated with a clear explanation of what is missing.
- **Inspect creatives & A/B tests:** Analyze completed A/B comparisons, inspect local `.jpg`/`.mp4` creative assets and timestamped video engagement, and propose controlled follow-up A/B tests (including cost and budget feasibility).
- **Evaluate every decision independently:** Audit evidence provenance, metric math, constraint satisfaction, optimality, and qualitative reasoning across all 500 requests.

---

## How I Built It (Architecture)

To combine **zero-hallucination financial/constraint accuracy** with **multimodal creative & natural-language reasoning**, I designed a 5-layer hybrid pipeline:

```text
  Client Request (case_id, campaign_id, as_of, budget_usd, objective, secondary_limit)
         │
         ▼
  [1] Cutoff-Safe Evidence Retriever (code/tools.py)
         │  Queries 8 SQLite DBs, campaign briefs, & local media strictly <= as_of
         ▼
  [2] Deterministic Metric & Constraint Engine (code/metrics.py)
         │  Computes primary/secondary metrics, statuses, caps, A/B arms, & optimal baseline
         ▼
  [3] Multimodal VLM/LLM Layer (code/llm_client.py, code/agent.py)
         │  Sends verified evidence + .jpg/.mp4 media to Gemini (with deterministic fallback)
         ▼
  [4] Hard Verification Guardrail (code/agent.py, code/main.py)
         │  Enforces budget sum, caps, limits, & valid source IDs -> output.csv
         ▼
  [5] Independent Evaluator & Test Suite (code/evaluator.py, code/test_*.py)
            Re-queries SQLite + LLM-as-a-judge + adversarial tests -> evaluation.md
```

### Repository Structure

- [`code/config.py`](code/config.py): Path resolution, `.env` loading, and model token pricing.
- [`code/tools.py`](code/tools.py): Read-only `EvidenceStore` and `retrieve_case_evidence()` across campaign briefs, 8 SQLite databases (`case_scopes`, `ad_limits`, `ads`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`), explicitly referenced benchmark deliveries, and local `.jpg`/`.mp4` media paths.
- [`code/metrics.py`](code/metrics.py): Deterministic computation for `cost_per_outcome`, `max_confirmed_outcomes` (including whole-block projections), and `net_value` (including per-order contribution terms in `ad_limits.reason`), `<=`/`>=` secondary limit checks, `confirmed`/`pending`/`unavailable` status tagging, A/B test arm pooling, and constraint-aware allocation solving.
- [`code/llm_client.py`](code/llm_client.py): Lightweight `httpx`-based REST client supporting Google Gemini (multimodal `.jpg`/`.mp4`) and OpenAI, with `429`/`503` exponential backoff and token/cost tracking (`code/evaluation/usage_report.md`).
- [`code/agent.py`](code/agent.py): Orchestrates retrieval, metric solving, VLM/LLM synthesis, deterministic fallback, hard constraint verification (`_validate_llm_allocations()`), and output formatting.
- [`code/evaluator.py`](code/evaluator.py): Independently recomputes ground-truth metrics from SQLite, validates `evidence_refs_json` provenance, checks budget/cap/secondary limits and optimality, and runs LLM-as-a-judge qualitative scoring (`code/evaluation/evaluation.md`).
- [`code/main.py`](code/main.py): CLI runner (`--sample`, `--limit`, `--no-llm`, `--workers`, `--eval-only`) producing `output.csv`, `code/evaluation/evaluation.md`, and `code/evaluation/usage_report.md`.
- [`code/test_agent.py`](code/test_agent.py) & [`code/test_evaluator.py`](code/test_evaluator.py): Behavioral and adversarial unit tests.

---

## Verified Results

- **Worked Sample Benchmark (37 cases):** `37/37` exact allocation and metric match against `dataset/sample_output.csv`.
- **Automated Unit & Adversarial Tests:** `15/15` passing (`8` multi-client, click-trap, pending-data, and creative-version tests in `test_agent.py` + `7` adversarial evaluator tests in `test_evaluator.py`).
- **Full 500-Request Evaluation:** `495 PASS, 5 WARN, 0 FAIL` in [`code/evaluation/evaluation.md`](code/evaluation/evaluation.md).
- **Model Usage (`gemini-3.5-flash-lite`):** `224` model calls, `1,310,173` input tokens, `186,020` output tokens (`1,496,193` total tokens), `$0.205425` estimated cost (`$0.000411`/request) in [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md). *(Requests encountering `429` rate limits under concurrency fell back cleanly to the verified deterministic synthesizer.)*

---

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r code/requirements.txt
   ```

2. **Configure API key (optional — runs in deterministic mode if omitted):**
   ```bash
   cp .env.example .env
   # Add GEMINI_API_KEY=... or OPENAI_API_KEY=... to .env
   ```

3. **Run tests:**
   ```bash
   python -m unittest discover -s code -p "test_*.py" -v
   ```

4. **Run on the 37 sample requests or all 500 requests:**
   ```bash
   # Sample run
   python code/main.py --sample --output code/evaluation/sample_run_output.csv

   # Full 500-request run (generates output.csv, evaluation.md, and usage_report.md)
   python code/main.py --workers 4
   ```
