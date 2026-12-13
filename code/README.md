# Marketing Budget Allocation Agent & Evaluator

## Architecture

- `config.py`: Resolves repository/dataset paths, loads `.env` if present, and defines model token pricing.
- `tools.py`: Read-only SQLite + Markdown brief + media retrieval layer (`EvidenceStore` & `retrieve_case_evidence`) strictly enforcing `reported_on <= as_of` and `effective_on <= as_of` cutoffs.
- `metrics.py`: Deterministic metric computation (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`), secondary metric limit checking (`<=` / `>=`), A/B test arm aggregation (`analyze_ab_tests`), and constraint-aware allocation solver (`solve_baseline_allocations`) supporting per-scope caps, `ad_limits`, and whole-block booking rules.
- `llm_client.py`: Lightweight `httpx`-based REST client supporting Google Gemini (with multimodal image/video support) and OpenAI, plus `UsageTracker` for `evaluation/usage_report.md`.
- `agent.py`: Orchestrates retrieval, metric/constraint solving, optional LLM creative/comparison synthesis, deterministic output verification, and per-case trace saving (`evaluation/traces/<case_id>.json`).
- `evaluator.py`: Evaluates every `case_id` across schema/JSON validity, evidence provenance, metric accuracy, A/B comparison coverage, budget conservation, eligibility, caps, and secondary limits, writing `evaluation/evaluation.md`.
- `main.py`: CLI entrypoint that generates `output.csv`, `evaluation/usage_report.md`, and `evaluation/evaluation.md`.

## Setup

```bash
pip install -r code/requirements.txt
```

To enable VLM/LLM reasoning, multimodal `.jpg`/`.mp4` media inspection, and LLM-as-a-judge evaluation, set either `GEMINI_API_KEY` (default model `gemini-3.5-flash-lite`) or `OPENAI_API_KEY` (default model `gpt-4o-mini`) in your environment or `.env` file. Without an API key, the agent runs in deterministic mode.

## Reproduce `output.csv`

From the repository root:

```bash
python code/main.py
```

To run on the 37 sample requests first:

```bash
python code/main.py --sample --output code/evaluation/sample_run_output.csv
```

To run only the evaluator on an existing `output.csv`:

```bash
python code/main.py --eval-only
```

## How Comparisons, Evaluation, and Reproducibility Work

- **Comparisons:** `analyze_ab_tests()` joins `ab_tests.sqlite` arms to `delivery_report`, `outcome_reports`, and `secondary_reports` filtered by `as_of`, pooling multi-delivery arms and checking secondary limits per arm.
- **Evaluator:** `evaluator.py` independently recomputes ground-truth metrics and constraints from the SQLite databases and verifies every row of `output.csv` and its trace in `evaluation/traces/`, issuing `PASS`, `WARN`, or `FAIL` in `evaluation/evaluation.md`.
- **Reproducibility & Costs:** Deterministic retrieval, metric math, and budget/cap enforcement ensure reproducible allocations and zero arithmetic drift. When an LLM is enabled (`temperature=0.1`), token counts and estimated USD costs are logged in `evaluation/usage_report.md`.
