"""CLI entrypoint for the Marketing Budget Allocation Agent and Evaluator."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import process_request
from config import (
    DEFAULT_INPUT_CSV,
    DEFAULT_OUTPUT_CSV,
    EVAL_DIR,
    SAMPLE_INPUT_CSV,
)
from evaluator import REQUIRED_COLUMNS, run_evaluation
from llm_client import LLMClient, UsageTracker
from tools import EvidenceStore


def run_pipeline(
    input_csv: Path,
    output_csv: Path,
    use_llm: bool = True,
    limit: int | None = None,
    workers: int = 1,
) -> None:
    with input_csv.open("r", encoding="utf-8") as f:
        requests = list(csv.DictReader(f))
    if limit is not None:
        requests = requests[:limit]

    tracker = UsageTracker()
    llm = LLMClient(tracker=tracker) if use_llm else None
    if llm and not llm.is_available:
        print("No LLM API key found in environment; running in deterministic mode.")
        llm = None
    elif llm:
        print(f"Using LLM provider={llm.provider}, model={llm.model}")

    rows_by_idx: dict[int, dict[str, str]] = {}

    if workers <= 1 or llm is None:
        store = EvidenceStore()
        try:
            for idx, req in enumerate(requests):
                rows_by_idx[idx] = process_request(store, req, llm=llm, save_trace=True)
                if (idx + 1) % 50 == 0 or (idx + 1) == len(requests):
                    print(f"Processed {idx + 1}/{len(requests)} requests...")
        finally:
            store.close()
    else:
        def _task(idx_req: tuple[int, dict[str, str]]) -> tuple[int, dict[str, str]]:
            idx, req = idx_req
            local_store = EvidenceStore()
            try:
                return idx, process_request(local_store, req, llm=llm, save_trace=True)
            finally:
                local_store.close()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_task, (i, r)) for i, r in enumerate(requests)]
            done_cnt = 0
            for fut in as_completed(futures):
                idx, row = fut.result()
                rows_by_idx[idx] = row
                done_cnt += 1
                if done_cnt % 25 == 0 or done_cnt == len(requests):
                    print(f"Processed {done_cnt}/{len(requests)} requests...")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for idx in range(len(requests)):
            writer.writerow(rows_by_idx[idx])

    eval_summary = run_evaluation(
        input_csv,
        output_csv,
        EVAL_DIR / "evaluation.md",
        llm=llm,
        judge_limit=25,
    )

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    usage_path = EVAL_DIR / "usage_report.md"
    usage_path.write_text(tracker.render_markdown(len(requests)), encoding="utf-8", newline="\n")
    if llm:
        llm.close()

    print(
        f"Done! Wrote {output_csv} ({len(requests)} rows). "
        f"Eval: {eval_summary['pass']} PASS, {eval_summary['warn']} WARN, {eval_summary['fail']} FAIL."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Marketing Budget Allocation Agent & Evaluator")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV, help="Input requests CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV, help="Output CSV path")
    parser.add_argument("--sample", action="store_true", help="Run on sample_marketing_requests.csv")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of requests")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM calls (deterministic mode)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent workers for LLM calls")
    parser.add_argument("--eval-only", action="store_true", help="Only run evaluator on existing output")
    args = parser.parse_args()

    input_csv = SAMPLE_INPUT_CSV if args.sample else args.input
    if args.eval_only:
        summary = run_evaluation(input_csv, args.output, EVAL_DIR / "evaluation.md")
        print("Evaluation summary:", summary)
    else:
        run_pipeline(
            input_csv=input_csv,
            output_csv=args.output,
            use_llm=not args.no_llm,
            limit=args.limit,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
