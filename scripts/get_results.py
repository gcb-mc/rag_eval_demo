"""Retrieve and display results from a completed evaluation run.

Usage:
    python scripts/get_results.py --eval-id <eval_id> --run-id <run_id>
"""

import argparse
import os

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

parser = argparse.ArgumentParser(description="Retrieve evaluation run results")
parser.add_argument("--eval-id", required=True, help="Evaluation ID (e.g. eval_abc123)")
parser.add_argument("--run-id", required=True, help="Evaluation run ID (e.g. run_xyz789)")
args = parser.parse_args()

endpoint = os.environ["AZURE_AI_PROJECT_ENDPOINT"]

project_client = AIProjectClient(
    endpoint=endpoint,
    credential=DefaultAzureCredential(),
)
client = project_client.get_openai_client()

# ---------------------------------------------------------------------------
# Retrieve run status
# ---------------------------------------------------------------------------
run = client.evals.runs.retrieve(run_id=args.run_id, eval_id=args.eval_id)

print(f"Eval ID:    {args.eval_id}")
print(f"Run ID:     {args.run_id}")
print(f"Status:     {run.status}")
print(f"Report URL: {run.report_url}")

if run.status == "failed":
    print(f"Error: {run.error}")
    raise SystemExit(1)

if run.status != "completed":
    print(f"\nRun is still {run.status}. Re-run this script once it finishes.")
    raise SystemExit(0)

# ---------------------------------------------------------------------------
# Retrieve per-item results
# ---------------------------------------------------------------------------
output_items = list(
    client.evals.runs.output_items.list(run_id=args.run_id, eval_id=args.eval_id)
)

print(f"\n{'='*60}")
print(f" Results ({len(output_items)} items)")
print(f"{'='*60}")

# Aggregate pass/fail counts per evaluator
evaluator_stats: dict[str, dict[str, int]] = {}

for item in output_items:
    print(f"\n--- Item: {item.id} ---")
    if hasattr(item, "results") and item.results:
        for result in item.results:
            # Handle both Pydantic objects and dicts
            if isinstance(result, dict):
                name = result.get("name", result.get("metric", "unknown"))
                score = result.get("score", "N/A")
                label = result.get("label", "N/A")
                passed = result.get("passed", None)
                reason = result.get("reason", "")
            else:
                name = getattr(result, "name", None) or getattr(result, "metric", "unknown")
                score = getattr(result, "score", "N/A")
                label = getattr(result, "label", "N/A")
                passed = getattr(result, "passed", None)
                reason = getattr(result, "reason", "") or ""

            print(f"  {name}: score={score}, label={label}")
            if reason:
                print(f"    reason: {reason[:150]}")

            # Track aggregate stats
            if name not in evaluator_stats:
                evaluator_stats[name] = {"passed": 0, "failed": 0, "total": 0}
            evaluator_stats[name]["total"] += 1
            if passed is True or label == "pass":
                evaluator_stats[name]["passed"] += 1
            elif passed is False or label == "fail":
                evaluator_stats[name]["failed"] += 1

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
if evaluator_stats:
    print(f"\n{'='*60}")
    print(f" Aggregate Summary")
    print(f"{'='*60}")
    print(f"{'Evaluator':<30} {'Passed':<10} {'Failed':<10} {'Pass Rate':<10}")
    print(f"{'-'*60}")
    for name, stats in evaluator_stats.items():
        total = stats["total"]
        passed = stats["passed"]
        rate = f"{passed / total:.0%}" if total > 0 else "N/A"
        print(f"{name:<30} {passed:<10} {stats['failed']:<10} {rate:<10}")
