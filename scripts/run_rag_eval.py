"""Run core RAG evaluators: Groundedness, Relevance, Retrieval, Response Completeness.

Usage:
    python scripts/run_rag_eval.py                          # uploads dataset, then evaluates
    python scripts/run_rag_eval.py --dataset-id <file_id>   # reuse an already-uploaded dataset
"""

import argparse
import os
import time

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv
from openai.types.eval_create_params import DataSourceConfigCustom
from openai.types.evals.create_eval_jsonl_run_data_source_param import (
    CreateEvalJSONLRunDataSourceParam,
    SourceFileID,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
endpoint = os.environ["AZURE_AI_PROJECT_ENDPOINT"]
model_deployment = os.environ["AZURE_AI_MODEL_DEPLOYMENT_NAME"]
dataset_name = os.environ.get("DATASET_NAME", "rag-eval-dataset")
dataset_version = os.environ.get("DATASET_VERSION", "1")

# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------
project_client = AIProjectClient(
    endpoint=endpoint,
    credential=DefaultAzureCredential(),
)
client = project_client.get_openai_client()

# ---------------------------------------------------------------------------
# Dataset – upload or reuse
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--dataset-id", help="Reuse an already-uploaded dataset file ID")
args = parser.parse_args()

if args.dataset_id:
    data_id = args.dataset_id
    print(f"Reusing dataset: {data_id}")
else:
    data = project_client.datasets.upload_file(
        name=dataset_name,
        version=dataset_version,
        file_path="./data/rag_test_data.jsonl",
    )
    data_id = data.id
    print(f"Uploaded dataset: {data_id}")

# ---------------------------------------------------------------------------
# Data schema – matches JSONL fields
# ---------------------------------------------------------------------------
data_source_config = DataSourceConfigCustom(
    type="custom",
    item_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "context": {"type": "string"},
            "response": {"type": "string"},
            "ground_truth": {"type": "string"},
        },
        "required": ["query", "context", "response", "ground_truth"],
    },
)

# ---------------------------------------------------------------------------
# RAG evaluators (testing criteria)
# Reference: https://learn.microsoft.com/azure/foundry/concepts/evaluation-evaluators/rag-evaluators
# ---------------------------------------------------------------------------
testing_criteria = [
    {
        "type": "azure_ai_evaluator",
        "name": "groundedness",
        "evaluator_name": "builtin.groundedness",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "context": "{{item.context}}",
            "response": "{{item.response}}",
        },
    },
    {
        "type": "azure_ai_evaluator",
        "name": "relevance",
        "evaluator_name": "builtin.relevance",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "query": "{{item.query}}",
            "response": "{{item.response}}",
        },
    },
    {
        "type": "azure_ai_evaluator",
        "name": "retrieval",
        "evaluator_name": "builtin.retrieval",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "query": "{{item.query}}",
            "context": "{{item.context}}",
        },
    },
    {
        "type": "azure_ai_evaluator",
        "name": "response_completeness",
        "evaluator_name": "builtin.response_completeness",
        "initialization_parameters": {"deployment_name": model_deployment},
        "data_mapping": {
            "ground_truth": "{{item.ground_truth}}",
            "response": "{{item.response}}",
        },
    },
]

# ---------------------------------------------------------------------------
# Create evaluation + run
# ---------------------------------------------------------------------------
print("\nCreating evaluation...")
eval_object = client.evals.create(
    name="RAG Evaluation",
    data_source_config=data_source_config,
    testing_criteria=testing_criteria,
)
print(f"Eval created: {eval_object.id}")

print("Starting evaluation run...")
eval_run = client.evals.runs.create(
    eval_id=eval_object.id,
    name="rag-eval-run",
    data_source=CreateEvalJSONLRunDataSourceParam(
        type="jsonl",
        source=SourceFileID(type="file_id", id=data_id),
    ),
)
print(f"Run started: {eval_run.id}")

# ---------------------------------------------------------------------------
# Poll for completion
# ---------------------------------------------------------------------------
print("\nWaiting for evaluation to complete...")
while True:
    run = client.evals.runs.retrieve(run_id=eval_run.id, eval_id=eval_object.id)
    if run.status in ("completed", "failed"):
        break
    print(f"  Status: {run.status}")
    time.sleep(10)

if run.status == "failed":
    print(f"\nEvaluation run FAILED: {run.error}")
    raise SystemExit(1)

# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------
print(f"\nEvaluation run COMPLETED")
print(f"  Eval ID:  {eval_object.id}")
print(f"  Run ID:   {run.id}")
print(f"  Report:   {run.report_url}")

output_items = list(
    client.evals.runs.output_items.list(run_id=run.id, eval_id=eval_object.id)
)

print(f"\n{'='*60}")
print(f" Results ({len(output_items)} items)")
print(f"{'='*60}")

for item in output_items:
    print(f"\n--- Item: {item.id} ---")
    if hasattr(item, "results") and item.results:
        for result in item.results:
            if isinstance(result, dict):
                name = result.get("name", "?")
                score = result.get("score", "N/A")
                label = result.get("label", "N/A")
                reason = result.get("reason", "")
            else:
                name = getattr(result, "name", "?")
                score = getattr(result, "score", "N/A")
                label = getattr(result, "label", "N/A")
                reason = getattr(result, "reason", "") or ""
            print(f"  {name}: score={score}, label={label}")
            if reason:
                print(f"    reason: {reason[:120]}")
