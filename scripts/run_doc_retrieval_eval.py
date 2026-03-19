"""Run the Document Retrieval evaluator for search quality metrics.

Evaluates retrieval quality using ground-truth relevance labels (qrels) and
produces composite metrics: Fidelity, NDCG, XDCG, Max Relevance, Holes.

Usage:
    python scripts/run_doc_retrieval_eval.py                          # uploads dataset, then evaluates
    python scripts/run_doc_retrieval_eval.py --dataset-id <file_id>   # reuse an already-uploaded dataset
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
doc_dataset_name = os.environ.get(
    "DOC_RETRIEVAL_DATASET_NAME", "doc-retrieval-eval-dataset"
)
doc_dataset_version = os.environ.get("DOC_RETRIEVAL_DATASET_VERSION", "2")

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
        name=doc_dataset_name,
        version=doc_dataset_version,
        file_path="./data/doc_retrieval_data.jsonl",
    )
    data_id = data.id
    print(f"Uploaded dataset: {data_id}")

# ---------------------------------------------------------------------------
# Data schema – matches JSONL fields for document retrieval
# ---------------------------------------------------------------------------
data_source_config = DataSourceConfigCustom(
    type="custom",
    item_schema={
        "type": "object",
        "properties": {
            "retrieval_ground_truth": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "document_id": {"type": "string"},
                        "query_relevance_label": {"type": "integer"},
                    },
                },
            },
            "retrieved_documents": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "document_id": {"type": "string"},
                        "relevance_score": {"type": "number"},
                    },
                },
            },
        },
        "required": ["retrieval_ground_truth", "retrieved_documents"],
    },
)

# ---------------------------------------------------------------------------
# Document Retrieval evaluator
# Reference: https://learn.microsoft.com/azure/foundry/concepts/evaluation-evaluators/rag-evaluators#document-retrieval
# ---------------------------------------------------------------------------
testing_criteria = [
    {
        "type": "azure_ai_evaluator",
        "name": "document_retrieval",
        "evaluator_name": "builtin.document_retrieval",
        "initialization_parameters": {
            "ground_truth_label_min": 1,
            "ground_truth_label_max": 5,
        },
        "data_mapping": {
            "retrieval_ground_truth": "{{item.retrieval_ground_truth}}",
            "retrieved_documents": "{{item.retrieved_documents}}",
        },
    },
]

# ---------------------------------------------------------------------------
# Create evaluation + run
# ---------------------------------------------------------------------------
print("\nCreating Document Retrieval evaluation...")
eval_object = client.evals.create(
    name="Document Retrieval Evaluation",
    data_source_config=data_source_config,
    testing_criteria=testing_criteria,
)
print(f"Eval created: {eval_object.id}")

print("Starting evaluation run...")
eval_run = client.evals.runs.create(
    eval_id=eval_object.id,
    name="doc-retrieval-eval-run",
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
print(f" Document Retrieval Results ({len(output_items)} items)")
print(f"{'='*60}")

for item in output_items:
    print(f"\n--- Item: {item.id} ---")
    if hasattr(item, "results") and item.results:
        for result in item.results:
            if isinstance(result, dict):
                metric = result.get("metric", result.get("name", "?"))
                score = result.get("score", "N/A")
                label = result.get("label", "N/A")
                passed = result.get("passed", "N/A")
            else:
                metric = getattr(result, "metric", None) or getattr(result, "name", "?")
                score = getattr(result, "score", "N/A")
                label = getattr(result, "label", "N/A")
                passed = getattr(result, "passed", "N/A")
            print(f"  {metric}: score={score}, label={label}, passed={passed}")
