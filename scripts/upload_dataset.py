"""Upload JSONL test datasets to Azure AI Foundry project."""

import os
import sys

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv()

endpoint = os.environ["AZURE_AI_PROJECT_ENDPOINT"]
dataset_name = os.environ.get("DATASET_NAME", "rag-eval-dataset")
dataset_version = os.environ.get("DATASET_VERSION", "1")
doc_retrieval_dataset_name = os.environ.get(
    "DOC_RETRIEVAL_DATASET_NAME", "doc-retrieval-eval-dataset"
)
doc_retrieval_dataset_version = os.environ.get("DOC_RETRIEVAL_DATASET_VERSION", "1")

project_client = AIProjectClient(
    endpoint=endpoint,
    credential=DefaultAzureCredential(),
)

# Upload RAG test dataset
rag_data = project_client.datasets.upload_file(
    name=dataset_name,
    version=dataset_version,
    file_path="./data/rag_test_data.jsonl",
)
print(f"RAG dataset uploaded: name={dataset_name}, version={dataset_version}, id={rag_data.id}")

# Upload document retrieval dataset
doc_data = project_client.datasets.upload_file(
    name=doc_retrieval_dataset_name,
    version=doc_retrieval_dataset_version,
    file_path="./data/doc_retrieval_data.jsonl",
)
print(f"Doc retrieval dataset uploaded: name={doc_retrieval_dataset_name}, version={doc_retrieval_dataset_version}, id={doc_data.id}")

print("\nDataset IDs for use in evaluation scripts:")
print(f"  RAG_DATASET_ID={rag_data.id}")
print(f"  DOC_RETRIEVAL_DATASET_ID={doc_data.id}")
