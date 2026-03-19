# RAG Evaluation with Azure AI Foundry (Code-First)

Run all RAG evaluators from the [Azure AI Foundry evaluator catalog](https://learn.microsoft.com/azure/foundry/concepts/evaluation-evaluators/rag-evaluators) using a code-first approach with the Python SDK.

This project includes a pipeline that extracts text from a `.docx` document, indexes it into Azure AI Search, generates evaluation datasets using GPT-4o, and runs cloud-based evaluations — all from scripts.

## Evaluators

### System Evaluation (response quality)

| Evaluator | What it measures | Scale |
|-----------|-----------------|-------|
| **Groundedness** | Is the response grounded in the provided context without fabrication? | 1-5 (pass ≥ 3) |
| **Relevance** | Does the response accurately address the user's query? | 1-5 (pass ≥ 3) |
| **Response Completeness** | Does the response cover all critical info from ground truth? | 1-5 (pass ≥ 3) |

### Process Evaluation (retrieval quality)

| Evaluator | What it measures | Scale |
|-----------|-----------------|-------|
| **Retrieval** | How relevant are the retrieved context chunks to the query? | 1-5 (pass ≥ 3) |
| **Document Retrieval** | Search quality metrics comparing retrieved docs against ground truth labels | Fidelity, NDCG, XDCG, Max Relevance, Holes |

## Prerequisites

- Python 3.10+
- [Azure CLI](https://aka.ms/installazurecli)
- [Azure Developer CLI (azd)](https://aka.ms/azure-dev/install)
- An Azure subscription with Contributor or Azure AI Owner role

## Setup

### 1. Provision Azure infrastructure

The `infra-setup/` directory uses the [`azd-ai-starter-basic`](https://github.com/Azure-Samples/azd-ai-starter-basic) template and provisions:

- **Azure AI Foundry** account + project
- **Azure AI Search** (Basic SKU) — used to index and query document chunks
- **Azure Storage** account — required by the Search module
- **Application Insights** — monitoring
- **RBAC** — Azure AI User, Search Index Data Contributor, etc.

```bash
# Login
az login
azd auth login

# Navigate to the infra directory
cd infra-setup

# Initialize from the starter template
azd init -t https://github.com/Azure-Samples/azd-ai-starter-basic -e rag-eval --no-prompt

# Tell azd to provision AI Search and Storage as dependent resources
azd env set AI_PROJECT_DEPENDENT_RESOURCES '[{"resource":"storage","connectionName":"storage-connection"},{"resource":"azure_ai_search","connectionName":"azure-ai-search-connection"}]'

# Provision infrastructure
azd provision --no-prompt

# View outputs (endpoint, search service name, etc.)
azd env get-values
```

### 2. Deploy a GPT model

Deploy a model (e.g. `gpt-4o`) in the [AI Foundry portal](https://ai.azure.com) or via CLI. This model is used as the LLM judge for AI-assisted evaluators and for generating ground-truth answers.

### 3. Assign Search Service Contributor role

The Bicep template assigns Search Index Data Contributor. You also need Search Service Contributor to create indexes programmatically:

```bash
az role assignment create \
  --assignee "<your-user-or-sp-object-id>" \
  --role "Search Service Contributor" \
  --scope "/subscriptions/<sub-id>/resourceGroups/<rg>/providers/Microsoft.Search/searchServices/<search-name>"
```

### 4. Configure environment

```bash
cp .env.sample .env
```

Edit `.env` with your values (all values are printed by `azd env get-values`):

```ini
AZURE_AI_PROJECT_ENDPOINT=https://<account>.services.ai.azure.com/api/projects/<project>
AZURE_AI_MODEL_DEPLOYMENT_NAME=gpt-4o
DATASET_NAME=rag-eval-dataset
DATASET_VERSION=1
DOC_RETRIEVAL_DATASET_NAME=doc-retrieval-eval-dataset
DOC_RETRIEVAL_DATASET_VERSION=1
AZURE_AI_SEARCH_SERVICE_NAME=<search-service-name>
```

> **Tip:** Increment `DATASET_VERSION` / `DOC_RETRIEVAL_DATASET_VERSION` each time you regenerate the JSONL data, since Foundry rejects re-uploads to an existing version.

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Generate evaluation data from a document

Place your `.docx` file in the project root, then run:

```bash
python scripts/build_eval_data_from_doc.py
```

This script:
1. Extracts text from the `.docx` and chunks it by heading
2. Creates an Azure AI Search index with semantic search and uploads the chunks
3. Generates 15 natural-language queries from the document content using GPT-4o
4. Runs each query against the search index to capture retrieved documents + context
5. Generates ground-truth answers and simulated RAG responses via GPT-4o
6. Writes `data/rag_test_data.jsonl` and `data/doc_retrieval_data.jsonl`

Options:

```bash
python scripts/build_eval_data_from_doc.py --docx path/to/file.docx --index-name my-index
```

### Run the RAG evaluation (Groundedness, Relevance, Retrieval, Response Completeness)

```bash
python scripts/run_rag_eval.py
```

Uploads the dataset, creates an evaluation with 4 RAG evaluators, runs it in the cloud, polls for completion, and prints per-item scores plus the portal report URL.

To reuse an already-uploaded dataset:

```bash
python scripts/run_rag_eval.py --dataset-id <file_id>
```

### Run the Document Retrieval evaluation

```bash
python scripts/run_doc_retrieval_eval.py
```

Evaluates search quality using ground-truth relevance labels. Produces Fidelity, NDCG, XDCG, Max Relevance, and Holes metrics.

### Upload datasets only (without running evaluation)

```bash
python scripts/upload_dataset.py
```

### Retrieve results from a previous run

```bash
python scripts/get_results.py --eval-id eval_abc123 --run-id evalrun_xyz789
```

## Project Structure

```
rag_eval/
├── .env.sample                          # Environment variable template
├── requirements.txt                     # Python dependencies
├── Zava_Community_Bank_Onboarding_Guide.docx  # Sample source document
├── infra-setup/                         # azd template — provisions Foundry, Search, Storage
├── data/
│   ├── rag_test_data.jsonl             # 15-row RAG test dataset (generated from document)
│   └── doc_retrieval_data.jsonl        # 15-row document retrieval dataset (qrels + search results)
├── scripts/
│   ├── build_eval_data_from_doc.py     # Extract doc → index → generate queries → write JSONL
│   ├── upload_dataset.py               # Upload JSONL datasets to Foundry
│   ├── run_rag_eval.py                 # Groundedness + Relevance + Retrieval + Response Completeness
│   ├── run_doc_retrieval_eval.py       # Document Retrieval evaluator (Fidelity, NDCG, etc.)
│   └── get_results.py                  # Retrieve + display results from any eval run
└── README.md
```

## Data Format

### RAG test data (`rag_test_data.jsonl`)

Each line is a JSON object with:

| Field | Description | Used by |
|-------|-------------|---------|
| `query` | The user's question | Relevance, Retrieval |
| `context` | Retrieved passages/chunks from Azure AI Search | Groundedness, Retrieval |
| `response` | The RAG system's generated answer (via GPT-4o) | Groundedness, Relevance, Response Completeness |
| `ground_truth` | The expected ideal answer (via GPT-4o) | Response Completeness |

### Document retrieval data (`doc_retrieval_data.jsonl`)

Each line is a JSON object with:

| Field | Description |
|-------|-------------|
| `retrieval_ground_truth` | Array of `{document_id, query_relevance_label}` — GPT-assigned relevance (1-5) |
| `retrieved_documents` | Array of `{document_id, relevance_score}` — actual search results with scores |

## End-to-End Workflow

```bash
# 1. Provision infrastructure (one-time)
cd infra-setup && azd provision --no-prompt && cd ..

# 2. Generate eval data from your document
python scripts/build_eval_data_from_doc.py

# 3. Run evaluations
python scripts/run_rag_eval.py
python scripts/run_doc_retrieval_eval.py

# 4. View results in the AI Foundry portal (URLs printed by the scripts)
```

## References

- [RAG Evaluators](https://learn.microsoft.com/azure/foundry/concepts/evaluation-evaluators/rag-evaluators)
- [Run evaluations from the SDK](https://learn.microsoft.com/azure/foundry/how-to/develop/cloud-evaluation)
- [Python SDK evaluation samples](https://github.com/Azure/azure-sdk-for-python/tree/main/sdk/ai/azure-ai-projects/samples/evaluations)
- [AI Foundry portal](https://ai.azure.com)
