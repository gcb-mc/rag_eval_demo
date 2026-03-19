"""Build real RAG evaluation data from a .docx document via Azure AI Search.

1. Extract text & chunk the document
2. Create an Azure AI Search index and upload chunks
3. Run queries, capture retrieved documents + context
4. Call GPT-4o to generate ground-truth answers and simulated RAG responses
5. Write rag_test_data.jsonl and doc_retrieval_data.jsonl

Usage:
    python scripts/build_eval_data_from_doc.py
    python scripts/build_eval_data_from_doc.py --docx path/to/file.docx
"""

import argparse
import json
import os
import time

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SimpleField,
    SearchableField,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
)
from docx import Document
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Build eval data from a .docx file")
parser.add_argument(
    "--docx",
    default="./Zava_Community_Bank_Onboarding_Guide.docx",
    help="Path to the .docx file",
)
parser.add_argument("--index-name", default="zava-bank-docs", help="Search index name")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEARCH_SERVICE_NAME = os.environ.get("AZURE_AI_SEARCH_SERVICE_NAME", "search-n654jjozv67m2")
SEARCH_ENDPOINT = f"https://{SEARCH_SERVICE_NAME}.search.windows.net"
INDEX_NAME = args.index_name
DOCX_PATH = args.docx

AZURE_AI_ENDPOINT = os.environ["AZURE_AI_PROJECT_ENDPOINT"]
MODEL_DEPLOYMENT = os.environ.get("AZURE_AI_MODEL_DEPLOYMENT_NAME", "gpt-4o")

credential = DefaultAzureCredential()


# ---------------------------------------------------------------------------
# 1. Extract & chunk the document
# ---------------------------------------------------------------------------
def extract_chunks(docx_path, max_chunk_words=200):
    """Split a .docx into chunks by heading, with a word-count cap."""
    doc = Document(docx_path)
    chunks = []
    current_chunk = []
    current_heading = "Introduction"

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        if para.style.name.startswith("Heading"):
            if current_chunk:
                chunks.append({
                    "heading": current_heading,
                    "text": " ".join(current_chunk),
                })
            current_heading = text
            current_chunk = []
        else:
            current_chunk.append(text)
            if len(" ".join(current_chunk).split()) > max_chunk_words:
                chunks.append({
                    "heading": current_heading,
                    "text": " ".join(current_chunk),
                })
                current_chunk = []

    if current_chunk:
        chunks.append({
            "heading": current_heading,
            "text": " ".join(current_chunk),
        })

    return chunks


print(f"Extracting document: {DOCX_PATH}")
chunks = extract_chunks(DOCX_PATH)
print(f"  {len(chunks)} chunks extracted")

for i, chunk in enumerate(chunks):
    chunk["id"] = f"chunk_{i:03d}"
    print(f"  [{chunk['id']}] {chunk['heading'][:60]} ({len(chunk['text'].split())} words)")

# ---------------------------------------------------------------------------
# 2. Create search index & upload chunks
# ---------------------------------------------------------------------------
print(f"\nCreating search index '{INDEX_NAME}' on {SEARCH_ENDPOINT}...")
index_client = SearchIndexClient(endpoint=SEARCH_ENDPOINT, credential=credential)

fields = [
    SimpleField(name="id", type=SearchFieldDataType.String, key=True),
    SearchableField(name="heading", type=SearchFieldDataType.String),
    SearchableField(name="text", type=SearchFieldDataType.String),
]

semantic_config = SemanticConfiguration(
    name="default",
    prioritized_fields=SemanticPrioritizedFields(
        title_field=SemanticField(field_name="heading"),
        content_fields=[SemanticField(field_name="text")],
    ),
)

index = SearchIndex(
    name=INDEX_NAME,
    fields=fields,
    semantic_search=SemanticSearch(configurations=[semantic_config]),
)

index_client.create_or_update_index(index)
print("  Index created/updated.")

search_client = SearchClient(
    endpoint=SEARCH_ENDPOINT,
    index_name=INDEX_NAME,
    credential=credential,
)

print("  Uploading chunks...")
search_client.upload_documents(documents=chunks)
time.sleep(5)  # Allow indexing to propagate
print("  Upload complete.")

# ---------------------------------------------------------------------------
# 3. Generate queries from the document content
# ---------------------------------------------------------------------------
print("\nGenerating queries from document content...")
project_client = AIProjectClient(endpoint=AZURE_AI_ENDPOINT, credential=credential)
oai_client = project_client.get_openai_client()

# Ask GPT to generate diverse questions based on the document headings
heading_summary = "\n".join(f"- {c['heading']}: {c['text'][:100]}..." for c in chunks[:20])

query_gen = oai_client.chat.completions.create(
    model=MODEL_DEPLOYMENT,
    messages=[
        {
            "role": "system",
            "content": (
                "You are a test data generator. Given document section headings and snippets, "
                "generate 15 diverse, realistic questions that a new bank customer might ask. "
                "Return ONLY a JSON array of strings, no other text."
            ),
        },
        {
            "role": "user",
            "content": f"Document sections:\n{heading_summary}",
        },
    ],
    temperature=0.7,
    max_tokens=1000,
)

raw_queries = query_gen.choices[0].message.content.strip()
# Strip markdown code fences if present
if raw_queries.startswith("```"):
    raw_queries = raw_queries.split("\n", 1)[1]
    raw_queries = raw_queries.rsplit("```", 1)[0]

queries = json.loads(raw_queries)
print(f"  Generated {len(queries)} queries")
for q in queries:
    print(f"    - {q}")

# ---------------------------------------------------------------------------
# 4. Run queries & collect results
# ---------------------------------------------------------------------------
print("\nRunning queries against the search index...")

rag_rows = []
doc_retrieval_rows = []

for query in queries:
    results = list(search_client.search(
        search_text=query,
        top=5,
        query_type="semantic",
        semantic_configuration_name="default",
    ))

    if not results:
        print(f"  SKIP (no results): {query[:50]}...")
        continue

    retrieved = []
    contexts = []
    for r in results:
        score = r.get("@search.score", 0.0)
        retrieved.append({
            "document_id": r["id"],
            "relevance_score": round(score, 2),
        })
        contexts.append(r["text"])

    combined_context = "\n\n".join(contexts[:3])

    # Generate ground-truth answer
    gt_completion = oai_client.chat.completions.create(
        model=MODEL_DEPLOYMENT,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful bank assistant. Answer based ONLY on the provided context. "
                    "Be thorough and include all relevant details."
                ),
            },
            {"role": "user", "content": f"Context:\n{combined_context}\n\nQuestion: {query}"},
        ],
        temperature=0.2,
        max_tokens=400,
    )
    ground_truth = gt_completion.choices[0].message.content.strip()

    # Generate a slightly imperfect RAG response (simulates real system)
    resp_completion = oai_client.chat.completions.create(
        model=MODEL_DEPLOYMENT,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a bank assistant. Answer the question using the context. "
                    "You may occasionally omit minor details or slightly simplify."
                ),
            },
            {"role": "user", "content": f"Context:\n{combined_context}\n\nQuestion: {query}"},
        ],
        temperature=0.7,
        max_tokens=300,
    )
    response = resp_completion.choices[0].message.content.strip()

    # RAG test data row
    rag_rows.append({
        "query": query,
        "context": combined_context,
        "response": response,
        "ground_truth": ground_truth,
    })

    # Document retrieval row with approximate relevance labels
    ground_truth_labels = []
    for i, doc in enumerate(retrieved):
        label = max(1, 5 - i)  # Top result gets 5, then 4, 3, 2, 1
        ground_truth_labels.append({
            "document_id": doc["document_id"],
            "query_relevance_label": label,
        })

    doc_retrieval_rows.append({
        "retrieval_ground_truth": ground_truth_labels,
        "retrieved_documents": retrieved,
    })

    print(f"  Query: {query[:60]}... -> {len(retrieved)} docs")

# ---------------------------------------------------------------------------
# 5. Write JSONL files
# ---------------------------------------------------------------------------
rag_out = "./data/rag_test_data.jsonl"
doc_out = "./data/doc_retrieval_data.jsonl"

with open(rag_out, "w", encoding="utf-8") as f:
    for row in rag_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

with open(doc_out, "w", encoding="utf-8") as f:
    for row in doc_retrieval_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"\nDone!")
print(f"  RAG test data:          {rag_out} ({len(rag_rows)} rows)")
print(f"  Doc retrieval data:     {doc_out} ({len(doc_retrieval_rows)} rows)")
print(f"\nNext steps:")
print(f"  python scripts/run_rag_eval.py")
print(f"  python scripts/run_doc_retrieval_eval.py")
