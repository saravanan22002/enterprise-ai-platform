
# Day 4 - LLM, RAG and AI Agent Report

## 1. Project Overview

Implemented an Enterprise AI Customer Intelligence and Operations Platform using Large Language Models, Retrieval-Augmented Generation (RAG), document analysis, FastAPI and a controlled AI agent.

## 2. LLM Integration

- Integrated Ollama for local LLM inference.
- Model: Qwen 2.5 1.5B.
- Created an Ollama client for generating responses.
- Implemented company document analysis.

## 3. RAG Pipeline

Implemented the following workflow:

1. Load company policy documents.
2. Split documents into chunks.
3. Generate embeddings using all-MiniLM-L6-v2.
4. Store embeddings as NumPy arrays.
5. Retrieve relevant chunks using cosine similarity.
6. Generate answers using the Qwen LLM.

Artifacts:
- outputs/rag_results/document_embeddings.npy
- outputs/rag_results/document_chunks.json

## 4. Document Analyzer

Created a document analyzer that generates:

- Document summary
- Key policy points
- Important deadlines
- Main business topics

Output:
- outputs/llm_results/company_policy_analysis.txt

Note: LLM-generated analysis requires verification against the original document because models can produce unsupported statements.

## 5. FastAPI Integration

Created REST API endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| /health | GET | Check API health |
| /ask | POST | Ask questions using RAG |

Tested the API using Swagger documentation.

Verified:
- Refund policy question returned the correct answer.
- Unsupported salary increment question returned an appropriate no-information response.

## 6. Controlled AI Agent

Created an allowlisted tool-based agent with three tools:

1. search_policy
2. analyze_document
3. classify_ticket

The ticket classification tool reuses the trained category and sentiment models from Day 3.

Unauthorized tools are blocked.

## 7. Automated Testing

Created tests/test_enterprise_agent.py.

Test results:

- Ticket classification: Passed
- Empty ticket rejection: Passed
- Policy search: Passed
- Unauthorized tool blocking: Passed
- Invalid tool blocking: Passed
- Document analysis: Passed

Total: 6 passed, 0 failed.

## 8. Technologies Used

- Python
- Ollama
- Qwen 2.5 1.5B
- Sentence Transformers
- Scikit-learn
- NumPy
- FastAPI
- Uvicorn
- Pytest

## 9. Limitations and Future Improvements

- Current policy document is a sample document.
- The RAG pipeline needs a similarity threshold to filter irrelevant chunks.
- Document chunking can be improved using sentence boundaries.
- LLM-generated policy analysis requires factual validation.
- NLP models use a small synthetic training dataset.
- Production deployment needs authentication, authorization, logging and monitoring.

## 10. Conclusion

Successfully implemented a local LLM-powered document analysis and RAG system, exposed it through FastAPI, and integrated a controlled AI agent with existing machine learning models.

The agent's automated test suite passed all six tests.


## Hybrid RAG Enhancement

### Retrieval Architecture
Implemented a hybrid retrieval system combining:
- **Vector Search:** Sentence Transformers (`all-MiniLM-L6-v2`) with cosine similarity.
- **Keyword Search:** BM25 using `rank-bm25`.
- **Result Fusion:** Reciprocal Rank Fusion (RRF) to combine vector and keyword rankings.
- **Relevance Filtering:** Similarity threshold of 0.30 to filter irrelevant documents.

### Answer Generation
- Integrated the local Qwen2.5:1.5B model through Ollama.
- Improved prompts to prioritize exact policy statements.
- Added instructions to avoid guessing or mixing unrelated policies.
- Returns a fallback response when relevant information is unavailable.

### API Testing
Tested the hybrid RAG pipeline through FastAPI Swagger UI.

| Test | Result |
|---|---|
| Duplicate payment complaints | Correctly answered: The billing team. |
| Unsupported salary increment question | Correctly returned no relevant information. |
| Supported question API response | HTTP 200 |
| Unsupported question API response | HTTP 200 |
| Source references | Correct document or empty list |

### Current Limitations
- Tested with one sample policy document containing six chunks.
- The assessment requirement of 50+ documents is not yet completed.
- Retrieval quality and similarity threshold require evaluation on a larger document collection.
- RAGAS evaluation and a 20–30 question golden dataset are still pending.


## Qdrant Vector Database Integration

### Implementation
Integrated Qdrant local vector database into the Hybrid RAG pipeline.

Technologies:
- Qdrant Client 1.21.0
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Vector dimensions: 384
- Distance metric: Cosine similarity
- Collection: `enterprise_documents`

### Data Storage
- Stored 6 document chunks in Qdrant.
- Stored corresponding 384-dimensional embeddings.
- Verified collection status as green.
- Implemented persistent local storage in `outputs/qdrant_db`.

### Hybrid Retrieval Architecture
The updated retrieval pipeline combines:
1. Qdrant vector similarity search.
2. BM25 keyword search.
3. Reciprocal Rank Fusion (RRF).
4. Similarity threshold filtering.

### Testing Results

| Test | Result |
|---|---|
| Qdrant collection verification | Passed |
| Qdrant vector search | Passed |
| Supported policy question | Passed |
| Unsupported question filtering | Passed |
| FastAPI supported question | HTTP 200 |
| FastAPI unsupported question | HTTP 200 |

### Current Limitations
- Tested with only 6 chunks from one sample policy document.
- The assessment requirement of 50+ documents remains pending.
- Production deployment, access control and larger-scale retrieval evaluation remain future work.