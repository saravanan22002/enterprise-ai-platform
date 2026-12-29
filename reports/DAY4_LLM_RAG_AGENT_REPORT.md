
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
- Expanded the knowledge base to 50 TXT documents, including the original company policy and 49 synthetic demonstration guidelines.
- Generated 104 text chunks and indexed them in Qdrant.
- Retrieval quality and similarity threshold require further evaluation on a larger independent dataset.
- RAGAS evaluation with a 25-question golden dataset was completed on the earlier six-chunk corpus. Re-evaluation on the expanded corpus remains pending.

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
- Loaded 50 TXT documents.
- Generated 104 text chunks.
- Stored 104 corresponding 384-dimensional embeddings in Qdrant.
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
- The knowledge base contains 50 documents, including 49 synthetic demonstration guidelines.
- The documents are demonstration data and should not be treated as verified company policies.
- Production deployment, access control and larger-scale retrieval evaluation remain future work.


## RAGAS Evaluation

### Evaluation Dataset
Created a golden evaluation dataset containing 25 questions based on the sample company policy document.

- Total questions: 25
- Supported questions: 20
- Unsupported questions: 5
- Evaluation framework: RAGAS 0.4.4
- Evaluation LLM: Qwen2.5:1.5B through Ollama

### Evaluation Metrics

| Metric | Average Score |
|---|---:|
| Faithfulness | 0.9000 |
| Answer Relevancy | 0.7713 |
| Context Precision | 0.9458 |
| Context Recall | 0.9500 |

### Unsupported Question Handling
- Tested 5 questions whose answers were not available in the policy document.
- All 5 questions correctly received a no-information response.
- Correct abstention rate: 100%.

### Evaluation Artifacts
- `data/evaluation/rag_golden_dataset.json`
- `src/create_rag_eval_dataset.py`
- `src/evaluate_rag.py`
- `outputs/rag_evaluation/ragas_results.csv`
- `outputs/rag_evaluation/ragas_report.txt`

### Evaluation Observations
- Context precision and recall were strong on this evaluation dataset.
- Faithfulness was 0.90, indicating that some generated answers need further validation.
- Answer relevancy was 0.7713 and can be improved.
- A few individual questions received low faithfulness scores despite apparently correct answers, so those cases require manual review.

### Evaluation Limitations
- The original evaluation used one sample policy document containing six chunks.
- The 25 questions were based on the original limited document corpus.
- The results are preliminary and do not establish production-level RAG performance.
- RAGAS evaluation must be rerun against the expanded 50-document, 104-chunk knowledge base.


## 50-Document Knowledge Base Expansion

### Document Ingestion
- Expanded the document collection to 50 TXT files.
- Retained the original `company_policy.txt`.
- Added 49 synthetic demonstration guideline documents across customer support, billing, data security, HR, IT, sales, delivery and operations.

### Embedding Generation
- Embedding model: all-MiniLM-L6-v2.
- Total text chunks: 104.
- Embedding dimensions: 384.
- Saved embeddings to `outputs/rag_results/document_embeddings.npy`.
- Saved chunk metadata to `outputs/rag_results/document_chunks.json`.

### Qdrant Indexing
- Collection: `enterprise_documents`.
- Total stored vectors: 104.
- Vector status: green.
- Database: `outputs/qdrant_db`.

### Retrieval Testing

| Test | Result |
|---|---|
| CRM data quality retrieval | Passed |
| Duplicate payment policy retrieval | Passed |
| Unsupported employee bonus question | Correctly abstained |

### Important Data Limitation
The 49 additional documents are synthetic demonstration guidelines generated for this project. They are not actual company documents or verified organizational policies.


## Updated RAGAS Evaluation – Expanded Knowledge Base

### Evaluation Configuration
- Knowledge base: 50 TXT documents (1 original policy document and 49 synthetic demonstration documents).
- Indexed chunks: 104.
- Vector database: Qdrant.
- Retrieval: Hybrid vector search + BM25 + Reciprocal Rank Fusion.
- Embedding model: all-MiniLM-L6-v2.
- Evaluation framework: RAGAS 0.4.4.
- Evaluation LLM: Qwen2.5:1.5B using Ollama.
- Golden dataset: 25 questions (20 supported and 5 unsupported).

### Evaluation Results

| Metric | Score |
|---|---:|
| Faithfulness | 0.9500 |
| Answer Relevancy | 0.6039 |
| Context Precision | 0.9458 |
| Context Recall | 1.0000 |

### Unsupported Question Handling
- Correct abstentions: 5/5.
- Correct abstention rate: 100%.
- Improved the result from 2/5 to 5/5 after strengthening the answer-generation prompt.
- Tested unsupported questions covering employee bonuses, vacation days, office timings, minimum salary, and courier company information.

### Observations
- Faithfulness remained at 0.95.
- Context recall reached 1.00.
- Context precision remained at 0.9458.
- Answer relevancy decreased to 0.6039 and requires further investigation.
- The stricter prompt improved unsupported-question handling.

### Limitations
- The knowledge base contains synthetic demonstration documents and is not a verified production company knowledge base.
- The golden dataset contains only 25 questions.
- RAGAS scores depend on the evaluator model and should be interpreted as preliminary.
- Further testing with real organizational documents and a larger independent question set is required.


## 12. FastAPI Asynchronous and Streaming API

### Implementation

Upgraded the Enterprise AI Customer Intelligence API using FastAPI.

Implemented endpoints:

1. `GET /health` – API health monitoring.
2. `POST /ask` – Standard RAG question answering.
3. `POST /ask/async` – Asynchronous request handling using a thread pool.
4. `POST /ask/stream` – Streams validated answers using NDJSON.

### Technical Features

- FastAPI REST API with Pydantic request validation.
- Integration with the existing hybrid RAG pipeline.
- Qdrant document retrieval and Ollama answer generation.
- Source document attribution.
- Thread-pool execution for blocking RAG operations.
- NDJSON streaming response format.
- HTTP exception handling.
- Grounded answers with unsupported-question fallback.
- Interactive API documentation through Swagger UI.

### Testing Results

| Test | Result |
|---|---|
| GET /health | Passed – HTTP 200 |
| POST /ask | Passed – HTTP 200 |
| POST /ask/async | Passed – HTTP 200 |
| POST /ask/stream | Passed – HTTP 200 |
| Unsupported vacation-days question | Passed – Correct fallback |
| Streaming content type | Passed – application/x-ndjson |

### Safety Validation

Tested an unsupported question:

"How many vacation days do employees receive?"

The API returned:

"I could not find this information in the company documents."

This verified that the existing RAG grounding and fallback behaviour remained functional after the API upgrade.

### Implementation Notes

- Streaming currently sends the complete validated answer in chunks after generation. It is not live token-by-token Ollama generation.
- The asynchronous endpoint offloads synchronous retrieval and generation to a thread pool.
- API testing was performed locally using Swagger UI and PowerShell.

### Files

- `src/rag_api.py`
- `src/rag_api_backup.py` (local backup; not required in Git)

## 13. PostgreSQL Conversation History Integration

### Objective
Integrated PostgreSQL with the Enterprise AI RAG API to persist user questions, generated answers, source documents, and conversation history.

### Database Configuration
- Database: `enterprise_ai_history`
- Application user: `enterprise_ai_app`
- Database: PostgreSQL 18
- Python driver: `psycopg`
- Environment configuration: `python-dotenv`
- Credentials stored in `.env`, excluded from Git.

### Database Schema
Created the `conversation_history` table with:
- `id`: Auto-incrementing primary key.
- `conversation_id`: UUID identifying a conversation.
- `question`: User's question.
- `answer`: Generated answer.
- `sources`: JSONB source-document list.
- `created_at`: Timestamp of the saved message.

Added an index on `conversation_id` and `created_at` for efficient history retrieval.

### API Enhancements
- `POST /ask`: Processes questions and saves conversation records.
- `POST /ask/async`: Asynchronous API endpoint with database persistence.
- `POST /ask/stream`: Returns the validated answer as NDJSON chunks and saves the conversation.
- `GET /history/{conversation_id}`: Retrieves conversation history.

### Validation Results

| Test | Result |
|---|---|
| Save supported questions | Passed |
| Retrieve conversation history | Passed |
| Store multiple messages in one conversation | Passed |
| Retrieve an empty conversation | Passed |
| Handle unsupported questions | Passed |
| Persist fallback answers | Passed |
| Async endpoint persistence | Passed |
| Streaming endpoint persistence | Passed |

### Security and Configuration
- Database credentials are stored in `.env`.
- `.env` is excluded from Git.
- `.env.example` provides placeholder configuration.
- PostgreSQL uses password authentication.
- A dedicated application database user is used.

### Limitations
- This is a local PostgreSQL demonstration.
- Conversation history endpoints do not yet implement user authentication or authorization.
- Streaming sends chunks of an already generated answer; it is not live token-by-token LLM streaming.

### Outcome
Successfully integrated PostgreSQL conversation persistence with the FastAPI RAG application and verified saving and retrieving supported and unsupported question records.

## 14. Enterprise Agent Enhancements

### 14.1 Six Allowlisted Tools

The enterprise agent supports six controlled tools:

1. `search_policy` – searches company policy documents.
2. `analyze_document` – analyzes company documents.
3. `classify_ticket` – predicts ticket category and sentiment.
4. `classify_priority` – identifies ticket priority.
5. `classify_intent` – identifies ticket intent.
6. `request_sensitive_action` – requests approval for sensitive actions.

### 14.2 Agent Safety and Control

- Input validation rejects empty or excessively long inputs.
- Maximum input length is 2,000 characters.
- Basic prompt-injection and dangerous-command phrase checks are implemented.
- Tool execution is restricted to the allowlisted tools.
- Sensitive actions require human approval.
- Approval is simulated; no real external transaction is performed.

### 14.3 Conversation Memory and Audit Logging

- Conversation memory stores recent agent interactions in application memory.
- SQLite stores agent audit records, including timestamps, conversation IDs, tool names, statuses, and details.
- Audit database: `outputs/agent_audit.db`.

### 14.4 Execution and Cost Controls

- The agent uses controlled, keyword-based tool selection.
- A ReAct-style execution trace records the selected action and observation.
- Current implementation executes one controlled tool step per request.
- Maximum configured step count: 6.
- Estimated cost budget: $0.01.
- Estimated cost per step: $0.001.
- Cost values are estimates, not actual LLM billing measurements.

### 14.5 Validation Results

- Six tools registered successfully.
- Ticket classification routing tested successfully.
- Sensitive action approval request tested successfully.
- Normal policy question routing tested successfully.
- Full automated test suite: 15 tests passed.

### 14.6 Current Limitations

- Agent memory is in-process and resets when the application restarts.
- Agent routing is keyword-based and is not yet a fully autonomous multi-step ReAct loop.
- Human approval is simulated and is not connected to an external approval system.
- Cost tracking uses estimates rather than actual token usage.