
import json
import re
import requests

from pathlib import Path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient

BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "outputs" / "rag_results"

CHUNKS_FILE = RESULT_DIR / "document_chunks.json"
DB_PATH = BASE_DIR / "outputs" / "qdrant_db"

COLLECTION_NAME = "enterprise_documents"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"

SIMILARITY_THRESHOLD = 0.30
RRF_K = 60

# Load embedding model once.
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Load document chunks for BM25 search.
with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

# Connect to local Qdrant database.
client = QdrantClient(path=str(DB_PATH))

if not client.collection_exists(COLLECTION_NAME):
    raise RuntimeError(
        "Qdrant collection not found. Run src/qdrant_store.py first."
    )


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def retrieve_documents(query, top_k=3):

    if not query or not query.strip():
        return []

    if not chunks:
        return []

    # Qdrant vector search.
    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True
    ).tolist()

    vector_results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=len(chunks)
    ).points

    vector_scores = {}
    vector_ranking = []

    for result in vector_results:
        point_id = int(result.id)

        vector_scores[point_id] = float(result.score)
        vector_ranking.append(point_id)

    # BM25 keyword search.
    tokenized_chunks = [
        tokenize(chunk["content"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)
    query_tokens = tokenize(query)

    bm25_scores = bm25.get_scores(query_tokens)
    bm25_ranking = [
        int(index)
        for index in bm25_scores.argsort()[::-1]
    ]

    # Reciprocal Rank Fusion.
    rrf_scores = {}

    for rank, point_id in enumerate(vector_ranking, start=1):
        rrf_scores[point_id] = (
            rrf_scores.get(point_id, 0)
            + 1 / (RRF_K + rank)
        )

    for rank, point_id in enumerate(bm25_ranking, start=1):
        rrf_scores[point_id] = (
            rrf_scores.get(point_id, 0)
            + 1 / (RRF_K + rank)
        )

    hybrid_ranking = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    results = []

    for point_id in hybrid_ranking:

        similarity = vector_scores.get(point_id, 0.0)

        if similarity < SIMILARITY_THRESHOLD:
            continue

        if point_id < 0 or point_id >= len(chunks):
            continue

        result = chunks[point_id].copy()

        result["similarity_score"] = round(similarity, 4)
        result["hybrid_score"] = round(
            rrf_scores[point_id], 6
        )

        results.append(result)

        if len(results) >= top_k:
            break

    return results



def generate_answer(question, context):

    fallback = (
        "I could not find this information "
        "in the company documents."
    )

    if not context or not context.strip():
        return fallback

    prompt = f"""
You are a strict enterprise document question-answering assistant.

YOUR TASK:
Answer the user's question using only the supplied document context.

MANDATORY RULES:

1. Every factual statement in your answer must be directly
   supported by the supplied context.

2. Before answering, identify whether the context explicitly
   contains the information requested.

3. If the context does not explicitly contain the requested
   information, return exactly:
   {fallback}

4. Never use general knowledge, assumptions, typical business
   practices, or information from outside the context.

5. Never invent:
   - Employee salaries
   - Employee bonuses
   - Vacation or leave days
   - Courier or logistics company names
   - Business timings
   - Financial figures
   - Company-specific policies

6. Do not infer missing numbers, dates, names, percentages,
   companies, or deadlines.

7. Do not treat related information as proof of an answer.

8. If the question asks for a specific company, team, number,
   percentage, or policy, the exact requested information
   must be present in the context.

9. Keep answers short and factual.

EXAMPLE 1:

Context:
Duplicate payment complaints must be escalated to the billing team.

Question:
Which team handles duplicate payment complaints?

Answer:
The billing team.

EXAMPLE 2:

Context:
New employees should complete the onboarding process.

Question:
How many vacation days do employees receive?

Answer:
{fallback}

EXAMPLE 3:

Context:
Shipment references should be recorded accurately.

Question:
Which courier company does the business use?

Answer:
{fallback}

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Return only the answer.
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 0.1
        }
    }

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        answer = response.json()["response"].strip()

        if not answer:
            return fallback

        # Remove common answer prefixes.
        if answer.lower().startswith("answer:"):
            answer = answer[7:].strip()

        # Reject answers that explicitly admit missing evidence
        # but also introduce an unsupported explanation.
        missing_phrases = [
            "not provided in the given context",
            "not specified in the context",
            "information is not available",
            "cannot be determined from the context"
        ]

        if any(
            phrase in answer.lower()
            for phrase in missing_phrases
        ):
            return fallback

        return answer

    except requests.RequestException as error:

        print(f"LLM request failed: {error}")
        return fallback

    except (KeyError, ValueError) as error:

        print(f"Invalid LLM response: {error}")
        return fallback



if __name__ == "__main__":

    print("Enterprise AI - Qdrant Hybrid RAG")
    print("---------------------------------")

    try:
        question = input("\nEnter your question: ").strip()

        if not question:
            print("Please enter a valid question.")

        else:
            retrieved_chunks = retrieve_documents(question)

            if not retrieved_chunks:
                print("\nNo sufficiently relevant documents found.")

            else:
                context = "\n\n".join(
                    chunk["content"]
                    for chunk in retrieved_chunks
                )

                answer = generate_answer(question, context)

                print("\nRetrieved Sources:")

                for chunk in retrieved_chunks:
                    print(
                        f"- {chunk['filename']} "
                        f"(Chunk {chunk['chunk_id']}) "
                        f"[Vector: {chunk['similarity_score']}, "
                        f"RRF: {chunk['hybrid_score']}]"
                    )

                print("\nGenerated Answer:")
                print(answer)

    finally:
        client.close()
