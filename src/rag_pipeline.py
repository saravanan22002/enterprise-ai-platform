
import json
import requests
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = BASE_DIR / "outputs" / "rag_results"

EMBEDDING_FILE = RESULT_DIR / "document_embeddings.npy"
CHUNKS_FILE = RESULT_DIR / "document_chunks.json"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"


def retrieve_documents(query, top_k=3):

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = np.load(EMBEDDING_FILE)

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    similarities = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append(chunks[index])

    return results


def generate_answer(question, context):

    prompt = f"""
You are an enterprise customer support assistant.

Answer the question using ONLY the provided company policy context.

If the answer is not available in the context, say:
"I could not find this information in the company documents."

Do not invent company policies.

COMPANY POLICY CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()["response"]


if __name__ == "__main__":

    print("Enterprise AI - RAG Question Answering")
    print("--------------------------------------")

    question = input("\nEnter your question: ").strip()

    if not question:
        print("Please enter a valid question.")
    else:
        retrieved_chunks = retrieve_documents(question)

        context = "\n\n".join(
            chunk["content"] for chunk in retrieved_chunks
        )

        answer = generate_answer(question, context)

        print("\nRetrieved Sources:")
        for chunk in retrieved_chunks:
            print(
                f"- {chunk['filename']} "
                f"(Chunk {chunk['chunk_id']})"
            )

        print("\nGenerated Answer:")
        print(answer)
