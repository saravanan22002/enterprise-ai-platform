
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = BASE_DIR / "outputs" / "rag_results"

EMBEDDING_FILE = RESULT_DIR / "document_embeddings.npy"
CHUNKS_FILE = RESULT_DIR / "document_chunks.json"


def search_documents(query, top_k=3):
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
        results.append({
            "filename": chunks[index]["filename"],
            "chunk_id": chunks[index]["chunk_id"],
            "content": chunks[index]["content"],
            "score": float(similarities[index])
        })

    return results


if __name__ == "__main__":
    print("Enterprise AI - Semantic Document Search")
    print("----------------------------------------")

    query = input("Enter your question: ").strip()

    if not query:
        print("Please enter a valid question.")
    else:
        results = search_documents(query)

        print("\nSearch Results")
        print("--------------")

        for result in results:
            print("\nFile:", result["filename"])
            print("Chunk:", result["chunk_id"])
            print("Similarity:", round(result["score"], 4))
            print("Content:")
            print(result["content"])
