
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "outputs" / "qdrant_db"

COLLECTION_NAME = "enterprise_documents"

print("Loading embedding model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client = QdrantClient(path=str(DB_PATH))


def search_documents(question, top_k=3):
    query_vector = embedding_model.encode(question).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k
    ).points

    return results


if __name__ == "__main__":
    question = input("Enter your question: ")

    results = search_documents(question)

    print("\nQdrant Search Results")
    print("--------------------")

    if not results:
        print("No documents found.")
    else:
        for result in results:
            print(f"\nScore: {result.score:.4f}")
            print("Source:", result.payload.get("filename"))
            print("Chunk:", result.payload.get("chunk_id"))
            print("Content:", result.payload.get("content"))

    client.close()
