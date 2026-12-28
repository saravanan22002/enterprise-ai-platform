
import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNKS_FILE = PROJECT_ROOT / "outputs" / "rag_results" / "document_chunks.json"
EMBEDDINGS_FILE = PROJECT_ROOT / "outputs" / "rag_results" / "document_embeddings.npy"

DB_PATH = PROJECT_ROOT / "outputs" / "qdrant_db"
COLLECTION_NAME = "enterprise_documents"


def create_qdrant_store():
    print("Enterprise AI - Qdrant Vector Database")
    print("--------------------------------------")

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    embeddings = np.load(EMBEDDINGS_FILE)

    if len(chunks) != len(embeddings):
        raise ValueError("Chunk count and embedding count do not match.")

    if len(chunks) == 0:
        raise ValueError("No document chunks found.")

    vector_size = embeddings.shape[1]

    client = QdrantClient(path=str(DB_PATH))

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )

    points = []

    for index, chunk in enumerate(chunks):
        points.append(
            models.PointStruct(
                id=index,
                vector=embeddings[index].tolist(),
                payload=chunk
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Documents stored: {len(points)}")
    print(f"Vector dimensions: {vector_size}")
    print(f"Database location: {DB_PATH}")

    client.close()


if __name__ == "__main__":
    create_qdrant_store()
