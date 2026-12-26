
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer

from document_loader import load_documents
from document_chunker import chunk_text

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs" / "rag_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load documents
documents = load_documents()

# Split documents into chunks
all_chunks = []

for document in documents:
    chunks = chunk_text(document["content"])

    for index, chunk in enumerate(chunks):
        all_chunks.append({
            "filename": document["filename"],
            "chunk_id": index + 1,
            "content": chunk
        })

# Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
texts = [chunk["content"] for chunk in all_chunks]

embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    show_progress_bar=True
)

# Save embeddings
embedding_file = OUTPUT_DIR / "document_embeddings.npy"
np.save(embedding_file, embeddings)

# Save chunk metadata
chunks_file = OUTPUT_DIR / "document_chunks.json"

with open(chunks_file, "w", encoding="utf-8") as file:
    json.dump(all_chunks, file, indent=4, ensure_ascii=False)

print("\nEmbedding Generation Results")
print("----------------------------")
print("Total chunks:", len(all_chunks))
print("Embedding shape:", embeddings.shape)
print("Embeddings saved:", embedding_file)
print("Chunks saved:", chunks_file)
print("Embedding generation completed!")
