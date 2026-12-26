
from document_loader import load_documents


def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    documents = load_documents()

    all_chunks = []

    for document in documents:
        chunks = chunk_text(document["content"])

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "filename": document["filename"],
                "chunk_id": index + 1,
                "content": chunk
            })

    print("Document Chunking Results")
    print("-------------------------")
    print("Total documents:", len(documents))
    print("Total chunks:", len(all_chunks))

    for chunk in all_chunks:
        print(f"\nChunk {chunk['chunk_id']}:")
        print(chunk["content"])
