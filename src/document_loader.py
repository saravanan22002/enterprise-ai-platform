
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENT_DIR = BASE_DIR / "data" / "documents"


def load_documents():
    documents = []

    for file_path in DOCUMENT_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")

        documents.append({
            "filename": file_path.name,
            "content": text
        })

    return documents


if __name__ == "__main__":
    documents = load_documents()

    print("Enterprise AI - Document Loader")
    print("--------------------------------")

    print("Documents loaded:", len(documents))

    for document in documents:
        print("\nFilename:", document["filename"])
        print("Characters:", len(document["content"]))
        print("\nPreview:")
        print(document["content"][:300])
