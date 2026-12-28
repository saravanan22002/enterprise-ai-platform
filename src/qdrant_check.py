
from pathlib import Path
from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "outputs" / "qdrant_db"

client = QdrantClient(path=str(DB_PATH))

collection_name = "enterprise_documents"

info = client.get_collection(collection_name)

print("Qdrant Collection Verification")
print("--------------------------------")
print("Collection:", collection_name)
print("Stored vectors:", info.points_count)
print("Vector status:", info.status)

client.close()
