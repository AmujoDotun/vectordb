from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

client = QdrantClient(host="localhost", port=6333)

vector = [0.1] * 1536  # Dummy vector
payload = {"text": "Hello world!"}

client.upsert(
    collection_name="my_first_collection",
    points=[PointStruct(id=1, vector=vector, payload=payload)]
)
