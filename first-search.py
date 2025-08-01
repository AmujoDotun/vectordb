from qdrant_client import QdrantClient

client = QdrantClient(host="localhost", port=6333)

search_vector = [0.1] * 1536

result = client.search(
    collection_name="my_first_collection",
    query_vector=search_vector,
    limit=1
)

print(result)
