from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, Filter, FieldCondition, MatchValue, VectorParams
from sentence_transformers import SentenceTransformer

def main():
    # Initialize the Qdrant client (assumes local Qdrant running on default port)
    client = QdrantClient(host="localhost", port=6333)
    
    # Initialize your sentence transformer model for embeddings
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Create a collection if it doesn't exist
    collection_name = "semantic_search_example"
    
    # Delete existing collection if it exists to ensure clean state
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    
    # Create the collection with simple vector configuration
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=384, distance="Cosine")
    )
    
    # Example documents
    texts = [
        "The capital of France is Paris.",
        "The tallest mountain in the world is Mount Everest.",
        "Python is a popular programming language.",
        "Qdrant is a vector similarity search engine.",
        "Semantic search improves search results by meaning."
    ]
    
    # Generate embeddings for documents
    embeddings = model.encode(texts).tolist()
    
    # Prepare points for upsert
    points = []
    for idx, (text, vector) in enumerate(zip(texts, embeddings)):
        points.append(
            PointStruct(
                id=idx,
                vector=vector,
                payload={"text": text}
            )
        )
    
    # Upsert points to Qdrant
    client.upsert(collection_name=collection_name, points=points, wait=True)
    
    # Query - semantic search
    query_text = "What is the highest mountain?"
    query_vector = model.encode([query_text])[0].tolist()
    
    # Search top 3 similar points
    search_result = client.search(
        collection_name=collection_name,
        query_vector=query_vector,
        limit=3,
        with_payload=True
    )
    
    print(f"Search results for query: '{query_text}'\n")
    for hit in search_result:
        print(f"Score: {hit.score:.4f}")
        print(f"Text: {hit.payload['text']}")
        print("-" * 30)

if __name__ == "__main__":
    main()
