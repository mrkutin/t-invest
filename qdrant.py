from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client import models
import os
import uuid

QDRANT_HOST = os.getenv('QDRANT_HOST', 'localhost')
QDRANT_GRPC_PORT = int(os.getenv('QDRANT_GRPC_PORT', 6334))
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY', None)
QDRANT_COLLECTION_NAME = os.getenv('QDRANT_COLLECTION_NAME', 'option_trades')
MODEL_NAME = os.getenv('QDRANT_EMBED_MODEL', 'BAAI/bge-small-en')

# Initialize Qdrant client with gRPC
qdrant = QdrantClient(
    host=QDRANT_HOST,
    grpc_port=QDRANT_GRPC_PORT,
    api_key=QDRANT_API_KEY,
    prefer_grpc=True
)

# Ensure collection exists with correct vector size and distance
vector_size = qdrant.get_embedding_size(MODEL_NAME)
if QDRANT_COLLECTION_NAME not in [c.name for c in qdrant.get_collections().collections]:
    qdrant.create_collection(
        collection_name=QDRANT_COLLECTION_NAME,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
    )

def add_document(text: str):
    doc_id = str(uuid.uuid4())
    qdrant.upload_collection(
        collection_name=QDRANT_COLLECTION_NAME,
        vectors=[models.Document(text=text, model=MODEL_NAME)],
        payload=[{"document": text}],
        ids=[doc_id],
    )
    return doc_id

def search_similar(query: str, top_k: int = 5):
    # Use Qdrant's built-in embedding for the query
    search_result = qdrant.query_points(
        collection_name=QDRANT_COLLECTION_NAME,
        query=models.Document(text=query, model=MODEL_NAME),
        limit=top_k
    ).points
    return [point.payload for point in search_result]

if __name__ == "__main__":
    # Example documents with valid UUIDs as IDs
    docs = [
        "Options trading strategies for volatile markets.",
        "How to hedge a stock portfolio using put options.",
        "The basics of call and put options explained.",
        "Advanced spread strategies for experienced traders.",
        "Understanding implied volatility in options pricing."
    ]

    # Add documents
    for text in docs:
        doc_id = add_document(text)
        print(f"Added document: {text}")

    # Test similarity search
    query = "What is the best way to protect my stocks with options?"
    print(f"\nSearching for documents similar to: '{query}'\n")
    results = search_similar(query, top_k=3)
    for i, res in enumerate(results, 1):
        print(f"Result {i}: {res['document']}") 