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

def add_document(collection_name: str, doc_id: str, text: str, source: str = "manual"):
    # Use Qdrant's built-in embedding via models.Document
    qdrant.upload_collection(
        collection_name=collection_name,
        vectors=[models.Document(text=text, model=MODEL_NAME)],
        payload=[{"document": text, "source": source}],
        ids=[doc_id],
    )

def search_similar(collection_name: str, query: str, top_k: int = 5):
    # Use Qdrant's built-in embedding for the query
    search_result = qdrant.query_points(
        collection_name=collection_name,
        query=models.Document(text=query, model=MODEL_NAME),
        limit=top_k
    ).points
    return [point.payload for point in search_result]

if __name__ == "__main__":
    # Example documents with valid UUIDs as IDs
    docs = [
        (str(uuid.uuid4()), "Options trading strategies for volatile markets."),
        (str(uuid.uuid4()), "How to hedge a stock portfolio using put options."),
        (str(uuid.uuid4()), "The basics of call and put options explained."),
        (str(uuid.uuid4()), "Advanced spread strategies for experienced traders."),
        (str(uuid.uuid4()), "Understanding implied volatility in options pricing.")
    ]

    # Add documents
    for doc_id, text in docs:
        # add_document(QDRANT_COLLECTION_NAME, doc_id, text)
        print(f"Added document {doc_id}: {text}")

    # Test similarity search
    query = "What is the best way to protect my stocks with options?"
    print(f"\nSearching for documents similar to: '{query}'\n")
    results = search_similar(QDRANT_COLLECTION_NAME, query, top_k=3)
    for i, res in enumerate(results, 1):
        print(f"Result {i}: {res['document']}") 