from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding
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
    prefer_grpc=True,
    check_compatibility=False
)

res = qdrant.create_payload_index(
    collection_name=QDRANT_COLLECTION_NAME,
    field_name="evaluated",
    field_schema="bool",
)

# Ensure collection exists with correct vector size and distance
vector_size = qdrant.get_embedding_size(MODEL_NAME)
if QDRANT_COLLECTION_NAME not in [c.name for c in qdrant.get_collections().collections]:
    qdrant.create_collection(
        collection_name=QDRANT_COLLECTION_NAME,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
    )

def get_not_evaluated_trades(limit: int = 10000):
    """
    Retrieve all trades from the collection where payload['evaluated'] is not True.
    Args:
        limit (int): Maximum number of trades to return.
    Returns:
        List of dicts with 'id' and 'payload' for not evaluated trades.
    """
    filter_condition = models.Filter(
        must_not=[
            models.FieldCondition(
                key="evaluated",
                match=models.MatchValue(value=True),
            )
        ]
    )
    all_points = qdrant.scroll(
        collection_name=QDRANT_COLLECTION_NAME,
        scroll_filter=filter_condition,
        limit=limit
    )[0]
    not_evaluated_trades = [
        {"id": point.id, "payload": point.payload} for point in all_points
    ]
    return not_evaluated_trades

def store_trade(text: str):
    """
    Store a user-chosen recommendation as a document in Qdrant DB.
    Args:
        text (str): The recommendation text to store.
    """
    doc_id = str(uuid.uuid4())
    qdrant.upload_collection(
        collection_name=QDRANT_COLLECTION_NAME,
        vectors=[models.Document(text=text, model=MODEL_NAME)],
        payload=[{"document": text}],
        ids=[doc_id],
    )
    return {"status": "success", "doc_id": doc_id}

def search_similar_trades(query: str, limit: int = 5):
    """
    Search for similar trade recommendations or notes in Qdrant DB using a text query.
    Args:
        query (str): The text query to search for.
        limit (int): Number of top results to return.
    Returns:
        List of matching documents (dicts with 'id' and 'text').
    """
    search_result = qdrant.query_points(
        collection_name=QDRANT_COLLECTION_NAME,
        query=models.Document(text=query, model=MODEL_NAME),
        limit=limit
    ).points
    results = [point.payload | {"id": point.id} for point in search_result]
    # Format results for output (list of dicts with id and text)
    return [{"id": r["id"], "text": r.get("document", "")} for r in results]


if __name__ == "__main__":
    res = get_not_evaluated_trades()
    print(res)