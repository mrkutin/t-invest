from qdrant import add_document, search_similar


def store_trade(text: str):
    """
    Store a user-chosen recommendation as a document in Qdrant DB.
    Args:
        text (str): The recommendation text to store.
    """
    doc_id = add_document(text)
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
    results = search_similar(query, limit=limit)
    # Format results for output (list of dicts with id and text)
    return [{"id": r["id"], "text": r["text"]} for r in results]