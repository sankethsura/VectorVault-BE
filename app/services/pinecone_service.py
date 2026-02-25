import structlog
from pinecone import Pinecone

from app.config import settings

logger = structlog.get_logger(__name__)

_client: Pinecone | None = None


def _get_index():
    """Return a Pinecone Index reference using the singleton client.

    Lazily initializes the Pinecone client on first call. Returns
    a reference to the configured index (PINECONE_INDEX from config).
    The index must already exist in your Pinecone project with
    dimension=1536 and metric=cosine.
    """
    global _client
    if _client is None:
        _client = Pinecone(api_key=settings.PINECONE_API_KEY)
    return _client.Index(settings.PINECONE_INDEX)


async def upsert_vectors(
    namespace: str,
    vectors: list[dict],
) -> None:
    """Insert or update vectors in Pinecone under a tenant-scoped namespace.

    Processes vectors in batches of 100 (Pinecone's recommended batch size).
    Each vector dict must contain: id (unique string), values (float list),
    and metadata (dict with document_id, file_name, text, etc.).

    The namespace ensures complete tenant isolation — vectors from different
    users never share the same namespace, preventing cross-tenant leakage.

    Args:
        namespace: Pinecone namespace, format 'user_{user_id}'.
        vectors: List of vector dicts to upsert.
    """
    index = _get_index()
    batch_size = 100

    for i in range(0, len(vectors), batch_size):
        batch = vectors[i : i + batch_size]
        records = [
            {"id": v["id"], "values": v["values"], "metadata": v["metadata"]}
            for v in batch
        ]
        index.upsert(vectors=records, namespace=namespace)
        logger.info("vectors_upserted", namespace=namespace, batch_index=i // batch_size, count=len(batch))


async def query_vectors(
    namespace: str,
    query_vector: list[float],
    top_k: int = 5,
) -> list[dict]:
    """Perform semantic similarity search against a user's vectors.

    Sends the query embedding to Pinecone and retrieves the top_k most
    similar vectors within the user's namespace. Returns matches with
    their similarity scores and metadata (including chunk text and
    source file name) used to build the RAG context.

    Args:
        namespace: Pinecone namespace, format 'user_{user_id}'.
        query_vector: The embedded user query (1536-dim float list).
        top_k: Number of most similar results to return (default 5).

    Returns:
        List of dicts with 'id', 'score' (0-1 cosine similarity),
        and 'metadata' (contains text, file_name, document_id, etc.).
    """
    index = _get_index()

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
    )

    matches = []
    for match in results.get("matches", []):
        matches.append({
            "id": match["id"],
            "score": match["score"],
            "metadata": match.get("metadata", {}),
        })

    logger.info("vectors_queried", namespace=namespace, top_k=top_k, matches=len(matches))
    return matches


async def delete_vectors(namespace: str, ids: list[str]) -> None:
    """Delete specific vectors by their IDs within a user's namespace.

    Called when a user deletes a document — removes all vectors that
    belonged to that document's chunks. The vector IDs are looked up
    from the chunks collection in MongoDB before calling this.

    Args:
        namespace: Pinecone namespace, format 'user_{user_id}'.
        ids: List of Pinecone vector ID strings to delete.
    """
    index = _get_index()
    if ids:
        index.delete(ids=ids, namespace=namespace)
        logger.info("vectors_deleted", namespace=namespace, count=len(ids))


async def delete_by_filter(namespace: str, filter_dict: dict) -> None:
    """Delete all vectors matching a metadata filter within a namespace.

    Fallback deletion method when vector IDs are not available. Uses
    Pinecone's metadata filtering to find and remove vectors (e.g.,
    filter={'document_id': '...'} to delete all chunks of a document).

    Args:
        namespace: Pinecone namespace, format 'user_{user_id}'.
        filter_dict: Metadata key-value pairs to match for deletion.
    """
    index = _get_index()
    index.delete(filter=filter_dict, namespace=namespace)
    logger.info("vectors_deleted_by_filter", namespace=namespace, filter=filter_dict)
