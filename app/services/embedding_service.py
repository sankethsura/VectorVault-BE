import structlog
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings

logger = structlog.get_logger(__name__)

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    """Return the singleton AsyncOpenAI client instance.

    Lazily initializes the client on first call using the API key
    from config. Reuses the same client across all requests to
    benefit from connection pooling.
    """
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    return _client


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate vector embeddings for a batch of text strings.

    Uses OpenAI's text-embedding-3-small model (1536 dimensions).
    Automatically splits large inputs into batches of 50 to stay
    under OpenAI's token-per-request limit) and concatenates results. Retries up to 3 times
    with exponential backoff on transient API failures.

    Args:
        texts: List of text strings to embed. Can be any length.

    Returns:
        List of float vectors, one per input text, in the same order.
        Each vector has 1536 dimensions.
    """
    client = _get_client()
    all_embeddings: list[list[float]] = []
    batch_size = 50

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        logger.info("generating_embeddings", batch_index=i // batch_size, batch_size=len(batch))

        response = await client.embeddings.create(
            model=settings.OPENAI_EMBEDDING_MODEL,
            input=batch,
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    logger.info("embeddings_generated", total=len(all_embeddings))
    return all_embeddings


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
async def embed_query(text: str) -> list[float]:
    """Generate a single embedding vector for a user's chat query.

    Optimized for single-string input (no batching needed). Used in
    the RAG pipeline to convert the user's question into a vector
    for Pinecone similarity search. Retries up to 3 times on failure.

    Args:
        text: The user's question or search query.

    Returns:
        A 1536-dimensional float vector.
    """
    client = _get_client()
    response = await client.embeddings.create(
        model=settings.OPENAI_EMBEDDING_MODEL,
        input=text,
    )
    return response.data[0].embedding
