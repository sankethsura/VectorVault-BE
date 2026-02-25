import structlog
from bson import ObjectId
from openai import AsyncOpenAI

from app.config import settings
from app.database import get_db
from app.models.message import MessageRole
from app.services import embedding_service, pinecone_service
from app.utils.exceptions import NotFoundException

logger = structlog.get_logger(__name__)

_openai_client: AsyncOpenAI | None = None


def _get_openai() -> AsyncOpenAI:
    """Return the singleton AsyncOpenAI client for chat completions.

    Lazily initialized on first call. Used by the RAG pipeline to
    send prompts to GPT-4o. Separate from the embedding service's
    client to allow independent configuration if needed.
    """
    global _openai_client
    if _openai_client is None:
        _openai_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    return _openai_client


# ── Session management ──────────────────────────────────────


async def create_session(user_id: str, title: str = "New Chat") -> dict:
    """Create a new chat session for a user.

    Each session is an independent conversation thread. Users can have
    multiple sessions. Chat sessions are independent from Pinecone
    namespaces — all sessions query the same user namespace.

    Args:
        user_id: Authenticated user's MongoDB ObjectId string.
        title: Display title for the session (default 'New Chat').

    Returns:
        Dict with session id, title, message_count, and created_at.
    """
    db = get_db()
    doc = {"user_id": user_id, "title": title, "message_count": 0}
    result = await db.chat_sessions.insert_one(doc)
    session_id = str(result.inserted_id)
    logger.info("chat_session_created", session_id=session_id)
    return {
        "id": session_id,
        "title": title,
        "message_count": 0,
        "created_at": result.inserted_id.generation_time,
    }


async def list_sessions(user_id: str, page: int = 1, limit: int = 20) -> dict:
    """Retrieve a paginated list of the user's chat sessions.

    Returns sessions sorted by newest first. Used by the chat sidebar
    in the frontend to display available conversations.

    Args:
        user_id: Authenticated user's ID — only their sessions are returned.
        page: Page number (1-indexed).
        limit: Sessions per page.

    Returns:
        Dict with 'data' (list of session dicts) and 'meta' (pagination).
    """
    db = get_db()
    query = {"user_id": user_id}
    total = await db.chat_sessions.count_documents(query)
    skip = (page - 1) * limit

    cursor = db.chat_sessions.find(query).sort("_id", -1).skip(skip).limit(limit)
    sessions = []
    async for s in cursor:
        sessions.append({
            "id": str(s["_id"]),
            "title": s.get("title", "New Chat"),
            "message_count": s.get("message_count", 0),
            "created_at": s["_id"].generation_time,
        })

    pages = (total + limit - 1) // limit
    return {
        "data": sessions,
        "meta": {"total": total, "page": page, "limit": limit, "pages": pages},
    }


async def get_session(user_id: str, session_id: str) -> dict:
    """Retrieve a single chat session by ID, scoped to the user.

    Verifies ownership — raises 404 if the session doesn't exist or
    belongs to a different user, preventing cross-user access.

    Args:
        user_id: Authenticated user's ID for ownership check.
        session_id: MongoDB ObjectId string of the session.

    Returns:
        Dict with session id, title, message_count, and created_at.
    """
    db = get_db()
    session = await db.chat_sessions.find_one({"_id": ObjectId(session_id), "user_id": user_id})
    if not session:
        raise NotFoundException("Chat session")
    return {
        "id": str(session["_id"]),
        "title": session.get("title", "New Chat"),
        "message_count": session.get("message_count", 0),
        "created_at": session["_id"].generation_time,
    }


async def delete_session(user_id: str, session_id: str) -> None:
    """Delete a chat session and all its messages.

    Cascading delete: removes all messages in the session first,
    then the session document itself. Verifies ownership before
    deletion. Raises 404 if session not found or not owned by user.

    Args:
        user_id: Authenticated user's ID for ownership check.
        session_id: MongoDB ObjectId string of the session to delete.
    """
    db = get_db()
    session = await db.chat_sessions.find_one({"_id": ObjectId(session_id), "user_id": user_id})
    if not session:
        raise NotFoundException("Chat session")
    await db.messages.delete_many({"session_id": session_id})
    await db.chat_sessions.delete_one({"_id": ObjectId(session_id)})
    logger.info("chat_session_deleted", session_id=session_id)


# ── Messages + RAG ──────────────────────────────────────────


async def get_messages(session_id: str, user_id: str, page: int = 1, limit: int = 50) -> dict:
    """Retrieve paginated message history for a chat session.

    Returns messages in chronological order (oldest first). Includes
    source citations on assistant messages so the frontend can display
    which document chunks were used to generate each answer.
    Verifies session ownership before returning any data.

    Args:
        session_id: MongoDB ObjectId string of the chat session.
        user_id: Authenticated user's ID for ownership verification.
        page: Page number (1-indexed).
        limit: Messages per page (default 50).

    Returns:
        Dict with 'data' (list of message dicts) and 'meta' (pagination).
    """
    db = get_db()
    # Verify session ownership
    session = await db.chat_sessions.find_one({"_id": ObjectId(session_id), "user_id": user_id})
    if not session:
        raise NotFoundException("Chat session")

    query = {"session_id": session_id}
    total = await db.messages.count_documents(query)
    skip = (page - 1) * limit

    cursor = db.messages.find(query).sort("_id", 1).skip(skip).limit(limit)
    messages = []
    async for msg in cursor:
        messages.append({
            "id": str(msg["_id"]),
            "session_id": msg["session_id"],
            "role": msg["role"],
            "content": msg["content"],
            "sources": msg.get("sources", []),
            "created_at": msg["_id"].generation_time,
        })

    pages = (total + limit - 1) // limit
    return {
        "data": messages,
        "meta": {"total": total, "page": page, "limit": limit, "pages": pages},
    }


async def send_message(session_id: str, user_id: str, content: str) -> dict:
    """Execute the full RAG (Retrieval-Augmented Generation) pipeline.

    This is the core function of VectorVault. End-to-end flow:

    1. Save the user's message to MongoDB
    2. Embed the query text using OpenAI text-embedding-3-small
    3. Search Pinecone in the user's namespace for the top-K most
       similar chunks (semantic search)
    4. Build context from retrieved chunks with source file attribution
    5. Load last 10 messages from the session as conversation history
    6. Construct the prompt: system instructions + context + history + query
    7. Call GPT-4o with temperature=0.3 for factual, grounded responses
    8. Save the assistant's response with source citations and token usage
    9. Increment the session's message counter

    The namespace is always derived server-side from the authenticated
    user_id — never from the client — ensuring tenant isolation.

    Args:
        session_id: MongoDB ObjectId string of the chat session.
        user_id: Authenticated user's ID (used to derive Pinecone namespace).
        content: The user's question or message text (1-4000 chars).

    Returns:
        Dict with the assistant's message (id, content, sources, created_at).
    """
    db = get_db()
    namespace = f"user_{user_id}"

    # Verify session ownership
    session = await db.chat_sessions.find_one({"_id": ObjectId(session_id), "user_id": user_id})
    if not session:
        raise NotFoundException("Chat session")

    # 1. Save user message
    user_msg = {
        "session_id": session_id,
        "role": MessageRole.USER,
        "content": content,
    }
    await db.messages.insert_one(user_msg)

    # 2. Embed the user query
    query_embedding = await embedding_service.embed_query(content)

    # 3. Retrieve relevant chunks from Pinecone
    matches = await pinecone_service.query_vectors(
        namespace=namespace,
        query_vector=query_embedding,
        top_k=settings.TOP_K,
    )

    # 4. Build context from retrieved chunks
    sources = []
    context_parts = []
    for match in matches:
        metadata = match.get("metadata", {})
        chunk_text = metadata.get("text", "")
        file_name = metadata.get("file_name", "unknown")
        document_id = metadata.get("document_id", "")

        if chunk_text:
            context_parts.append(f"[Source: {file_name}]\n{chunk_text}")
            sources.append({
                "chunk_id": match["id"],
                "document_id": document_id,
                "file_name": file_name,
                "text": chunk_text,
                "score": match["score"],
            })

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant context found."

    # 5. Get conversation history (last 10 messages)
    history_cursor = db.messages.find({"session_id": session_id}).sort("_id", -1).limit(10)
    history_messages = []
    async for msg in history_cursor:
        history_messages.append({"role": msg["role"], "content": msg["content"]})
    history_messages.reverse()

    # 6. Build prompt and call OpenAI
    system_prompt = (
        "You are a helpful AI assistant for VectorVault. "
        "Answer questions based on the provided context from the user's uploaded documents. "
        "If the context doesn't contain enough information to answer, say so clearly. "
        "Always cite which source documents support your answer.\n\n"
        f"Context:\n{context}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    # Add conversation history (skip system messages)
    for msg in history_messages[:-1]:  # Exclude the current user message we just saved
        if msg["role"] in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": content})

    client = _get_openai()
    response = await client.chat.completions.create(
        model=settings.OPENAI_CHAT_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=2000,
    )

    assistant_content = response.choices[0].message.content or ""
    token_usage = {
        "prompt": response.usage.prompt_tokens if response.usage else 0,
        "completion": response.usage.completion_tokens if response.usage else 0,
    }

    # 7. Save assistant message
    assistant_msg = {
        "session_id": session_id,
        "role": MessageRole.ASSISTANT,
        "content": assistant_content,
        "sources": sources,
        "token_usage": token_usage,
    }
    result = await db.messages.insert_one(assistant_msg)

    # 8. Update session message count
    await db.chat_sessions.update_one(
        {"_id": ObjectId(session_id)},
        {"$inc": {"message_count": 2}},
    )

    logger.info(
        "rag_response_generated",
        session_id=session_id,
        sources_count=len(sources),
        tokens=token_usage,
    )

    return {
        "id": str(result.inserted_id),
        "session_id": session_id,
        "role": "assistant",
        "content": assistant_content,
        "sources": sources,
        "created_at": result.inserted_id.generation_time,
    }
