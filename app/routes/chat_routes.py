from fastapi import APIRouter, Depends, Query

from app.schemas.chat import (
    CreateSessionRequest,
    SendMessageRequest,
    ChatSessionResponse,
    ChatSessionListResponse,
    MessageResponse,
    MessageListResponse,
)
from app.services import chat_service
from app.utils.dependencies import AuthenticatedUser, get_current_user

router = APIRouter()


# ── Sessions ─────────────────────────────────────────────────


@router.post("/sessions")
async def create_session(
    body: CreateSessionRequest,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """POST /chat/sessions — Create a new chat session.

    Initializes an empty conversation thread for the user. Each session
    maintains independent message history but queries the same Pinecone
    namespace (user's full document corpus).
    """
    result = await chat_service.create_session(user.user_id, body.title)
    return {"success": True, "data": result}


@router.get("/sessions", response_model=ChatSessionListResponse)
async def list_sessions(
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    user: AuthenticatedUser = Depends(get_current_user),
) -> ChatSessionListResponse:
    """GET /chat/sessions — List the user's chat sessions.

    Returns sessions sorted newest-first with pagination. Used by
    the chat sidebar to display available conversations.
    """
    result = await chat_service.list_sessions(user.user_id, page, limit)
    return ChatSessionListResponse(**result)


@router.get("/sessions/{session_id}")
async def get_session(
    session_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """GET /chat/sessions/:id — Retrieve a single chat session's details.

    Returns session metadata (title, message count). Scoped to the
    authenticated user — returns 404 for other users' sessions.
    """
    result = await chat_service.get_session(user.user_id, session_id)
    return {"success": True, "data": result}


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """DELETE /chat/sessions/:id — Delete a chat session and all its messages.

    Permanently removes the session and its entire message history.
    Does not affect Pinecone vectors or uploaded documents.
    """
    await chat_service.delete_session(user.user_id, session_id)
    return {"success": True, "data": {"deleted": True}}


# ── Messages ─────────────────────────────────────────────────


@router.get("/sessions/{session_id}/messages", response_model=MessageListResponse)
async def list_messages(
    session_id: str,
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=100),
    user: AuthenticatedUser = Depends(get_current_user),
) -> MessageListResponse:
    """GET /chat/sessions/:id/messages — Retrieve message history for a session.

    Returns messages in chronological order with pagination. Assistant
    messages include source citations (chunk text, file name, similarity
    score) so the frontend can render expandable source cards.
    """
    result = await chat_service.get_messages(session_id, user.user_id, page, limit)
    return MessageListResponse(**result)


@router.post("/sessions/{session_id}/messages")
async def send_message(
    session_id: str,
    body: SendMessageRequest,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """POST /chat/sessions/:id/messages — Send a message and get a RAG response.

    The core endpoint of VectorVault. Triggers the full RAG pipeline:
    embed query → search Pinecone → build context → call GPT-4o → store response.
    Returns the assistant's answer with source citations showing which
    document chunks were used. Conversation history is maintained per session.
    """
    result = await chat_service.send_message(session_id, user.user_id, body.content)
    return {"success": True, "data": result}
