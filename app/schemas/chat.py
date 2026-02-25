from datetime import datetime

from pydantic import BaseModel, Field

from app.models.message import SourceChunk
from app.schemas.common import PaginationMeta


class CreateSessionRequest(BaseModel):
    title: str = "New Chat"


class SendMessageRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)


class ChatSessionResponse(BaseModel):
    id: str
    title: str
    message_count: int
    created_at: datetime


class ChatSessionListResponse(BaseModel):
    success: bool = True
    data: list[ChatSessionResponse]
    meta: PaginationMeta


class MessageResponse(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    sources: list[SourceChunk] = Field(default_factory=list)
    created_at: datetime


class MessageListResponse(BaseModel):
    success: bool = True
    data: list[MessageResponse]
    meta: PaginationMeta
