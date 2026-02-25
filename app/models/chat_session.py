from datetime import datetime

from pydantic import BaseModel, Field


class ChatSessionModel(BaseModel):
    """MongoDB 'chat_sessions' collection schema.

    Represents a conversation thread. Each user can have multiple
    independent sessions. Sessions are independent from Pinecone
    namespaces — all sessions for a user query the same vector space.
    The message_count is denormalized here for quick display in the
    chat sidebar without counting messages.
    """

    user_id: str
    title: str = "New Chat"
    message_count: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"collection": "chat_sessions"}
