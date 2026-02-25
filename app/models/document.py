from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    """Lifecycle states of a document through the ingestion pipeline.

    PENDING    → Just uploaded, not yet queued
    PROCESSING → Worker has picked up the job, actively chunking/embedding
    COMPLETED  → All chunks embedded and upserted to Pinecone
    FAILED     → An error occurred during processing (see error_message)
    """

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentModel(BaseModel):
    """MongoDB 'documents' collection schema.

    Represents an uploaded JSON file. Stores the raw JSON content,
    S3 file URL, processing status, and chunk count. The user_id field
    scopes all queries to the authenticated user for tenant isolation.
    """

    user_id: str
    file_name: str
    s3_url: str = ""
    raw_json: dict | list | None = None
    status: DocumentStatus = DocumentStatus.PENDING
    chunk_count: int = 0
    error_message: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"collection": "documents"}
