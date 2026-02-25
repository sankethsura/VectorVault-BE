from datetime import datetime

from pydantic import BaseModel

from app.schemas.common import PaginationMeta


class DocumentResponse(BaseModel):
    id: str
    file_name: str
    status: str
    chunk_count: int
    s3_url: str
    error_message: str | None = None
    progress: int = 0
    created_at: datetime


class DocumentListResponse(BaseModel):
    success: bool = True
    data: list[DocumentResponse]
    meta: PaginationMeta
