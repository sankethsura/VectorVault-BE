from datetime import datetime

from pydantic import BaseModel, Field


class ChunkModel(BaseModel):
    """MongoDB 'chunks' collection schema.

    Represents a single text chunk extracted from a JSON document.
    Links back to the parent document and user. Stores the full
    text_representation (used for display in source citations) and
    the vector_id referencing the corresponding Pinecone embedding.
    The vector_id is essential for cascading deletion when a document
    is removed — it maps MongoDB chunks to Pinecone vectors.
    """

    document_id: str
    user_id: str
    section_type: str = "content"
    text_representation: str
    vector_id: str = ""
    chunk_index: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"collection": "chunks"}
