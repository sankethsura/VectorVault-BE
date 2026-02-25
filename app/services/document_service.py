import json
import structlog
import boto3
from bson import ObjectId
from redis import Redis
from rq import Queue

from app.config import settings
from app.database import get_db
from app.models.document import DocumentStatus
from app.utils.exceptions import (
    NotFoundException,
    InvalidFileTypeException,
    FileTooLargeException,
    ValidationException,
)

logger = structlog.get_logger(__name__)


def _get_s3_client():
    """Create and return a boto3 S3 client using configured AWS credentials.

    Called for each S3 operation (upload/delete). Uses credentials
    from config. If AWS credentials are empty, S3 operations will fail
    gracefully and the app falls back to storing raw JSON in MongoDB only.
    """
    return boto3.client(
        "s3",
        aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
        aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
        region_name=settings.AWS_REGION,
    )


def _get_queue() -> Queue:
    """Create and return an RQ Queue connected to Redis for async ingestion.

    Returns a Queue named 'ingestion' that the worker process listens on.
    Jobs enqueued here are picked up by worker/worker.py and processed
    by worker/ingestion_pipeline.py.
    """
    redis_conn = Redis.from_url(settings.REDIS_URL)
    return Queue("ingestion", connection=redis_conn)


async def upload_document(
    user_id: str,
    file_name: str,
    file_content: bytes,
) -> dict:
    """Handle a JSON file upload end-to-end.

    Validation pipeline:
    1. Verify .json extension — rejects non-JSON files (415)
    2. Check file size against MAX_FILE_SIZE_MB limit (413)
    3. Parse content as JSON — rejects malformed JSON (422)

    Storage pipeline:
    4. Upload raw file to S3 (graceful fallback if S3 unavailable)
    5. Store document metadata + raw JSON in MongoDB with status 'processing'

    Async processing:
    6. Enqueue an ingestion job to Redis Queue for the worker to pick up
    7. Return 202 Accepted immediately — processing happens in background

    Args:
        user_id: Authenticated user's MongoDB ObjectId string.
        file_name: Original filename from the upload (e.g., 'data.json').
        file_content: Raw file bytes from the multipart upload.

    Returns:
        Dict with document id, file_name, status, and s3_url.
    """
    # Validate file extension
    if not file_name.lower().endswith(".json"):
        raise InvalidFileTypeException()

    # Validate file size
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    if len(file_content) > max_bytes:
        raise FileTooLargeException(settings.MAX_FILE_SIZE_MB)

    # Validate JSON content
    try:
        raw_json = json.loads(file_content)
    except json.JSONDecodeError as e:
        raise ValidationException(f"Invalid JSON: {e.msg}")

    db = get_db()

    # Upload to S3
    s3_key = f"uploads/{user_id}/{ObjectId()}/{file_name}"
    s3_url = ""
    try:
        s3_client = _get_s3_client()
        s3_client.put_object(
            Bucket=settings.S3_BUCKET_NAME,
            Key=s3_key,
            Body=file_content,
            ContentType="application/json",
        )
        s3_url = f"s3://{settings.S3_BUCKET_NAME}/{s3_key}"
        logger.info("file_uploaded_to_s3", key=s3_key)
    except Exception as e:
        logger.warning("s3_upload_failed", error=str(e))
        # Continue without S3 - raw JSON is stored in Mongo as fallback

    # Save document to MongoDB
    doc = {
        "user_id": user_id,
        "file_name": file_name,
        "s3_url": s3_url,
        "raw_json": raw_json,
        "status": DocumentStatus.PROCESSING,
        "chunk_count": 0,
    }
    result = await db.documents.insert_one(doc)
    doc_id = str(result.inserted_id)

    # Enqueue ingestion job
    try:
        queue = _get_queue()
        queue.enqueue(
            "worker.ingestion_pipeline.process_document",
            doc_id,
            user_id,
            job_timeout="10m",
        )
        logger.info("ingestion_job_enqueued", document_id=doc_id)
    except Exception as e:
        logger.error("queue_enqueue_failed", error=str(e), document_id=doc_id)
        await db.documents.update_one(
            {"_id": ObjectId(doc_id)},
            {"$set": {"status": DocumentStatus.FAILED, "error_message": "Failed to enqueue processing job"}},
        )

    return {
        "id": doc_id,
        "file_name": file_name,
        "status": DocumentStatus.PROCESSING,
        "s3_url": s3_url,
    }


async def list_documents(
    user_id: str,
    page: int = 1,
    limit: int = 20,
    status: str | None = None,
) -> dict:
    """Retrieve a paginated list of the user's uploaded documents.

    Returns documents sorted by newest first. Optionally filters by
    processing status (pending, processing, completed, failed). The
    frontend polls this endpoint to show real-time status updates
    as documents move through the ingestion pipeline.

    Args:
        user_id: Authenticated user's ID — only their documents are returned.
        page: Page number (1-indexed).
        limit: Documents per page (max 100).
        status: Optional filter by document processing status.

    Returns:
        Dict with 'data' (list of document dicts) and 'meta' (pagination info).
    """
    db = get_db()
    query: dict = {"user_id": user_id}
    if status:
        query["status"] = status

    total = await db.documents.count_documents(query)
    skip = (page - 1) * limit

    cursor = db.documents.find(query).sort("_id", -1).skip(skip).limit(limit)
    docs = []
    async for doc in cursor:
        docs.append({
            "id": str(doc["_id"]),
            "file_name": doc["file_name"],
            "status": doc["status"],
            "chunk_count": doc.get("chunk_count", 0),
            "s3_url": doc.get("s3_url", ""),
            "error_message": doc.get("error_message"),
            "progress": doc.get("progress", 0),
            "created_at": doc["_id"].generation_time,
        })

    pages = (total + limit - 1) // limit
    return {
        "data": docs,
        "meta": {"total": total, "page": page, "limit": limit, "pages": pages},
    }


async def get_document(user_id: str, document_id: str) -> dict:
    """Retrieve a single document's details by ID.

    Scoped to the authenticated user — a user cannot fetch another
    user's document even if they know the ID. Raises 404 if the
    document doesn't exist or belongs to a different user.

    Args:
        user_id: Authenticated user's ID for ownership verification.
        document_id: MongoDB ObjectId string of the document.

    Returns:
        Dict with document fields (id, file_name, status, chunk_count, etc.).
    """
    db = get_db()
    doc = await db.documents.find_one({"_id": ObjectId(document_id), "user_id": user_id})
    if not doc:
        raise NotFoundException("Document")

    return {
        "id": str(doc["_id"]),
        "file_name": doc["file_name"],
        "status": doc["status"],
        "chunk_count": doc.get("chunk_count", 0),
        "s3_url": doc.get("s3_url", ""),
        "error_message": doc.get("error_message"),
        "progress": doc.get("progress", 0),
        "created_at": doc["_id"].generation_time,
    }


async def retry_document(user_id: str, document_id: str) -> dict:
    """Re-enqueue a failed document for ingestion processing.

    Resets the document status from 'failed' to 'processing', clears
    the error message, and enqueues a new ingestion job. Only works
    on documents with status 'failed'.

    Args:
        user_id: Authenticated user's ID for ownership verification.
        document_id: MongoDB ObjectId string of the document to retry.

    Returns:
        Dict with document fields reflecting the updated status.
    """
    db = get_db()
    doc = await db.documents.find_one({"_id": ObjectId(document_id), "user_id": user_id})
    if not doc:
        raise NotFoundException("Document")

    if doc["status"] != DocumentStatus.FAILED:
        raise ValidationException("Only failed documents can be retried")

    # Reset status
    await db.documents.update_one(
        {"_id": ObjectId(document_id)},
        {"$set": {"status": DocumentStatus.PROCESSING, "error_message": None, "progress": 0}},
    )

    # Re-enqueue ingestion job
    try:
        queue = _get_queue()
        queue.enqueue(
            "worker.ingestion_pipeline.process_document",
            document_id,
            user_id,
            job_timeout="10m",
        )
        logger.info("retry_job_enqueued", document_id=document_id)
    except Exception as e:
        logger.error("retry_enqueue_failed", error=str(e), document_id=document_id)
        await db.documents.update_one(
            {"_id": ObjectId(document_id)},
            {"$set": {"status": DocumentStatus.FAILED, "error_message": "Failed to enqueue retry job"}},
        )

    return {
        "id": document_id,
        "file_name": doc["file_name"],
        "status": DocumentStatus.PROCESSING,
        "s3_url": doc.get("s3_url", ""),
    }


async def delete_document(user_id: str, document_id: str) -> None:
    """Permanently delete a document and all its associated data.

    Cascading deletion across three systems:
    1. Pinecone — removes all embedding vectors for this document's chunks
    2. S3 — deletes the raw JSON file from cloud storage
    3. MongoDB — removes the document record and all chunk records

    Scoped to the authenticated user. Raises 404 if the document
    doesn't exist or belongs to another user. S3 deletion failures
    are logged but don't block the overall operation.

    Args:
        user_id: Authenticated user's ID for ownership verification.
        document_id: MongoDB ObjectId string of the document to delete.
    """
    db = get_db()
    doc = await db.documents.find_one({"_id": ObjectId(document_id), "user_id": user_id})
    if not doc:
        raise NotFoundException("Document")

    # Collect vector IDs from chunks
    vector_ids: list[str] = []
    async for chunk in db.chunks.find({"document_id": document_id}, {"vector_id": 1}):
        if chunk.get("vector_id"):
            vector_ids.append(chunk["vector_id"])

    # Delete vectors from Pinecone
    if vector_ids:
        from app.services import pinecone_service
        namespace = f"user_{user_id}"
        await pinecone_service.delete_vectors(namespace, vector_ids)

    # Delete from S3 if exists
    if doc.get("s3_url"):
        try:
            s3_key = doc["s3_url"].replace(f"s3://{settings.S3_BUCKET_NAME}/", "")
            s3_client = _get_s3_client()
            s3_client.delete_object(Bucket=settings.S3_BUCKET_NAME, Key=s3_key)
        except Exception as e:
            logger.warning("s3_delete_failed", error=str(e))

    # Delete chunks and document from MongoDB
    await db.chunks.delete_many({"document_id": document_id})
    await db.documents.delete_one({"_id": ObjectId(document_id)})

    logger.info("document_deleted", document_id=document_id, vectors_removed=len(vector_ids))
