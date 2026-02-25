"""Ingestion pipeline - runs in RQ worker process.

Processes a document: parse JSON, chunk, embed, upsert to Pinecone, update MongoDB.
"""

import asyncio
import logging
import uuid

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient
from openai import AsyncOpenAI
from pinecone import Pinecone

from app.config import settings
from app.models.document import DocumentStatus
from app.utils.chunker import chunk_json_data

logger = logging.getLogger(__name__)


def process_document(document_id: str, user_id: str) -> None:
    """RQ job entry point — bridge from sync RQ worker to async pipeline.

    Called by the Redis Queue worker when a new ingestion job is dequeued.
    Creates a fresh event loop and runs the async processing pipeline.
    This is the function referenced in queue.enqueue() calls.

    Args:
        document_id: MongoDB ObjectId string of the document to process.
        user_id: Owner's user ID, used to derive the Pinecone namespace.
    """
    asyncio.run(_process_document_async(document_id, user_id))


async def _process_document_async(document_id: str, user_id: str) -> None:
    """Execute the full async document ingestion pipeline.

    End-to-end flow:
    1. Fetch the document's raw JSON from MongoDB
    2. Update document status to 'processing'
    3. Extract text fields from JSON with structural path context
    4. Split text into chunks (1000 chars, 200 overlap)
    5. Generate embeddings via OpenAI text-embedding-3-small (batched at 50)
    6. Batch upsert vectors to Pinecone under namespace 'user_{user_id}' (batched at 100)
    7. Store chunk records in MongoDB with vector_id references
    8. Update document status to 'completed' with chunk count

    On failure at any step: sets document status to 'failed' with the
    error message, then re-raises the exception for RQ's retry/failure handling.

    Creates its own MongoDB client (separate from the API's) since this
    runs in an independent worker process.

    Args:
        document_id: MongoDB ObjectId string of the document.
        user_id: Owner's user ID for Pinecone namespace derivation.
    """
    client = AsyncIOMotorClient(settings.MONGODB_URI)
    db = client[settings.MONGODB_DB_NAME]
    namespace = f"user_{user_id}"

    try:
        # 1. Fetch document from MongoDB
        doc = await db.documents.find_one({"_id": ObjectId(document_id)})
        if not doc:
            logger.error(f"Document {document_id} not found")
            return

        raw_json = doc.get("raw_json")
        if raw_json is None:
            raise ValueError("No raw JSON data found in document")

        file_name = doc["file_name"]
        logger.info(f"Processing document {document_id}: {file_name}")

        # Helper to update progress in MongoDB
        async def set_progress(pct: int) -> None:
            await db.documents.update_one(
                {"_id": ObjectId(document_id)},
                {"$set": {"progress": pct}},
            )

        # Update status to processing
        await db.documents.update_one(
            {"_id": ObjectId(document_id)},
            {"$set": {"status": DocumentStatus.PROCESSING, "progress": 0}},
        )

        # 2. Chunk the JSON data
        chunks = chunk_json_data(
            raw_json,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

        if not chunks:
            raise ValueError("No text content could be extracted from JSON")

        logger.info(f"Generated {len(chunks)} chunks from {file_name}")
        await set_progress(10)

        # 3. Generate embeddings (10% → 70%)
        openai_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        texts = [chunk.text for chunk in chunks]
        all_embeddings: list[list[float]] = []

        batch_size = 50
        total_embed_batches = max(1, (len(texts) + batch_size - 1) // batch_size)
        for batch_idx, i in enumerate(range(0, len(texts), batch_size)):
            batch = texts[i : i + batch_size]
            response = await openai_client.embeddings.create(
                model=settings.OPENAI_EMBEDDING_MODEL,
                input=batch,
            )
            all_embeddings.extend([item.embedding for item in response.data])
            pct = 10 + int((batch_idx + 1) / total_embed_batches * 60)
            await set_progress(pct)

        logger.info(f"Generated {len(all_embeddings)} embeddings")

        # 4. Upsert vectors to Pinecone (70% → 90%)
        pinecone_client = Pinecone(api_key=settings.PINECONE_API_KEY)
        index = pinecone_client.Index(settings.PINECONE_INDEX)

        vectors = []
        chunk_docs = []
        for i, (chunk, embedding) in enumerate(zip(chunks, all_embeddings)):
            vector_id = f"{document_id}_{i}_{uuid.uuid4().hex[:8]}"
            vectors.append({
                "id": vector_id,
                "values": embedding,
                "metadata": {
                    "document_id": document_id,
                    "user_id": user_id,
                    "file_name": file_name,
                    "chunk_index": i,
                    "section_type": chunk.section_type,
                    "text": chunk.text[:1000],  # Pinecone metadata limit
                },
            })
            chunk_docs.append({
                "document_id": document_id,
                "user_id": user_id,
                "section_type": chunk.section_type,
                "text_representation": chunk.text,
                "vector_id": vector_id,
                "chunk_index": i,
            })

        # Batch upsert to Pinecone
        upsert_batch_size = 100
        total_upsert_batches = max(1, (len(vectors) + upsert_batch_size - 1) // upsert_batch_size)
        for batch_idx, i in enumerate(range(0, len(vectors), upsert_batch_size)):
            batch = vectors[i : i + upsert_batch_size]
            index.upsert(vectors=batch, namespace=namespace)
            pct = 70 + int((batch_idx + 1) / total_upsert_batches * 20)
            await set_progress(pct)

        logger.info(f"Upserted {len(vectors)} vectors to namespace {namespace}")

        # 5. Store chunk records in MongoDB
        if chunk_docs:
            await db.chunks.insert_many(chunk_docs)
        await set_progress(95)

        # 6. Update document status
        await db.documents.update_one(
            {"_id": ObjectId(document_id)},
            {
                "$set": {
                    "status": DocumentStatus.COMPLETED,
                    "chunk_count": len(chunks),
                    "progress": 100,
                }
            },
        )

        logger.info(f"Document {document_id} processing completed: {len(chunks)} chunks")

    except Exception as e:
        logger.error(f"Document {document_id} processing failed: {e}")
        await db.documents.update_one(
            {"_id": ObjectId(document_id)},
            {
                "$set": {
                    "status": DocumentStatus.FAILED,
                    "error_message": str(e),
                }
            },
        )
        raise
    finally:
        client.close()
