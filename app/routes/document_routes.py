from fastapi import APIRouter, Depends, UploadFile, File, Query

from app.services import document_service
from app.schemas.document import DocumentResponse, DocumentListResponse
from app.utils.dependencies import AuthenticatedUser, get_current_user

router = APIRouter()


@router.post("/upload", status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """POST /documents/upload — Upload a JSON file for ingestion.

    Accepts a multipart file upload. Validates the file (JSON only, max 10MB),
    stores it in S3 + MongoDB, and enqueues an async ingestion job.
    Returns 202 Accepted immediately — processing happens in the background
    worker. The frontend polls GET /documents to track processing status.
    """
    content = await file.read()
    result = await document_service.upload_document(
        user_id=user.user_id,
        file_name=file.filename or "untitled.json",
        file_content=content,
    )
    return {"success": True, "data": result}


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    status: str | None = Query(None),
    user: AuthenticatedUser = Depends(get_current_user),
) -> DocumentListResponse:
    """GET /documents — List the user's uploaded documents with pagination.

    Returns documents sorted newest-first. Supports optional status filter
    (pending, processing, completed, failed). The frontend auto-refreshes
    this every 5 seconds to show live ingestion progress.
    """
    result = await document_service.list_documents(
        user_id=user.user_id,
        page=page,
        limit=limit,
        status=status,
    )
    return DocumentListResponse(**result)


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """GET /documents/:id — Retrieve details of a single document.

    Returns the document's metadata including processing status,
    chunk count, and error message if failed. Scoped to the
    authenticated user — returns 404 for other users' documents.
    """
    result = await document_service.get_document(user.user_id, document_id)
    return {"success": True, "data": result}


@router.post("/{document_id}/retry")
async def retry_document(
    document_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """POST /documents/:id/retry — Re-process a failed document.

    Resets the document status to 'processing' and enqueues a new
    ingestion job. Only works on documents with status 'failed'.
    """
    result = await document_service.retry_document(user.user_id, document_id)
    return {"success": True, "data": result}


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
) -> dict:
    """DELETE /documents/:id — Delete a document and all associated data.

    Cascading delete across Pinecone (vectors), S3 (raw file), and
    MongoDB (document + chunk records). Irreversible operation.
    Scoped to the authenticated user.
    """
    await document_service.delete_document(user.user_id, document_id)
    return {"success": True, "data": {"deleted": True}}
