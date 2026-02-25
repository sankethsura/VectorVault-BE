"""API route registry — mounts all sub-routers under /api/v1.

All authenticated endpoints require Authorization: Bearer <JWT>.
Route groups:
  /api/v1/auth/*       — Registration, login, user profile (auth_routes)
  /api/v1/documents/*  — File upload, listing, deletion (document_routes)
  /api/v1/chat/*       — Chat sessions and RAG messages (chat_routes)
"""

from fastapi import APIRouter

from app.routes.auth_routes import router as auth_router
from app.routes.document_routes import router as document_router
from app.routes.chat_routes import router as chat_router

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(auth_router, prefix="/auth", tags=["Auth"])
api_router.include_router(document_router, prefix="/documents", tags=["Documents"])
api_router.include_router(chat_router, prefix="/chat", tags=["Chat"])
