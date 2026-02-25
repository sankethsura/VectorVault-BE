import structlog
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.database import connect_db, disconnect_db, create_indexes
from app.routes import api_router
from app.utils.exceptions import AppException

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    logger_factory=structlog.stdlib.LoggerFactory(),
)

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Manage application startup and shutdown lifecycle.

    Startup: connects to MongoDB, creates database indexes.
    Shutdown: disconnects from MongoDB, releases resources.
    Uses FastAPI's lifespan pattern (replaces deprecated on_event).
    """
    logger.info("starting_application", env=settings.APP_ENV)
    await connect_db()
    await create_indexes()
    yield
    await disconnect_db()
    logger.info("application_shutdown")


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="Multi-tenant AI retrieval SaaS",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handlers
@app.exception_handler(AppException)
async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    """Handle all known application exceptions (AppException subclasses).

    Converts structured AppException into a consistent JSON error response
    with format: { success: false, error: { code, message, details } }.
    This ensures every error the API raises follows the same shape.
    """
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": {
                "code": exc.code,
                "message": exc.error_message,
                "details": exc.details,
            },
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler for any unhandled exceptions.

    Logs the full error with request path for debugging, then returns
    a generic 500 response without leaking internal error details to
    the client. Acts as the last safety net for unexpected failures.
    """
    logger.error("unhandled_exception", error=str(exc), path=request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": {
                "code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred",
            },
        },
    )


# Health check
@app.get("/health")
async def health_check() -> dict:
    """Return a simple health status for load balancers and monitoring.

    No authentication required. Used by Docker healthchecks, Kubernetes
    probes, and uptime monitors to verify the API process is running.
    """
    return {"status": "ok", "service": settings.APP_NAME}


# Mount API routes
app.include_router(api_router)
