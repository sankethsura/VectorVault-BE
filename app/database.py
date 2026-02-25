import structlog
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.config import settings

logger = structlog.get_logger(__name__)

_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


async def connect_db() -> None:
    """Initialize the MongoDB connection using Motor async driver.

    Creates a singleton client and database reference. Verifies the
    connection is alive by issuing a ping command. Called once during
    FastAPI lifespan startup. Raises on connection failure.
    """
    global _client, _db
    logger.info("connecting_to_mongodb", uri=settings.MONGODB_URI[:20] + "...")
    _client = AsyncIOMotorClient(settings.MONGODB_URI)
    _db = _client[settings.MONGODB_DB_NAME]
    # Verify connection
    await _client.admin.command("ping")
    logger.info("mongodb_connected", db=settings.MONGODB_DB_NAME)


async def disconnect_db() -> None:
    """Gracefully close the MongoDB connection.

    Called during FastAPI lifespan shutdown to release the connection
    pool and clean up resources. Safe to call even if not connected.
    """
    global _client, _db
    if _client:
        _client.close()
        _client = None
        _db = None
        logger.info("mongodb_disconnected")


def get_db() -> AsyncIOMotorDatabase:
    """Return the active MongoDB database instance.

    Used as a dependency throughout the application to access collections.
    Raises RuntimeError if called before connect_db() has been invoked,
    ensuring the app never operates with an uninitialized database.
    """
    if _db is None:
        raise RuntimeError("Database not initialized. Call connect_db() first.")
    return _db


async def create_indexes() -> None:
    """Create MongoDB indexes for all collections on startup.

    Ensures fast query performance for common access patterns:
    - users: unique email index for login lookups
    - documents: compound (user_id, created_at) for listing, status for filtering
    - chunks: document_id for deletion, user_id for scoping, vector_id for Pinecone reference
    - chat_sessions: compound (user_id, created_at) for listing
    - messages: compound (session_id, created_at) for ordered retrieval

    Idempotent — safe to call on every startup. Skips if index already exists.
    """
    db = get_db()

    # Users
    await db.users.create_index("email", unique=True)

    # Documents
    await db.documents.create_index([("user_id", 1), ("created_at", -1)])
    await db.documents.create_index("status")

    # Chunks
    await db.chunks.create_index("document_id")
    await db.chunks.create_index("user_id")
    await db.chunks.create_index("vector_id")

    # Chat sessions
    await db.chat_sessions.create_index([("user_id", 1), ("created_at", -1)])

    # Messages
    await db.messages.create_index([("session_id", 1), ("created_at", 1)])

    logger.info("database_indexes_created")
