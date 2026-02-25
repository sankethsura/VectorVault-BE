from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Central configuration class for the VectorVault backend.

    Loads all environment variables from a .env file and validates them
    using Pydantic. Any missing required field (marked with Field(...))
    will cause the application to fail fast at startup with a clear error.
    """

    # App
    APP_NAME: str = "VectorVault"
    APP_ENV: str = "development"
    DEBUG: bool = False
    API_PORT: int = 8000
    API_HOST: str = "0.0.0.0"

    # MongoDB
    MONGODB_URI: str = Field(..., description="MongoDB connection string")
    MONGODB_DB_NAME: str = "vectorvault"

    # Auth
    JWT_SECRET_KEY: str = Field(..., description="Secret key for JWT signing")
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRATION_HOURS: int = 24
    GOOGLE_CLIENT_ID: str = Field(default="", description="Google OAuth client ID")

    # Pinecone
    PINECONE_API_KEY: str = Field(..., description="Pinecone API key")
    PINECONE_INDEX: str = Field(..., description="Pinecone index name")

    # OpenAI
    OPENAI_API_KEY: str = Field(..., description="OpenAI API key")
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_CHAT_MODEL: str = "gpt-4o"
    EMBEDDING_DIMENSIONS: int = 1536

    # AWS S3
    AWS_ACCESS_KEY_ID: str = Field(default="", description="AWS access key")
    AWS_SECRET_ACCESS_KEY: str = Field(default="", description="AWS secret key")
    AWS_REGION: str = "us-east-1"
    S3_BUCKET_NAME: str = Field(default="vectorvault-uploads", description="S3 bucket for file storage")

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # Rate Limiting
    RATE_LIMIT_PER_MINUTE: int = 60

    # File Upload
    MAX_FILE_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: list[str] = [".json"]

    # RAG
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K: int = 5

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:3000"]

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
