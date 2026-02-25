from fastapi import HTTPException, status


class AppException(HTTPException):
    """Base exception class for all application-level errors.

    Extends FastAPI's HTTPException with a structured error code and
    optional details list. All subclasses produce a consistent JSON
    response: { success: false, error: { code, message, details } }.
    Caught by the global app_exception_handler in main.py.
    """

    def __init__(self, status_code: int, code: str, message: str, details: list | None = None):
        self.code = code
        self.error_message = message
        self.details = details
        super().__init__(status_code=status_code, detail=message)


class UnauthorizedException(AppException):
    """Raised when a request lacks valid authentication credentials.

    HTTP 401. Used for missing/invalid/expired JWT tokens and
    wrong email/password during login.
    """

    def __init__(self, message: str = "Authentication required"):
        super().__init__(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="UNAUTHORIZED",
            message=message,
        )


class ForbiddenException(AppException):
    """Raised when an authenticated user lacks permission for an action.

    HTTP 403. Used when a user tries to access another user's
    resources or perform an operation above their role level.
    """

    def __init__(self, message: str = "Access denied"):
        super().__init__(
            status_code=status.HTTP_403_FORBIDDEN,
            code="FORBIDDEN",
            message=message,
        )


class NotFoundException(AppException):
    """Raised when a requested resource does not exist in the database.

    HTTP 404. Accepts a resource name (e.g., 'Document', 'Chat session')
    to produce a clear message like 'Document not found'.
    """

    def __init__(self, resource: str = "Resource"):
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            code="NOT_FOUND",
            message=f"{resource} not found",
        )


class ValidationException(AppException):
    """Raised when user input fails validation checks.

    HTTP 422. Used for invalid JSON content, duplicate email during
    registration, or any business rule violation. Supports an optional
    details list for field-level errors.
    """

    def __init__(self, message: str = "Validation error", details: list | None = None):
        super().__init__(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="VALIDATION_ERROR",
            message=message,
            details=details,
        )


class FileTooLargeException(AppException):
    """Raised when an uploaded file exceeds the configured size limit.

    HTTP 413. The max size is set via MAX_FILE_SIZE_MB in config
    (default 10MB). Includes the limit in the error message.
    """

    def __init__(self, max_size_mb: int):
        super().__init__(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            code="FILE_TOO_LARGE",
            message=f"File exceeds maximum size of {max_size_mb}MB",
        )


class InvalidFileTypeException(AppException):
    """Raised when an uploaded file is not a .json file.

    HTTP 415. VectorVault only accepts JSON files for ingestion.
    Any other file extension is rejected at the upload endpoint.
    """

    def __init__(self):
        super().__init__(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            code="INVALID_FILE_TYPE",
            message="Only JSON files are accepted",
        )


class ProcessingException(AppException):
    """Raised when a background processing operation fails.

    HTTP 500. Used when the ingestion pipeline, embedding generation,
    or Pinecone upsert encounters an unrecoverable error.
    """

    def __init__(self, message: str = "Processing failed"):
        super().__init__(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="PROCESSING_ERROR",
            message=message,
        )
